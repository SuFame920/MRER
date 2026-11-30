"""MRER: multi-relation interaction and cause-guided emotion reconstruction."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

from src.layer import Biaffine, ContextBiLSTM, MultiRelationEncoder, RelativePositionScore, ResidualGate
from src.tools import build_pair_mask_and_gold, build_utterance_mask, merge_token_to_utterance


class TextClassification(nn.Module):
    """Joint emotion, cause and pair model described in Sections 3.2--3.6."""

    def __init__(self, cfg, tokenizer):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = tokenizer
        text_config = AutoConfig.from_pretrained(cfg.bert_path)
        hidden_dim = text_config.hidden_size
        context_dim = hidden_dim * 2
        task_dim = int(cfg.get("emo_cau_hidden_dim", 384))
        dropout = float(cfg.get("dropout", 0.2))
        self.num_classes = len(cfg.label_dict)
        self.current_epoch = 0
        self.warmup_epochs = int(cfg.get("care_warm_epochs", 3))
        if self.warmup_epochs != 3:
            raise ValueError("MRER uses the paper's three reconstruction warm-up epochs.")
        self.speaker_embedder = nn.Embedding(len(cfg.speaker_dict), hidden_dim)
        self.text_dropout = nn.Dropout(dropout)
        self.audio_linear = nn.Sequential(nn.Linear(cfg.audio_dim, hidden_dim), nn.ReLU(),
                                          nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.video_linear = nn.Sequential(nn.Linear(cfg.video_dim, hidden_dim), nn.ReLU(),
                                          nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.lstm = ContextBiLSTM(hidden_dim, dropout)
        self.relation_encoder = MultiRelationEncoder(
            context_dim, heads=int(cfg.get("arise_n_heads", 8)),
            layers=int(cfg.get("arise_num_layers", 2)),
            ffn_mult=float(cfg.get("arise_ffn_mult", 2.0)), dropout=dropout,
            norm_eps=float(cfg.get("arise_norm_eps", 1e-6)),
        )
        self.fusion = ResidualGate(context_dim)
        def task_encoder():
            return nn.Sequential(nn.Linear(context_dim, task_dim), nn.LayerNorm(task_dim),
                                 nn.LeakyReLU(), nn.Dropout(dropout))
        self.emo_encoder = task_encoder()
        self.cau_encoder = task_encoder()
        self.emo_classifier = nn.Linear(task_dim, self.num_classes)
        self.cau_classifier = nn.Linear(task_dim, 2)
        self.biaffine = Biaffine(context_dim + task_dim)
        self.relative_position_score = RelativePositionScore(context_dim)
        bottleneck_dim = int(cfg.get("care_bottleneck_dim", task_dim // 2))
        self.causal_decoder = nn.Sequential(nn.Linear(task_dim, bottleneck_dim),
                                            nn.LayerNorm(bottleneck_dim), nn.LeakyReLU(),
                                            nn.Linear(bottleneck_dim, task_dim))
        self.lambda_recon = float(cfg.lambda_recon)
        self.lambda_align = float(cfg.lambda_align)
        self.reconstruction_temperature = float(cfg.get("care_diff_tau", 1.0))
        self.alignment_temperature = float(cfg.get("care_align_tau", 0.1))
        self.distribution_temperature = float(cfg.get("care_jsd_softmax_temp", 1.0))
        if min(self.reconstruction_temperature, self.alignment_temperature,
               self.distribution_temperature) <= 0:
            raise ValueError("All reconstruction and alignment temperatures must be positive.")
        self.apply(self._init_weights)
        self.bert = AutoModel.from_pretrained(cfg.bert_path)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _align_sims(anchor, others, temperature):
        """Negative Jensen--Shannon divergence divided by temperature, Eq. 25."""
        mixture = (anchor.unsqueeze(0) + others) * 0.5
        tiny = torch.finfo(others.dtype).tiny
        log_mixture = mixture.clamp_min(tiny).log()
        kl_anchor = (anchor * (anchor.clamp_min(tiny).log() - log_mixture)).sum(-1)
        kl_others = (others * (others.clamp_min(tiny).log() - log_mixture)).sum(-1)
        return -0.5 * (kl_anchor + kl_others) / temperature

    @staticmethod
    def _pairscore_weights(selected_pairs, scores):
        selected = selected_pairs.bool()
        weights = scores.masked_fill(~selected, torch.finfo(scores.dtype).min).softmax(-1)
        return weights * selected

    def _reconstruction_losses(self, h_emo, h_cau, gold, selected, scores, lengths):
        """Eqs. 15--22, retaining the original selected cause's aggregation weight."""
        weights = self._pairscore_weights(selected, scores)
        aggregates = torch.bmm(weights, h_cau)
        substitutes = aggregates.clone()
        has_cause = selected.any(-1)
        has_substitute = torch.zeros_like(has_cause)
        normalized_causes = F.normalize(h_cau.detach(), dim=-1)
        for batch, length in enumerate(lengths.tolist()):
            for emotion in range(length):
                positives = selected[batch, emotion, :length].nonzero(as_tuple=True)[0]
                # Negatives span the dialogue and exclude annotated causes only.
                negatives = (~gold[batch, emotion, :length].bool()).nonzero(as_tuple=True)[0]
                if positives.numel() == 0 or negatives.numel() == 0:
                    continue
                similarities = normalized_causes[batch, positives] @ normalized_causes[batch, negatives].T
                best = int(similarities.argmax())
                positive = positives[best // negatives.numel()]
                negative = negatives[best % negatives.numel()]
                substitutes[batch, emotion] = aggregates[batch, emotion] + weights[batch, emotion, positive] * (
                    h_cau[batch, negative] - h_cau[batch, positive])
                has_substitute[batch, emotion] = True
        valid = build_utterance_mask(h_emo.size(1), lengths, h_emo.device)
        active = has_cause & valid
        if not active.any():
            zero = h_emo.sum() * 0.0
            return zero, zero, zero
        target = h_emo.detach()
        reconstruction = self.causal_decoder(aggregates)
        replacement = self.causal_decoder(substitutes)
        errors = (reconstruction - target).square().mean(-1) + 1 - F.cosine_similarity(reconstruction, target, dim=-1)
        replaced_errors = (replacement - target).square().mean(-1) + 1 - F.cosine_similarity(replacement, target, dim=-1)
        main = errors[active].mean()
        # A degenerate dialogue without any non-cause has no substitution term.
        differences = F.softplus((errors - replaced_errors) / self.reconstruction_temperature)
        differences = differences * has_substitute
        diff = differences[active].mean()
        return main + diff, main, diff

    def _alignment_loss(self, h_emo, h_cau, gold, lengths):
        """Gold positives and all valid batch causes form the supervised InfoNCE loss."""
        emotion_distributions = F.softmax(h_emo / self.distribution_temperature, dim=-1)
        cause_distributions = F.softmax(h_cau / self.distribution_temperature, dim=-1)
        valid = build_utterance_mask(h_emo.size(1), lengths, h_emo.device)
        candidates = cause_distributions[valid]
        losses = []
        for batch, length in enumerate(lengths.tolist()):
            for emotion in range(length):
                positive_ids = gold[batch, emotion, :length].nonzero(as_tuple=True)[0]
                if not positive_ids.numel():
                    continue
                anchor = emotion_distributions[batch, emotion]
                positives = self._align_sims(anchor, cause_distributions[batch, positive_ids],
                                             self.alignment_temperature)
                denominator = self._align_sims(anchor, candidates, self.alignment_temperature).logsumexp(0)
                losses.append(denominator - positives.mean())
        return torch.stack(losses).mean() if losses else h_emo.sum() * 0.0

    def compute_care_loss(self, h_emo, h_cau, gold_matrix, utterance_nums, pair_mask,
                          pair_logits, current_epoch=0):
        scores = pair_logits[..., 1] - pair_logits[..., 0]
        if current_epoch < self.warmup_epochs:
            valid = build_utterance_mask(h_emo.size(1), utterance_nums, h_emo.device)
            selected = gold_matrix.bool() & valid.unsqueeze(1) & valid.unsqueeze(2)
        else:
            selected = (scores.detach() > 0) & pair_mask.bool()
        recon, main, diff = self._reconstruction_losses(h_emo, h_cau, gold_matrix,
                                                       selected, scores, utterance_nums)
        align = self._alignment_loss(h_emo, h_cau, gold_matrix, utterance_nums)
        return recon, align, main, diff

    def forward(self, **batch):
        token_states = self.bert(batch["input_ids"], attention_mask=batch["input_masks"])[0]
        text = self.text_dropout(merge_token_to_utterance(token_states, batch["indices"]))
        audio = self.audio_linear(batch["audio_features"])
        video = self.video_linear(batch["video_features"])
        speakers = self.speaker_embedder(batch["speaker_ids"])
        lengths = batch["utterance_nums"]
        context = self.lstm(text + audio + video + speakers, lengths)
        encoder_inputs = torch.cat((context, torch.cat((text, text), -1),
                                     torch.cat((audio, audio), -1), torch.cat((video, video), -1)), dim=1)
        enhanced = self.relation_encoder(encoder_inputs, batch["gmasks"], batch["smasks"], batch["lmasks"])
        fused = self.fusion(enhanced, context)
        h_emo, h_cau = self.emo_encoder(fused), self.cau_encoder(fused)
        emotion_logits, cause_logits = self.emo_classifier(h_emo), self.cau_classifier(h_cau)
        valid = build_utterance_mask(fused.size(1), lengths, fused.device)
        emo_loss = F.cross_entropy(emotion_logits[valid], batch["labels"][valid].long())
        cause_loss = F.cross_entropy(cause_logits[valid], batch["cause_labels"][valid].long())
        pair_mask, gold = build_pair_mask_and_gold(fused, lengths, batch["pair_nums"], batch["pairs"])
        emotion_inputs = torch.cat((fused, h_emo), dim=-1)
        cause_inputs = torch.cat((fused, h_cau), dim=-1)
        scores = self.biaffine(emotion_inputs, cause_inputs)
        scores = scores + self.relative_position_score(fused.size(1), fused.device, fused.dtype)
        # Binary softmax with score s_ij for the positive class and zero for the negative.
        pair_logits = torch.stack((torch.zeros_like(scores), scores), dim=-1)
        pair_loss = F.cross_entropy(pair_logits[pair_mask.bool()], gold[pair_mask.bool()].long())
        zero = fused.sum() * 0.0
        recon, align, main, diff = zero, zero, zero, zero
        if self.training:
            recon, align, main, diff = self.compute_care_loss(
                h_emo, h_cau, gold, lengths, pair_mask, pair_logits, self.current_epoch)
        loss = emo_loss + cause_loss + pair_loss + self.lambda_recon * recon + self.lambda_align * align
        self.last_loss_dict = {name: float(value.detach()) for name, value in {
            "total": loss, "emo": emo_loss, "cause": cause_loss, "pair": pair_loss,
            "recon": recon, "recon_main": main, "recon_diff": diff, "align": align,
        }.items()}
        return loss, (pair_logits, emotion_logits, cause_logits, pair_mask)
