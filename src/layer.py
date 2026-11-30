"""Layers used by the MRER model."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class ContextBiLSTM(nn.Module):
    """Bidirectional LSTM with locked input dropout and recurrent weight dropout."""

    def __init__(self, hidden_size, dropout=0.2):
        super().__init__()
        self.dropout = float(dropout)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True, bidirectional=True)
        self.recurrent_names = ("weight_hh_l0", "weight_hh_l0_reverse")
        for name in self.recurrent_names:
            weight = self.lstm._parameters.pop(name)
            self.register_parameter(name + "_raw", nn.Parameter(weight.detach().clone()))
        # Recurrent dropout changes the effective weights at each forward pass.
        self.lstm.flatten_parameters = self._skip_flatten

    @staticmethod
    def _skip_flatten():
        pass

    def forward(self, inputs, lengths):
        if self.training and self.dropout:
            mask = inputs.new_ones(inputs.size(0), 1, inputs.size(2))
            inputs = inputs * F.dropout(mask, p=self.dropout, training=True)
        for name in self.recurrent_names:
            raw_weight = getattr(self, name + "_raw")
            mask = raw_weight.new_ones(1, raw_weight.size(1))
            weight = raw_weight * F.dropout(mask, p=self.dropout, training=self.training)
            setattr(self.lstm, name, weight)
        packed = pack_padded_sequence(inputs, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.lstm(packed)
        return pad_packed_sequence(output, batch_first=True, total_length=inputs.size(1))[0]


class Biaffine(nn.Module):
    """Scalar bilinear score including independent linear terms and bias."""

    def __init__(self, input_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim + 1, input_dim + 1))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, emotion_inputs, cause_inputs):
        x = torch.cat((emotion_inputs, torch.ones_like(emotion_inputs[..., :1])), dim=-1)
        y = torch.cat((cause_inputs, torch.ones_like(cause_inputs[..., :1])), dim=-1)
        return torch.einsum("bxi,ij,byj->bxy", x, self.weight, y)


def sinusoidal_positions(positions, dim, dtype):
    """Encode integer positions, including signed relative distances."""
    scale = torch.exp(torch.arange(0, dim, 2, device=positions.device, dtype=dtype)
                      * (-math.log(10000.0) / dim))
    phase = positions.to(dtype).unsqueeze(-1) * scale
    encoding = phase.new_zeros(*positions.shape, dim)
    encoding[..., 0::2] = phase.sin()
    encoding[..., 1::2] = phase[..., :dim // 2].cos()
    return encoding


class RelativePositionScore(nn.Module):
    """Linear projection of the emotion-to-cause relative position embedding."""

    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.projection = nn.Linear(embedding_dim, 1, bias=False)

    def forward(self, utterance_count, device, dtype):
        positions = torch.arange(utterance_count, device=device)
        distances = positions[:, None] - positions[None, :]
        embeddings = sinusoidal_positions(distances, self.embedding_dim, dtype)
        return self.projection(embeddings).squeeze(-1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, inputs):
        return inputs * torch.rsqrt(inputs.square().mean(-1, keepdim=True) + self.eps) * self.weight


class RelationAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError("The encoder dimension must be divisible by the attention head count.")
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, inputs, mask):
        batch, length, dim = inputs.shape
        def split(projector):
            return projector(inputs).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        query, key, value = (split(p) for p in (self.q_proj, self.k_proj, self.v_proj))
        scores = torch.matmul(query / math.sqrt(self.head_dim), key.transpose(-2, -1))
        allowed = mask.bool().unsqueeze(1)
        probabilities = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).softmax(-1)
        # Padded query rows have no allowed key and must contribute zero attention.
        probabilities = probabilities * allowed
        output = torch.matmul(self.attention_dropout(probabilities), value)
        output = output.transpose(1, 2).contiguous().view(batch, length, dim)
        return self.output_dropout(self.out_proj(output))


class RelationBlock(nn.Module):
    def __init__(self, dim, heads, ffn_mult, dropout, norm_eps):
        super().__init__()
        self.norm1 = RMSNorm(dim, norm_eps)
        self.norm2 = RMSNorm(dim, norm_eps)
        self.attention = RelationAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * ffn_mult)), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(int(dim * ffn_mult), dim), nn.Dropout(dropout),
        )

    def forward(self, inputs, mask):
        output = inputs + self.attention(self.norm1(inputs), mask)
        return output + self.ffn(self.norm2(output))


class MultiRelationEncoder(nn.Module):
    """Independent global, same-speaker and local stacks with element-wise max fusion."""

    def __init__(self, dim, heads=8, layers=2, ffn_mult=2.0, dropout=0.2, norm_eps=1e-6):
        super().__init__()
        def make_stack():
            return nn.ModuleList([RelationBlock(dim, heads, ffn_mult, dropout, norm_eps)
                                  for _ in range(layers)])
        self.global_layers = make_stack()
        self.speaker_layers = make_stack()
        self.local_layers = make_stack()

    def forward(self, inputs, global_mask, speaker_mask, local_mask):
        utterances = inputs.size(1) // 4
        positions = torch.arange(utterances, device=inputs.device).repeat(4)
        inputs = inputs + sinusoidal_positions(positions, inputs.size(-1), inputs.dtype)
        outputs = []
        for stack, mask in zip((self.global_layers, self.speaker_layers, self.local_layers),
                               (global_mask, speaker_mask, local_mask)):
            output = inputs
            for block in stack:
                output = block(output, mask)
            outputs.append(output)
        return torch.stack(outputs, dim=0).max(dim=0).values[:, :utterances]


class ResidualGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, enhanced, context):
        gate = torch.sigmoid(self.projection(torch.cat((enhanced, context), dim=-1)))
        return gate * enhanced + (1 - gate) * context
