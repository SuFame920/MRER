"""Shared tensor utilities, reproducibility, logging, and optimization."""

import math
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from transformers import get_linear_schedule_with_warmup


class ConsoleTee:
    """Write console output to a UTF-8 run log as well as the terminal."""

    def __init__(self, path):
        self.path = path
        self.streams = None
        self.file = None

    def start(self):
        path = self.path() if callable(self.path) else self.path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8", buffering=1)
        self.streams = (sys.stdout, sys.stderr)
        sys.stdout = _TeeStream(self.streams[0], self.file)
        sys.stderr = _TeeStream(self.streams[1], self.file)
        return self

    def stop(self):
        if self.streams is not None:
            sys.stdout, sys.stderr = self.streams
            self.streams = None
            self.file.close()


class _TeeStream:
    def __init__(self, stream, file):
        self.stream = stream
        self.file = file

    def write(self, data):
        self.stream.write(data)
        # Progress bars redraw the terminal; epoch summaries are logged separately.
        if "\r" not in data:
            self.file.write(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", data))
        return len(data)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def enable_console_logging(path):
    return ConsoleTee(path).start()


def resolve_neutral_id(config, model_label_space=False):
    """Return neutral in raw labels or in the remapped model label space."""
    dataset = str(config.get("dataset_name", "")).lower()
    conventional_id = {"ecf": 0, "convecpe": 2}.get(dataset)
    if not model_label_space and conventional_id is not None:
        return conventional_id
    labels = config.get("label_dict", {})
    for label, label_id in labels.items():
        if str(label).strip().lower() in {"neutral", "neu"}:
            return int(label_id)
    if model_label_space and conventional_id is not None:
        if conventional_id in labels:
            return int(labels[conventional_id])
        if str(conventional_id) in labels:
            return int(labels[str(conventional_id)])
    for label_id, label in config.get("emotion_id2label", {}).items():
        if str(label).strip().lower() in {"neutral", "neu"}:
            return int(label_id)
    if conventional_id is not None:
        return conventional_id
    return 0


def build_utterance_mask(max_utt_num, utterance_nums, device):
    return torch.arange(max_utt_num, device=device).unsqueeze(0) < utterance_nums.unsqueeze(-1)


def build_pair_mask_and_gold(h_utt, utterance_nums, pair_nums, pairs):
    """Return the j <= i candidate mask and the full annotated pair matrix."""
    batch_size, max_utt_num = h_utt.shape[:2]
    utterance_mask = build_utterance_mask(max_utt_num, utterance_nums, h_utt.device)
    pair_mask = utterance_mask.unsqueeze(1) & utterance_mask.unsqueeze(2)
    pair_mask &= torch.ones(max_utt_num, max_utt_num, device=h_utt.device, dtype=torch.bool).tril()
    gold = torch.zeros(batch_size, max_utt_num, max_utt_num, device=h_utt.device, dtype=torch.long)
    for batch_id in range(batch_size):
        count = int(pair_nums[batch_id])
        if count:
            current = pairs[batch_id, :count].long()
            gold[batch_id, current[:, 0], current[:, 1]] = 1
    return pair_mask, gold


def merge_token_to_utterance(h_tok_bert, indices):
    """Represent an utterance by the sum of its last token and packed CLS token."""
    max_utterances = max(len(dialogue) for dialogue in indices)
    output = h_tok_bert.new_zeros(len(indices), max_utterances, h_tok_bert.shape[-1])
    for batch_id, dialogue in enumerate(indices):
        for utterance_id, (sequence_id, start, end) in enumerate(dialogue):
            output[batch_id, utterance_id] = h_tok_bert[sequence_id, end] + h_tok_bert[sequence_id, 0]
    return output


def set_seed(seed):
    """Seed all generators and use deterministic CUDA algorithms where supported."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def compute_metrics(labels, predictions, average="binary"):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average=average, zero_division=0
    )
    return {"p": float(precision), "r": float(recall), "f1": float(f1)}


def load_params_bert(config, model, train_loader):
    """Use separate backbone/head rates and omit decay on biases and norm scales."""
    backbone_ids = {id(parameter) for parameter in model.bert.parameters()}
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        backbone = id(parameter) in backbone_ids
        no_decay = parameter.ndim <= 1 or name.endswith(".bias")
        key = (backbone, no_decay)
        groups.setdefault(key, []).append(parameter)
    optimizer_groups = []
    for (backbone, no_decay), parameters in groups.items():
        decay = config.get("weight_decay", 0.0) if backbone else config.get(
            "other_weight_decay", config.get("weight_decay", 0.0)
        )
        optimizer_groups.append({
            "params": parameters,
            "lr": float(config.bert_lr if backbone else config.learning_rate),
            "weight_decay": 0.0 if no_decay else float(decay),
        })
    config.optimizer = torch.optim.AdamW(
        optimizer_groups, eps=float(config.get("adam_epsilon", 1e-8))
    )
    accumulation = max(1, int(config.get("gradient_accumulation_steps", 1)))
    updates = math.ceil(len(train_loader) / accumulation) * int(config.epoch_size)
    config.scheduler = get_linear_schedule_with_warmup(
        config.optimizer,
        num_warmup_steps=int(config.get("warmup_steps", 0)),
        num_training_steps=updates,
    )
    return config
