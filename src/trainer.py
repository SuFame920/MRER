"""Training and evaluation for the MRER model."""

import json
import time
from pathlib import Path

import torch
import yaml
from sklearn.metrics import classification_report
from tqdm import tqdm

from src.tools import compute_metrics, resolve_neutral_id


class MyTrainer:
    def __init__(self, model, config, train_loader, valid_loader, test_loader):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.target_dir = Path(config.target_dir)
        self.checkpoint_path = self.target_dir / "best.pt"
        self.neutral_id = resolve_neutral_id(config, model_label_space=True)

    def train(self):
        """Select the best validation Pair F1 and evaluate its test split once."""
        if not len(self.train_loader):
            raise ValueError("The training split is empty.")
        if int(self.config.epoch_size) < 1:
            raise ValueError("epoch_size must be positive.")
        self.target_dir.mkdir(parents=True, exist_ok=True)
        configuration = {
            key: value for key, value in self.config.items()
            if key not in {"optimizer", "scheduler", "device"}
        }
        with open(self.target_dir / "config.yaml", "w", encoding="utf-8") as file:
            yaml.safe_dump(configuration, file, sort_keys=False, allow_unicode=True)
        best_score = float("-inf")
        best_epoch = -1
        best_validation = None
        history = []
        for epoch in range(int(self.config.epoch_size)):
            self.model.current_epoch = epoch
            started = time.perf_counter()
            training_loss = self.train_step(epoch)
            validation = self.evaluate(self.valid_loader)
            elapsed = time.perf_counter() - started
            history.append({
                "epoch": epoch + 1,
                "train_loss": training_loss,
                "validation": validation,
                "seconds": elapsed,
            })
            print(f"[Epoch {epoch + 1}] train loss={training_loss:.6f} | {elapsed:.2f} s")
            self.print_metrics("Validation", validation)
            if validation["pair"]["f1"] > best_score:
                best_score = validation["pair"]["f1"]
                best_epoch = epoch
                best_validation = validation
                state = {name: value.detach().cpu() for name, value in self.model.state_dict().items()}
                torch.save({"model": state, "epoch": epoch, "validation": validation}, self.checkpoint_path)
                print(f"[Saved] {self.checkpoint_path}")
            self._save_json("history.json", history)
        test = self.evaluate_checkpoint(self.checkpoint_path, self.test_loader)
        self.final_metrics = test
        self.best_metrics = best_validation
        self.best_iter = best_epoch
        self.final_score = test["pair"]["f1"]
        self.print_metrics("Test", test)
        results = {"best_epoch": best_epoch + 1, "validation": best_validation, "test": test}
        self._save_json("metrics.json", results)
        return results

    def train_step(self, epoch=0):
        self.model.train()
        self.model.current_epoch = epoch
        optimizer = self.config.optimizer
        optimizer.zero_grad(set_to_none=True)
        accumulation = max(1, int(self.config.get("gradient_accumulation_steps", 1)))
        total_batches = len(self.train_loader)
        total_loss = 0.0
        progress = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}")
        for step, batch in enumerate(progress):
            loss, _ = self.model(**batch)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}, batch {step + 1}.")
            total_loss += float(loss.detach())
            # The last accumulation window may contain fewer than accumulation batches.
            window_start = (step // accumulation) * accumulation
            window_size = min(accumulation, total_batches - window_start)
            (loss / window_size).backward()
            if (step + 1) % accumulation == 0 or step + 1 == total_batches:
                parameters = [parameter for parameter in self.model.parameters() if parameter.is_leaf]
                torch.nn.utils.clip_grad_norm_(parameters, float(self.config.get("max_grad_norm", 1.0)))
                optimizer.step()
                if self.config.get("scheduler") is not None:
                    self.config.scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{total_loss / (step + 1):.4f}")
        return total_loss / total_batches

    @torch.no_grad()
    def evaluate(self, loader=None):
        loader = self.valid_loader if loader is None else loader
        self.model.eval()
        pair_predictions, pair_gold = set(), set()
        emotion_predictions, emotion_gold = [], []
        cause_predictions, cause_gold = [], []
        total_loss = 0.0
        count = 0
        for batch in loader:
            loss, output = self.model(**batch)
            pair_logits, emotion_logits, cause_logits, pair_mask = output[:4]
            # Ties are negative, as in the paper's positive-score > negative-score rule.
            positive_pairs = (pair_logits[..., 1] > pair_logits[..., 0]) & pair_mask.bool()
            emotions = emotion_logits.argmax(-1)
            causes = cause_logits.argmax(-1)
            batch_size = len(batch["doc_ids"])
            total_loss += float(loss) * batch_size
            count += batch_size
            for batch_id in range(batch_size):
                document = str(batch["doc_ids"][batch_id])
                length = int(batch["utterance_nums"][batch_id])
                pred_emotions = emotions[batch_id, :length].cpu().tolist()
                pred_causes = causes[batch_id, :length].cpu().tolist()
                emotion_predictions.extend(pred_emotions)
                cause_predictions.extend(pred_causes)
                emotion_gold.extend(batch["labels"][batch_id, :length].cpu().tolist())
                cause_gold.extend(batch["cause_labels"][batch_id, :length].cpu().tolist())
                for emotion_id, cause_id in positive_pairs[batch_id, :length, :length].nonzero().cpu().tolist():
                    # Reject a pair only when both utterance-level heads are negative.
                    if emotion_id >= cause_id and (
                        pred_emotions[emotion_id] != self.neutral_id or pred_causes[cause_id] == 1
                    ):
                        pair_predictions.add((document, emotion_id, cause_id))
                pair_count = int(batch["pair_nums"][batch_id])
                for emotion_id, cause_id in batch["pairs"][batch_id, :pair_count].cpu().tolist():
                    pair_gold.add((document, int(emotion_id), int(cause_id)))
        if not count:
            raise ValueError("The evaluation split is empty.")
        true_positives = len(pair_predictions & pair_gold)
        precision = true_positives / len(pair_predictions) if pair_predictions else 0.0
        recall = true_positives / len(pair_gold) if pair_gold else 0.0
        pair_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        id_to_label = {int(key): str(value) for key, value in self.config.get("emotion_id2label", {}).items()}
        if not id_to_label:
            id_to_label = {int(value): str(key) for key, value in self.config.get("label_dict", {}).items()}
        label_ids = sorted(id_to_label) or sorted(set(emotion_gold) | set(emotion_predictions))
        emotion_report = classification_report(
            emotion_gold, emotion_predictions,
            labels=label_ids,
            target_names=[id_to_label.get(label, str(label)) for label in label_ids],
            output_dict=True, zero_division=0,
        )
        return {
            "loss": total_loss / count,
            "pair": {"p": precision, "r": recall, "f1": pair_f1, "tp": true_positives,
                     "pred": len(pair_predictions), "gold": len(pair_gold)},
            "emo_binary": compute_metrics(
                [int(value != self.neutral_id) for value in emotion_gold],
                [int(value != self.neutral_id) for value in emotion_predictions],
            ),
            "emo_multi": {"labels": id_to_label, "report": emotion_report},
            "cause": compute_metrics(cause_gold, cause_predictions),
        }

    def evaluate_checkpoint(self, checkpoint_path, loader=None):
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        self.model.current_epoch = int(checkpoint.get("epoch", 0))
        return self.evaluate(self.test_loader if loader is None else loader)

    @staticmethod
    def print_metrics(split, metrics):
        print(f"[{split}] loss={metrics['loss']:.6f}")
        for name in ("pair", "emo_binary", "cause"):
            values = metrics[name]
            print(f"  {name}: P={values['p'] * 100:.2f} R={values['r'] * 100:.2f} F1={values['f1'] * 100:.2f}")

    def _save_json(self, name, data):
        self.target_dir.mkdir(parents=True, exist_ok=True)
        with open(self.target_dir / name, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
