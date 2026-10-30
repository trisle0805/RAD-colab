"""Diagnosis-only training and artifact export for the K34 Open Baseline."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from proposition.engine.text_encoder_adaptation import selected_bert_layers


@dataclass(frozen=True)
class OpenTrainerConfig:
    device: str
    head_lr: float = 1e-4
    bert_lr: float = 1e-5
    weight_decay: float = 1e-4
    selection_metric: str = "top1_accuracy"
    topk: tuple[int, ...] = (1, 2, 3)


class OpenTrainer:
    """Train on class indices only with CrossEntropyLoss and validation selection."""

    def __init__(
        self, *, model: nn.Module, tokenizer: Callable[[list[str]], Mapping[str, Tensor]], config: OpenTrainerConfig,
        output_dir: str | Path, run_config: Mapping[str, Any], class_order: list[str],
    ) -> None:
        selection_metric = _canonical_selection_metric(config.selection_metric)
        self.model, self.tokenizer, self.config = model, tokenizer, config
        self.selection_metric = selection_metric
        self.device, self.class_order = torch.device(config.device), tuple(class_order)
        self.model.to(self.device)
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(_optimizer_groups(model, config), weight_decay=config.weight_decay)
        self.output_dir = Path(output_dir)
        for name in ("checkpoints", "metrics", "predictions"):
            (self.output_dir / name).mkdir(parents=True, exist_ok=True)
        (self.output_dir / "run_config.json").write_text(json.dumps(dict(run_config), indent=2), encoding="utf-8")

    def _batch(self, batch: Mapping[str, Any]) -> tuple[Tensor, Mapping[str, Tensor], Tensor]:
        images = batch["image"].to(self.device)
        tokens = {key: value.to(self.device) for key, value in self.tokenizer(list(batch["caption"])).items()}
        labels = torch.as_tensor(batch["disease_index"], device=self.device, dtype=torch.long)
        return images, tokens, labels

    def _scores(self, probabilities: Tensor, targets: Tensor) -> dict[str, float]:
        """Match RAD SkinCAP multiclass definitions, including strict-rank ties."""
        scores, target = probabilities.detach().numpy(), targets.detach().numpy()
        topk = sorted({int(k) for k in self.config.topk})
        if not topk or any(k < 1 for k in topk) or any(k > scores.shape[1] for k in topk):
            raise ValueError("topk must be positive and cannot exceed the number of classes")
        true_scores = scores[np.arange(len(target)), target]
        ranks = 1 + np.sum(scores > true_scores[:, None], axis=1)
        predicted = np.argmax(scores, axis=1)
        observed = np.unique(target)
        f1s, recalls = [], []
        for klass in observed:
            true_positive = np.sum((target == klass) & (predicted == klass))
            false_positive = np.sum((target != klass) & (predicted == klass))
            false_negative = np.sum((target == klass) & (predicted != klass))
            denominator = 2 * true_positive + false_positive + false_negative
            f1s.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
            recalls.append(true_positive / (true_positive + false_negative))
        metrics = {"macro_f1": float(np.mean(f1s)), "balanced_accuracy": float(np.mean(recalls))}
        for k in topk:
            metrics[f"top{k}_accuracy"] = float(np.mean(ranks <= k))
            if k >= 2:
                reciprocal = np.where(ranks <= k, 1.0 / ranks, 0.0)
                metrics[f"mrr_at_{k}"] = float(np.mean(reciprocal))
                metrics[f"macro_mrr_at_{k}"] = float(np.mean([np.mean(reciprocal[target == klass]) for klass in np.unique(target)]))
        return metrics

    def evaluate(self, loader: DataLoader, *, artifact_name: str | None = None) -> dict[str, float]:
        self.model.eval(); all_logits: list[Tensor] = []; all_targets: list[Tensor] = []; all_cases: list[str] = []
        with torch.no_grad():
            for batch in loader:
                images, tokens, targets = self._batch(batch)
                logits = self.model(images, tokens)["logits"]
                all_logits.append(logits.cpu()); all_targets.append(targets.cpu()); all_cases.extend(str(x) for x in batch["case_id"])
        logits, targets = torch.cat(all_logits), torch.cat(all_targets)
        probabilities = logits.softmax(dim=-1); predictions = probabilities.argmax(dim=-1)
        metrics = self._scores(probabilities, targets)
        if artifact_name:
            np.savez_compressed(self.output_dir / "predictions" / f"{artifact_name}.npz", case_id=np.asarray(all_cases), target=targets.detach().numpy(), logits=logits.detach().numpy(), probabilities=probabilities.detach().numpy(), prediction=predictions.detach().numpy(), class_order=np.asarray(self.class_order))
        return metrics

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, *, epochs: int, test_loader: DataLoader | None = None) -> list[dict[str, float]]:
        best, history = float("-inf"), []
        for epoch in range(1, epochs + 1):
            self.model.train(); total_loss = 0.0; examples = 0
            for batch in train_loader:
                images, tokens, targets = self._batch(batch)
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.loss_fn(self.model(images, tokens)["logits"], targets)
                loss.backward(); self.optimizer.step()
                total_loss += float(loss.detach()) * targets.numel(); examples += targets.numel()
            metrics = self.evaluate(val_loader)
            row = {"epoch": float(epoch), "train_loss": total_loss / max(examples, 1), **metrics}; history.append(row)
            torch.save({"epoch": epoch, "model_state": self.model.state_dict(), "optimizer_state": self.optimizer.state_dict(), "history": history, "class_order": self.class_order}, self.output_dir / "checkpoints" / "latest.pt")
            if metrics[self.selection_metric] > best:
                best = metrics[self.selection_metric]
                torch.save({"epoch": epoch, "model_state": self.model.state_dict(), "class_order": self.class_order}, self.output_dir / "checkpoints" / "best.pt")
        with (self.output_dir / "metrics" / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
        state = torch.load(self.output_dir / "checkpoints" / "best.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model_state"])
        best_metrics = self.evaluate(val_loader, artifact_name="val_best")
        (self.output_dir / "metrics" / "best_validation.json").write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
        if test_loader is not None:
            test_metrics = self.evaluate(test_loader, artifact_name="test_best")
            (self.output_dir / "metrics" / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        return history


def _canonical_selection_metric(metric: str) -> str:
    aliases = {"accuracy": "top1_accuracy", "top1": "top1_accuracy", "top1_accuracy": "top1_accuracy"}
    canonical = aliases.get(metric, metric)
    if canonical not in {"top1_accuracy", "macro_f1", "balanced_accuracy"}:
        raise ValueError("selection_metric must be top1_accuracy, macro_f1, or balanced_accuracy")
    return canonical


def _optimizer_groups(model: nn.Module, config: OpenTrainerConfig) -> list[dict[str, Any]]:
    """Create disjoint head and final-two-BERT parameter groups for AdamW."""
    text_encoder = getattr(model, "text_encoder", None)
    if text_encoder is None:
        raise ValueError("Open model must expose text_encoder for BERT parameter grouping")
    bert_parameters = [parameter for layer in selected_bert_layers(text_encoder, "last2") for parameter in layer.parameters() if parameter.requires_grad]
    bert_ids = {id(parameter) for parameter in bert_parameters}
    if len(bert_ids) != len(bert_parameters):
        raise RuntimeError("BERT optimizer parameters must not be duplicated")
    head_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) not in bert_ids]
    all_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if not bert_parameters or not head_parameters or bert_ids & {id(parameter) for parameter in head_parameters}:
        raise RuntimeError("Open optimizer requires non-empty, disjoint head and BERT groups")
    if all_ids != bert_ids | {id(parameter) for parameter in head_parameters}:
        raise RuntimeError("Open optimizer groups must cover every trainable parameter exactly once")
    return [{"params": head_parameters, "lr": config.head_lr}, {"params": bert_parameters, "lr": config.bert_lr}]