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


@dataclass(frozen=True)
class OpenTrainerConfig:
    device: str
    learning_rate: float
    weight_decay: float
    selection_metric: str


class OpenTrainer:
    """Train on class indices only with CrossEntropyLoss and validation selection."""

    def __init__(
        self, *, model: nn.Module, tokenizer: Callable[[list[str]], Mapping[str, Tensor]], config: OpenTrainerConfig,
        output_dir: str | Path, run_config: Mapping[str, Any], class_order: list[str],
    ) -> None:
        if config.selection_metric not in {"accuracy", "macro_f1", "balanced_accuracy"}:
            raise ValueError("selection_metric must be accuracy, macro_f1, or balanced_accuracy")
        self.model, self.tokenizer, self.config = model, tokenizer, config
        self.device, self.class_order = torch.device(config.device), tuple(class_order)
        self.model.to(self.device)
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config.learning_rate, weight_decay=config.weight_decay)
        self.output_dir = Path(output_dir)
        for name in ("checkpoints", "metrics", "predictions"):
            (self.output_dir / name).mkdir(parents=True, exist_ok=True)
        (self.output_dir / "run_config.json").write_text(json.dumps(dict(run_config), indent=2), encoding="utf-8")

    def _batch(self, batch: Mapping[str, Any]) -> tuple[Tensor, Mapping[str, Tensor], Tensor]:
        images = batch["image"].to(self.device)
        tokens = {key: value.to(self.device) for key, value in self.tokenizer(list(batch["caption"])).items()}
        labels = torch.as_tensor(batch["disease_index"], device=self.device, dtype=torch.long)
        return images, tokens, labels

    @staticmethod
    def _scores(predictions: Tensor, targets: Tensor) -> dict[str, float]:
        accuracy = float((predictions == targets).float().mean().item())
        classes = torch.unique(targets)
        recalls, f1s = [], []
        for klass in classes:
            tp = ((predictions == klass) & (targets == klass)).sum().float()
            fp = ((predictions == klass) & (targets != klass)).sum().float()
            fn = ((predictions != klass) & (targets == klass)).sum().float()
            recalls.append(tp / (tp + fn).clamp_min(1))
            f1s.append(2 * tp / (2 * tp + fp + fn).clamp_min(1))
        return {"accuracy": accuracy, "macro_f1": float(torch.stack(f1s).mean()), "balanced_accuracy": float(torch.stack(recalls).mean())}

    def evaluate(self, loader: DataLoader, *, artifact_name: str | None = None) -> dict[str, float]:
        self.model.eval(); all_logits: list[Tensor] = []; all_targets: list[Tensor] = []; all_cases: list[str] = []
        with torch.no_grad():
            for batch in loader:
                images, tokens, targets = self._batch(batch)
                logits = self.model(images, tokens)["logits"]
                all_logits.append(logits.cpu()); all_targets.append(targets.cpu()); all_cases.extend(str(x) for x in batch["case_id"])
        logits, targets = torch.cat(all_logits), torch.cat(all_targets)
        probabilities = logits.softmax(dim=-1); predictions = probabilities.argmax(dim=-1)
        metrics = self._scores(predictions, targets)
        if artifact_name:
            np.savez_compressed(self.output_dir / "predictions" / f"{artifact_name}.npz", case_id=np.asarray(all_cases), target=targets.numpy(), logits=logits.numpy(), probabilities=probabilities.numpy(), prediction=predictions.numpy(), class_order=np.asarray(self.class_order))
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
            if metrics[self.config.selection_metric] > best:
                best = metrics[self.config.selection_metric]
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