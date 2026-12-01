"""MIMIC9 checkpoint identity and interrupted-save recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from proposition.engine.artifacts import save_checkpoint


def validate_identity(state: Mapping[str, Any], identity: Mapping[str, Any], path: Path) -> None:
    saved = state.get("mimic9_identity")
    if saved is None:
        raise ValueError(f"{path} has no MIMIC9 identity; use a new output directory (legacy checkpoints cannot be verified)")
    if saved != identity:
        differing = sorted(key for key in set(saved) | set(identity) if saved.get(key) != identity.get(key))
        raise ValueError(f"MIMIC9 checkpoint identity mismatch in {path}: {', '.join(differing)}; use a new output directory")


def reconcile_best(latest: Mapping[str, Any], best_path: Path, identity: Mapping[str, Any]) -> None:
    """Repair a best save interrupted after latest, or reject an inconsistent pair."""
    validate_identity(latest, identity, best_path.parent / "latest.pt")
    best_epoch = latest.get("best_epoch")
    if best_epoch is None or not 1 <= int(best_epoch) <= int(latest["epoch"]) + 1:
        raise ValueError("MIMIC9 latest checkpoint has an invalid best epoch")
    if int(best_epoch) == int(latest["epoch"]) + 1:
        # Preserve the existing file hash if best was already committed successfully.
        if best_path.is_file():
            try:
                best = torch.load(best_path, map_location="cpu", weights_only=False)
                validate_identity(best, identity, best_path)
                if (best.get("epoch") == latest["epoch"]
                        and best.get("best_epoch") == best_epoch
                        and best.get("best_validation_score") == latest.get("best_validation_score")):
                    return
            except (OSError, EOFError, RuntimeError, ValueError, KeyError):
                pass
        save_checkpoint(best_path, latest)
        return
    if not best_path.is_file():
        raise ValueError("MIMIC9 best checkpoint is missing and cannot be recovered from latest")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    validate_identity(best, identity, best_path)
    if (int(best.get("epoch", -1)) + 1 != int(best_epoch)
            or best.get("best_epoch") != best_epoch
            or best.get("best_validation_score") != latest.get("best_validation_score")):
        raise ValueError("MIMIC9 best checkpoint does not match latest checkpoint")
