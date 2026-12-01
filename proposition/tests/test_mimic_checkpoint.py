from pathlib import Path

import pytest
import torch

from proposition.engine.mimic_checkpoint import reconcile_best, validate_identity


IDENTITY = {"version": 1, "inputs_sha256": {"kb": "abc"}, "arguments": {"seed": 42}}


def state(epoch, best_epoch, score=0.5):
    return {"epoch": epoch, "best_epoch": best_epoch, "best_validation_score": score,
            "mimic9_identity": IDENTITY, "model": {"weight": torch.tensor([epoch])}}


def test_identity_rejects_changed_hash_and_legacy():
    with pytest.raises(ValueError, match="inputs_sha256"):
        validate_identity(state(0, 1), {**IDENTITY, "inputs_sha256": {"kb": "changed"}}, Path("latest.pt"))
    with pytest.raises(ValueError, match="legacy"):
        validate_identity({}, IDENTITY, Path("latest.pt"))


@pytest.mark.parametrize("existing", [False, True])
def test_recovers_interrupted_best_save(tmp_path, existing):
    best_path = tmp_path / "best.pt"
    if existing:
        torch.save(state(0, 1), best_path)
    latest = state(2, 3, 0.8)
    reconcile_best(latest, best_path, IDENTITY)
    recovered = torch.load(best_path, weights_only=False)
    assert recovered["epoch"] == 2
    assert recovered["model"]["weight"].item() == 2


def test_older_best_must_match_latest(tmp_path):
    best_path = tmp_path / "best.pt"
    latest = state(2, 1)
    with pytest.raises(ValueError, match="missing"):
        reconcile_best(latest, best_path, IDENTITY)
    torch.save(state(1, 2), best_path)
    with pytest.raises(ValueError, match="does not match"):
        reconcile_best(latest, best_path, IDENTITY)
    torch.save(state(0, 1), best_path)
    reconcile_best(latest, best_path, IDENTITY)


def test_older_best_identity_must_match(tmp_path):
    best_path = tmp_path / "best.pt"
    best = state(0, 1)
    best["mimic9_identity"] = {**IDENTITY, "version": 2}
    torch.save(best, best_path)
    with pytest.raises(ValueError, match="identity mismatch"):
        reconcile_best(state(1, 1), best_path, IDENTITY)
