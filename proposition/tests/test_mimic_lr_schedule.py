"""Regression tests for the actual MIMIC9 and skin scheduler paths."""
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from proposition.engine import trainer
from scheduler.cosine_lr import CosineLRScheduler


ROOT = Path(__file__).resolve().parents[2]


def epoch_scheduler_nodes():
    tree = ast.parse((ROOT / "main_proposition.py").read_text(encoding="utf-8"))
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name) and node.target.id == "epoch")
    nodes = [node for node in loop.body if isinstance(node, ast.If)
             and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                     and isinstance(call.func.value, ast.Name)
                     and call.func.value.id == "scheduler" and call.func.attr == "step"
                     for call in ast.walk(node))]
    assert len(nodes) == 2
    return [compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(node)], type_ignores=[])),
                    str(ROOT / "main_proposition.py"), "exec") for node in nodes]


@pytest.mark.parametrize("dataset", ["mimic9", "skin"])
@pytest.mark.parametrize("accumulation", [1, 2, 3])
def test_actual_batch_lrs_and_resume_match_reference(monkeypatch, dataset, accumulation):
    warmup, interval, batches, epochs = 2, 4, 11, 4
    base, initial, minimum, duration = 0.1, 0.01, 0.001, 8
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=base)
    scheduler = CosineLRScheduler(optimizer, t_initial=duration, lr_min=minimum,
                                  warmup_t=warmup, warmup_lr_init=initial,
                                  warmup_prefix=True, cycle_limit=1)
    before, after = epoch_scheduler_nodes()
    scope = {"args": SimpleNamespace(dataset=dataset), "scheduler": scheduler,
             "config": {"schedular": {"warmup_epochs": warmup}}, "max_epoch": epochs}

    def objective(model, _loss, batch, **kwargs):
        value = model(batch.labels).sum()
        prediction = SimpleNamespace(probabilities=batch.labels)
        return SimpleNamespace(total=value, proposition=value, pecl=value * 0,
                               pecl_text=value * 0, pecl_image=value * 0, label=None,
                               model_output=SimpleNamespace(proposition=prediction, label=None))

    monkeypatch.setattr(trainer, "compute_objective", objective)
    batch = SimpleNamespace(labels=torch.ones(1, 1))
    reference_lr = initial

    def reference(t):
        if t < warmup:
            return initial + t * (base - initial) / warmup
        t -= warmup
        return minimum + 0.5 * (base - minimum) * (1 + math.cos(math.pi * t / duration)) if t < duration else minimum

    for epoch in range(epochs):
        scope["epoch"] = epoch
        exec(before, scope)
        if dataset == "mimic9" and epoch > 0:
            reference_lr = reference(epoch + warmup)
        actual = []
        expected = []
        for i in range(batches):
            expected.append(reference_lr)
            if epoch == 0 and (i + 1) % accumulation == 0:
                if dataset == "mimic9" and i % interval == 0 and i <= warmup * interval:
                    reference_lr = reference(i // interval)
                elif dataset == "skin" and i % interval == 0 and i <= warmup:
                    reference_lr = reference(i // interval)
        if dataset == "skin" and epoch == 0 and batches % accumulation and (batches - 1) % interval == 0 and batches - 1 <= warmup:
            reference_lr = reference((batches - 1) // interval)

        def stream():
            for _ in range(batches):
                actual.append(optimizer.param_groups[0]["lr"])
                yield batch

        trainer.train_one_epoch(model, None, stream(), optimizer, accumulation_steps=accumulation,
                                lambda_label=0, scheduler=scheduler, epoch=epoch,
                                warmup_iterations=warmup, warmup_interval=interval,
                                rad_warmup=dataset == "mimic9")
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(reference_lr)
        if dataset == "mimic9" and epoch == 0:
            saved_optimizer = copy.deepcopy(optimizer.state_dict())
            saved_scheduler = copy.deepcopy(scheduler.state_dict())
            resumed_model = torch.nn.Linear(1, 1)
            resumed_optimizer = torch.optim.SGD(resumed_model.parameters(), lr=base)
            resumed_scheduler = CosineLRScheduler(resumed_optimizer, t_initial=duration, lr_min=minimum,
                                                   warmup_t=warmup, warmup_lr_init=initial,
                                                   warmup_prefix=True, cycle_limit=1)
            resumed_optimizer.load_state_dict(saved_optimizer)
            resumed_scheduler.load_state_dict(saved_scheduler)
            resume_scope = dict(scope, scheduler=resumed_scheduler, epoch=1)
            exec(before, resume_scope)
            assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(reference(1 + warmup))
        exec(after, scope)
        if dataset == "skin" and epoch + 1 < epochs:
            reference_lr = reference(epoch + 1)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(reference_lr)
