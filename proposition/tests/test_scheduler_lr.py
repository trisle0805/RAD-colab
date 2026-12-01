"""Compare P1's real trainer with the RAD scheduler loop."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from factory.utils import AttrDict
from scheduler import create_scheduler
from proposition.engine import trainer

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("accumulation", [1, 2])
def test_mimic9_batch_schedule_matches_rad(monkeypatch, accumulation):
    config = yaml.safe_load((ROOT / 'configs/mimic9.yaml').read_text(encoding='utf-8'))
    schedule = config['schedular']
    batches = 205  # Same number for both loops, including a short final P1 window.

    def setup():
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(config['optimizer']['lr']))
        scheduler, _ = create_scheduler(AttrDict(schedule), optimizer)
        return model, optimizer, scheduler

    def objective(model, _loss, batch, **kwargs):
        value = model(batch.labels).sum()
        prediction = SimpleNamespace(probabilities=batch.labels)
        return SimpleNamespace(total=value, proposition=value, pecl=value * 0,
                               pecl_text=value * 0, pecl_image=value * 0,
                               label=None, model_output=SimpleNamespace(proposition=prediction, label=None))

    monkeypatch.setattr(trainer, 'compute_objective', objective)
    batch = SimpleNamespace(labels=torch.ones(1, 1))
    model, optimizer, scheduler = setup()
    _, rad_optimizer, rad_scheduler = setup()
    for epoch in range(schedule['epochs']):
        if epoch:
            scheduler.step(epoch + schedule['warmup_epochs'])
            rad_scheduler.step(epoch + schedule['warmup_epochs'])
        print(f"Epoch {epoch + 1}: P1={optimizer.param_groups[0]['lr']:.10g} RAD={rad_optimizer.param_groups[0]['lr']:.10g}")
        p1_lrs = []
        def stream():
            for _ in range(batches):
                p1_lrs.append(optimizer.param_groups[0]['lr'])
                yield batch
        trainer.train_one_epoch(model, None, stream(), optimizer, accumulation_steps=accumulation,
                                lambda_label=0, scheduler=scheduler, epoch=epoch,
                                warmup_iterations=schedule['warmup_epochs'], rad_warmup=True)
        rad_lrs = []
        for i in range(batches):
            rad_lrs.append(rad_optimizer.param_groups[0]['lr'])
            if (i + 1) % accumulation == 0:
                rad_optimizer.step()
                if epoch == 0 and i % 100 == 0 and i <= schedule['warmup_epochs'] * 100:
                    rad_scheduler.step(i // 100)
                rad_optimizer.zero_grad()
        assert p1_lrs == pytest.approx(rad_lrs)
        assert optimizer.param_groups[0]['lr'] == pytest.approx(rad_optimizer.param_groups[0]['lr'])
        if epoch == 0:
            _, resumed_optimizer, resumed_scheduler = setup()
            resumed_optimizer.load_state_dict(optimizer.state_dict())
            resumed_scheduler.load_state_dict(scheduler.state_dict())
            resumed_scheduler.step(1 + schedule['warmup_epochs'])
            scheduler.step(1 + schedule['warmup_epochs'])
            assert resumed_optimizer.param_groups[0]['lr'] == pytest.approx(optimizer.param_groups[0]['lr'])


def test_epoch_step_after_checkpoint_for_resume():
    tree = ast.parse((ROOT / 'main_proposition.py').read_text(encoding='utf-8'))
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name) and node.target.id == 'epoch')
    step = next(node for node in loop.body if isinstance(node, ast.If)
                and ast.unparse(node.test) == "args.dataset == 'mimic9' and epoch > 0")
    assert "scheduler.step(epoch + int(config['schedular'].get('warmup_epochs', 0)))" in ast.unparse(step)
    checkpoints = [node for node in ast.walk(loop) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == 'save_checkpoint']
    assert len(checkpoints) == 2
    assert all(step.lineno < node.lineno for node in checkpoints)
