import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from bridge_restore import training
from bridge_restore.bridge import VEBridge
from bridge_restore.checkpoint import load_checkpoint
from bridge_restore.config import config_from_dict
from bridge_restore.evaluation import EvaluationConfig
from bridge_restore.models import build_model
from bridge_soc.config import SOCTrainingConfig


def make_trainer(config, loaders):
    bridge = VEBridge(**asdict(config.bridge))
    return training.Trainer(build_model(config.model, bridge, 8), bridge, *loaders[:2],
                            config, "split", {}, SimpleNamespace(corruption=None, test_loader=loaders[2]))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("interval", [None, 2])
def test_last_schedule(tiny_config, loaders, monkeypatch, enabled, interval):
    tiny_config.training.max_steps = 6
    tiny_config.training.validation_interval = 4
    tiny_config.training.checkpoint_interval = interval
    tiny_config.evaluation = EvaluationConfig(enabled=enabled, interval=4, subset_size=1)
    trainer = make_trainer(tiny_config, loaders)
    writes = []
    save = training.save_checkpoint

    def track(path, state):
        if path == trainer.last_path:
            writes.append((state["step"], state["last_validation_step"]))
        save(path, state)

    monkeypatch.setattr(training, "save_checkpoint", track)
    trainer.fit()
    expected = [(2, -1)] if interval else []
    assert writes == expected + [(4, 4), (6, 6 if enabled else 4)]
    assert load_checkpoint(trainer.last_path)["step"] == 6


def test_recover_stale_best_and_log(tiny_config, loaders, monkeypatch):
    tiny_config.evaluation = EvaluationConfig(enabled=True, weights="ema", interval=1, subset_size=1)
    trainer = make_trainer(tiny_config, loaders)
    from bridge_restore.evaluation import selection
    evaluate = trainer.evaluator.evaluate
    save = selection.save_checkpoint
    best_path = trainer.output_dir / "best/psnr/checkpoint.pt"

    def improvement(model):
        report = evaluate(model)
        report.summary["restoration"]["psnr"]["mean"] = float(trainer.step)
        return report

    def interrupt(path, state):
        if path == best_path and state["step"] == 2:
            raise RuntimeError("interrupted")
        save(path, state)

    monkeypatch.setattr(trainer.evaluator, "evaluate", improvement)
    monkeypatch.setattr(selection, "save_checkpoint", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        trainer.fit()
    assert load_checkpoint(best_path)["step"] == 1
    assert load_checkpoint(trainer.last_path)["step"] == 2
    log = trainer.output_dir / "metrics.jsonl"
    original = log.read_bytes()
    with log.open("a") as out:
        out.write('{"step": 3}\n{"step":')
    monkeypatch.setattr(selection, "save_checkpoint", save)
    # Simulate the scalar weight option persisted by older runs.
    state = load_checkpoint(trainer.last_path)
    state["config"]["evaluation"]["weights"] = "ema"
    save(trainer.last_path, state)
    resumed = make_trainer(tiny_config, loaders)
    resumed.resume(trainer.last_path)
    resumed.fit()
    assert log.read_bytes() == original
    assert load_checkpoint(best_path)["step"] == 2
    link = best_path.parent / "validation.json"
    assert json.loads(link.read_text())["report"] == "validation/step_00000002"
    link.unlink()
    make_trainer(tiny_config, loaders).resume(trainer.last_path)
    assert json.loads(link.read_text())["step"] == 2


def test_overflow_after_validation_refreshes_last(tiny_config, loaders, monkeypatch):
    tiny_config.training.max_steps = None
    tiny_config.training.max_epochs = 1
    tiny_config.training.validation_interval = 2
    trainer = make_trainer(tiny_config, loaders)
    # Force the third attempt to skip its optimizer update like an AMP overflow.
    scale = iter([8, 8, 8, 8, 8, 4])
    monkeypatch.setattr(trainer.scaler, "get_scale", lambda: next(scale))
    step = trainer.scaler.step
    monkeypatch.setattr(trainer.scaler, "step", lambda opt: step(opt) if trainer.step < 2 else None)
    trainer.fit()
    state = load_checkpoint(trainer.last_path)
    assert state["step"] == state["last_validation_step"] == 2
    assert state["data_position"]["batch"] == 3
    assert state["consecutive_overflows"] == 1
    resumed = make_trainer(tiny_config, loaders)
    resumed.resume(trainer.last_path)
    assert resumed.consecutive_overflows == 1
    assert torch.equal(torch.get_rng_state(), state["rng"]["torch"])


def test_checkpoint_intervals():
    assert config_from_dict({}).training.checkpoint_interval is None
    assert SOCTrainingConfig(beta=1).checkpoint_interval is None
    for value in (None, 1):
        config_from_dict({"training": {"checkpoint_interval": value}})
        SOCTrainingConfig(beta=1, checkpoint_interval=value)
    for value in (0, -1, True):
        with pytest.raises(ValueError):
            config_from_dict({"training": {"checkpoint_interval": value}})
        with pytest.raises(ValueError):
            SOCTrainingConfig(beta=1, checkpoint_interval=value)
