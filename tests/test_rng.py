import random
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bridge_restore.bridge import VEBridge
from bridge_restore.evaluation import EvaluationConfig, RestorationEvaluator
from bridge_restore.models import build_model
from bridge_restore.rng import capture_rng_state, resolve_evaluation_seed, seed_everything
from bridge_restore.sampling import SDESampler
from bridge_restore.training import Trainer
from bridge_soc.config import ControlConfig, RewardConfig, SOCConfig, SOCTrainingConfig
from bridge_soc.evaluation import build_evaluator, evaluate_model
from bridge_soc.sampling import SOCSampler
from bridge_soc.training import SOCTrainer


def assert_rng_equal(expected):
    actual = capture_rng_state()
    assert actual["python"] == expected["python"]
    np.testing.assert_equal(actual["numpy"], expected["numpy"])
    assert torch.equal(actual["torch"], expected["torch"])
    torch.testing.assert_close(actual["cuda"], expected["cuda"], rtol=0, atol=0)


def test_seed_resolution():
    assert resolve_evaluation_seed(42, None, "val") == 43
    assert resolve_evaluation_seed(42, None, "test") == 44
    assert resolve_evaluation_seed(42, 0, "test") == 0
    assert resolve_evaluation_seed(2**32 - 1, None, "val") == 0
    with pytest.raises(ValueError, match="evaluation.seed"):
        EvaluationConfig(seed=True)


@pytest.mark.parametrize("split", ["val", "test"])
def test_evaluator_isolates_rng_and_replays_noise(loaders, monkeypatch, split, rng_device):
    from bridge_restore.evaluation import evaluator as module

    build = module.build_metrics

    def consume_rng():
        random.random()
        np.random.rand()
        torch.rand(3)
        torch.rand(3, device=rng_device)

    def build_metrics(*args):
        consume_rng()
        return build(*args)

    monkeypatch.setattr(module, "build_metrics", build_metrics)
    before = capture_rng_state()
    sampler = SDESampler(VEBridge(), num_steps=2)
    config = EvaluationConfig(subset_size=2, batch_size=1)
    evaluator = RestorationEvaluator(loaders[1].dataset, None, sampler, config,
                                     rng_device, split, seed=19)
    assert_rng_equal(before)
    model = torch.nn.Identity()
    draws = []

    def sample(model, observation, generator):
        assert not model.training
        consume_rng()
        noise = torch.randn(observation.shape, generator=generator, device=observation.device)
        draws.append(noise)
        return SimpleNamespace(reconstruction=noise, nfe=1)

    monkeypatch.setattr(sampler, "sample", sample)
    for _ in range(2):
        report = evaluator.evaluate(model)
        assert report.protocol["evaluation_seed"] == 19
        assert model.training
        assert_rng_equal(before)
    assert not torch.equal(draws[0], draws[1])
    assert torch.equal(draws[0], draws[2])
    assert torch.equal(draws[1], draws[3])

    def fail(result, batch):
        consume_rng()
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        evaluator.evaluate(model, extra_metrics=fail)
    assert_rng_equal(before)
    assert model.training


@pytest.mark.parametrize("mode", ["bm", "abm"])
def test_training_independent_of_validation(mode, tiny_config, loaders, tmp_path, rng_device):
    tiny_config.training.device = rng_device
    data = SimpleNamespace(corruption=None, test_loader=loaders[2])

    def run(name, enabled, interval, size, steps):
        config = deepcopy(tiny_config)
        config.output_dir = str(tmp_path / name)
        config.training.max_steps = 4
        config.model.mode = mode
        config.sampling.num_steps = steps
        config.evaluation = EvaluationConfig(enabled=enabled, interval=interval, subset_size=size,
                                             batch_size=size, final_test=True)
        seed_everything(config.seed)
        bridge = VEBridge(**asdict(config.bridge))
        model = build_model(config.model, bridge, 8)
        trainer = Trainer(model, bridge, *loaders[:2], config, "split", {}, data)
        trainer.fit()
        return model.state_dict(), trainer.ema.state_dict(), trainer.optimizer.state_dict()

    expected = run("frequent", True, 1, 2, 3)
    rng = capture_rng_state()
    for settings in (("rare", True, 3, 1, 2), ("loss", False, 1, 2, 3)):
        actual = run(*settings)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert_rng_equal(rng)


@pytest.fixture
def make_soc_trainer(tiny_config, loaders, tmp_path, rng_device):
    data = SimpleNamespace(train_loader=loaders[0], val_loader=loaders[1],
                           test_loader=loaders[2], corruption=None)
    bridge = VEBridge(**asdict(tiny_config.bridge))
    teacher = build_model(tiny_config.model, bridge, 8).to(rng_device)
    config = SOCConfig(
        control=ControlConfig("teacher.pt"), reward=RewardConfig("jpeg_consistency", "raw"),
        training=SOCTrainingConfig(beta=1., device=rng_device, batch_size=2),
        output_dir=str(tmp_path), evaluation={"seed": 17, "batch_size": 1, "subset_size": 2,
                                             "metrics": {"mse": {}}},
    )

    def reward(images, batch):
        return -images.square().flatten(1).mean(1)

    provenance = {"split_checksum": "split", "teacher": {}, "bridge": asdict(tiny_config.bridge),
                  "corruption": {}}
    sampler = SOCSampler(bridge, num_steps=2)
    def make(name, interval=1, size=2, solver="euler"):
        output = tmp_path / name
        output.mkdir(exist_ok=True)
        cfg = replace(config, output_dir=str(output),
                      training=replace(config.training, validation_interval=interval, max_steps=4,
                                       adjoint_solver=solver),
                      evaluation={**config.evaluation, "subset_size": size})
        seed_everything(cfg.seed)
        return SOCTrainer(teacher, deepcopy(teacher).requires_grad_(True), sampler, reward, data, cfg, provenance)

    return make


def test_soc_validation_preserves_rng_and_pairs_noise(make_soc_trainer):
    trainer = make_soc_trainer("validation")
    before = capture_rng_state()
    trainer.validate()
    assert_rng_equal(before)

    student_report = trainer._report(trainer.evaluator, "val", 0)
    torch.rand(12)
    independent = build_evaluator(trainer.data, trainer.sampler, trainer.config, "val")
    teacher_report = evaluate_model(independent, trainer.teacher, trainer.reward, trainer.config,
                                    trainer.provenance, weights="ema")
    assert student_report.per_image == teacher_report.per_image
    assert all("teacher/reward" not in row for row in student_report.per_image)
    assert student_report.protocol["evaluation_seed"] == teacher_report.protocol["evaluation_seed"] == 17


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_soc_training_independent_of_validation(make_soc_trainer, rng_device, solver):
    def run(name, interval, size):
        trainer = make_soc_trainer(name, interval, size, solver=solver)
        get_state = torch.cuda.get_rng_state if rng_device == "cuda" else torch.get_rng_state
        before = get_state()
        trainer.fit(final_test=False)
        assert not torch.equal(before, get_state())
        return trainer.student.state_dict(), trainer.optimizer.state_dict(), trainer.train_ids

    expected = run("frequent", 1, 2)
    rng = capture_rng_state()
    for settings in (("rare", 3, 2), ("smaller", 1, 1)):
        weights, optimizer, ids = run(*settings)
        torch.testing.assert_close((weights, optimizer), expected[:2], rtol=0, atol=0)
        assert ids == expected[2]
        assert_rng_equal(rng)


def assert_same_training_state(full, resumed, *keys):
    for key in (*keys, "step", "samples_seen", "data_position", "optimizer"):
        torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
    np.testing.assert_equal(full["rng"]["numpy"], resumed["rng"]["numpy"])
    for key in ("torch", "cuda", "python"):
        torch.testing.assert_close(full["rng"][key], resumed["rng"][key], rtol=0, atol=0)


@pytest.mark.parametrize("mode,split", [("bm", 5), ("abm", 6)])
def test_resume_after_final_test(tiny_config, loaders, tmp_path, mode, split, monkeypatch, rng_device):
    tiny_config.training.device = rng_device
    from bridge_restore.checkpoint import load_checkpoint
    from bridge_restore import training

    tiny_config.model.mode = mode
    tiny_config.training.grad_accum_steps = 2
    tiny_config.training.checkpoint_interval = None
    tiny_config.sampling.num_steps = 2
    tiny_config.evaluation = EvaluationConfig(enabled=True, interval=4, subset_size=2, final_test=True)
    data = SimpleNamespace(corruption=None, test_loader=loaders[2])
    positions = []
    iterator = training.training_iterator

    def track(loader, seed, epoch, offset):
        positions.append((epoch, offset))
        return iterator(loader, seed, epoch, offset)

    monkeypatch.setattr(training, "training_iterator", track)

    def run(name, steps, resume=False):
        config = deepcopy(tiny_config)
        config.output_dir = str(tmp_path / name)
        config.training.max_steps = steps
        seed_everything(config.seed)
        bridge = VEBridge(**asdict(config.bridge))
        trainer = Trainer(build_model(config.model, bridge, 8), bridge, *loaders[:2],
                          config, "split", {}, data)
        if resume:
            trainer.resume(trainer.last_path)
        trainer.fit()
        assert (trainer.output_dir / "test/psnr/summary.json").exists()
        return load_checkpoint(trainer.last_path)

    full = run("full", 12)
    partial = run("split", split)
    assert partial["step"] == partial["last_validation_step"] == split
    positions.clear()
    resumed = run("split", 12, resume=True)
    assert positions[0] == (split // 2, 2 * (split % 2))
    assert_same_training_state(full, resumed, "model", "ema", "scaler", "consecutive_overflows")


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_soc_resume_after_final_test(make_soc_trainer, solver):
    from bridge_restore.checkpoint import load_checkpoint, save_checkpoint

    def run(name, steps, resume=False):
        trainer = make_soc_trainer(name, interval=4, solver=solver)
        trainer.config = replace(trainer.config, training=replace(
            trainer.config.training, max_steps=steps, grad_accum_steps=2))
        if resume:
            trainer.resume(trainer.last_path)
        trainer.fit()
        assert (trainer.output / "test/reward/summary.json").exists()
        return load_checkpoint(trainer.last_path)

    full = run("full", 12)
    partial = run("split", 5)
    assert partial["step"] == partial["last_validation_step"] == 5
    other_solver = "heun" if solver == "euler" else "euler"
    trainer = make_soc_trainer("split", interval=4, solver=other_solver)
    trainer.config = replace(trainer.config, training=replace(
        trainer.config.training, max_steps=12, grad_accum_steps=2))
    with pytest.raises(ValueError, match="training.adjoint_solver"):
        trainer.resume(trainer.last_path)
    if solver == "euler":
        # Older checkpoints predate the solver option and used Euler.
        partial["config"]["training"].pop("adjoint_solver")
        save_checkpoint(trainer.last_path, partial)
    resumed = run("split", 12, resume=True)
    assert full["train_ids"] == resumed["train_ids"]
    assert_same_training_state(full, resumed, "student")
