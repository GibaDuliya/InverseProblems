from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from bridge_restore.bridge import VEBridge
from bridge_restore.evaluation.selection import BestSelection
from bridge_restore.checkpoint import load_checkpoint, save_checkpoint
from bridge_restore.data.build import build_data
from bridge_restore.models import build_model
from bridge_soc.checkpoint import load_student
from bridge_soc.train import main
from bridge_soc.training import SOCTrainer


@pytest.mark.parametrize("reward_input,clip_output", [("raw", True), ("clipped", False)])
def test_soc_cli_resume_and_inference(tiny_config, tmp_path, monkeypatch, reward_input, clip_output, rng_device):
    pytest.importorskip("jpeglib")
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(57)
    for index in range(10):
        Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(images / f"{index}.png")
    tiny_config.model.mode = "bm"
    tiny_config.data.factory = "bridge_restore.data.datasets:ImageFolderDataset"
    tiny_config.data.kwargs = {"root": str(images)}
    tiny_config.split.mode = "create_if_missing"
    tiny_config.split.manifest_path = str(tmp_path / "split.json")
    tiny_config.split.group_by = "sample"
    tiny_config.split.fractions = [.5, .25, .25]
    tiny_config.sampling.num_steps = 2
    data = build_data(tiny_config.data, tiny_config.split, tiny_config.corruption, 2, 42)
    for split in ("val", "test"):
        ids = getattr(data.split_manifest, f"{split}_ids")
        (tmp_path / f"{split}.json").write_text(json.dumps({"split": split, "sample_ids": ids[:1]}))
    teacher = build_model(tiny_config.model, VEBridge(**asdict(tiny_config.bridge)), 8)
    teacher_path = tmp_path / "teacher.pt"
    save_checkpoint(teacher_path, {
        "format_version": 1, "config": asdict(tiny_config),
        "model": teacher.state_dict(), "ema": {"parameters": teacher.state_dict()},
        "split_checksum": data.split_manifest.checksum, "corruption_description": data.corruption.to_config(),
    })

    cfg = {"control": {"teacher_checkpoint": str(teacher_path), "mode": "abm"},
           "reward": {"name": "jpeg_consistency", "input": reward_input},
           "sampling": {"clip_output": clip_output},
           "evaluation": {"weights": "ema", "subset_size": 2, "test_subset_size": None, "batch_size": 2,
                          "visual_samples_path": str(tmp_path / "val.json"),
                          "test_visual_samples_path": str(tmp_path / "test.json")},
           "training": {"device": rng_device, "batch_size": 2, "grad_accum_steps": 2, "beta": 1000., "max_steps": 1,
                        "validation_interval": 1, "checkpoint_interval": 1}}
    config_path = tmp_path / "soc.yaml"

    def run(directory, steps, resume=None):
        cfg["output_dir"] = str(tmp_path / directory)
        cfg["training"]["max_steps"] = steps
        config_path.write_text(yaml.safe_dump(cfg))
        args = ["--config", str(config_path)]
        if resume:
            args.extend(["--resume", str(resume)])
        main(args)
        return tmp_path / directory / "checkpoints" / "last.pt"

    report = SOCTrainer._report

    def controlled_report(self, evaluator, split, step, weights):
        result = report(self, evaluator, split, step, weights)
        if split == "val":
            result.summary["restoration"]["reward"]["mean"] = {1: -1., 2: -1., 3: -2.}[step]
        return result

    monkeypatch.setattr(SOCTrainer, "_report", controlled_report)
    full = run("full", 3)
    publish = BestSelection.publish

    def interrupt_publish(self, output, state):
        raise RuntimeError("interrupted before best publication")

    monkeypatch.setattr(BestSelection, "publish", interrupt_publish)
    with pytest.raises(RuntimeError, match="interrupted"):
        run("resume", 1)
    monkeypatch.setattr(BestSelection, "publish", publish)
    first = tmp_path / "resume" / "checkpoints" / "last.pt"
    first_state = load_checkpoint(first)
    assert first_state["data_position"] == (0, 2)
    assert first_state["samples_seen"] == 4
    resumed = run("resume", 3, resume=first)
    resumed_state = load_checkpoint(resumed)
    full_state = load_checkpoint(full)
    resumed_weights = resumed_state["student"]
    assert "rollout_rng" not in resumed_state
    for key in ("student", "optimizer", "data_position", "samples_seen", "best"):
        torch.testing.assert_close(resumed_state[key], full_state[key], rtol=0, atol=0)
    np.testing.assert_equal(resumed_state["rng"]["numpy"], full_state["rng"]["numpy"])
    for key in ("python", "torch", "cuda"):
        torch.testing.assert_close(resumed_state["rng"][key], full_state["rng"][key], rtol=0, atol=0)
    assert resumed_state["step"] == 3
    assert resumed_state["samples_seen"] == 9
    assert any(not torch.equal(first_state["student"][key], value) for key, value in resumed_weights.items())
    output = resumed.parents[1]
    best = output / "best" / "reward"
    assert load_checkpoint(best / "checkpoint.pt")["step"] == 1
    assert {p.name for p in best.iterdir()} == {"checkpoint.pt", "validation.json"}
    link = json.loads((best / "validation.json").read_text())
    assert link["report"] == "validation/step_00000001"
    filename = Path(data.split_manifest.val_ids[0]).stem + ".png"
    assert (output / link["report"] / "images" / filename).is_file()
    test = output / "test" / "reward"
    protocol = json.loads((test / "protocol.json").read_text())
    assert protocol["step"] == 1
    assert set(protocol["sample_ids"]) == set(data.split_manifest.test_ids)
    rows = [json.loads(line) for line in (test / "per_image.jsonl").read_text().splitlines()]
    summary = json.loads((test / "summary.json").read_text())
    assert summary["restoration"]["reward"]["mean"] == sum(row["restoration/reward"] for row in rows) / len(rows)

    # Legacy states used one update per batch and contain no selection history.
    cfg["training"]["grad_accum_steps"] = 1
    legacy = run("legacy_source", 1)
    legacy_state = load_checkpoint(legacy)
    legacy_state.pop("train_ids")
    for key in ("soc_protocol_version", "best", "last_validation_step", "samples_seen", "evaluation_samples"):
        del legacy_state[key]
    legacy_state["config"]["training"].pop("grad_accum_steps")
    legacy_state["config"]["training"]["validation_batches"] = 4
    legacy_state["config"].pop("evaluation")
    save_checkpoint(legacy, legacy_state)
    cfg["training"]["validation_interval"] = 2
    migrated = run("legacy_migrated", 3, resume=legacy)
    migrated_state = load_checkpoint(migrated)
    assert migrated_state["best"] == {"step": 1, "value": -1.}
    assert migrated_state["last_validation_step"] == 3
    assert migrated_state["samples_seen"] == 5
    assert migrated_state["train_ids"] == full_state["train_ids"][:5]

    observation = next(iter(data.val_loader))["xT"]
    student, sampler = load_student(resumed)
    baseline, baseline_sampler = load_student(full)
    assert student.mode == "abm"
    torch.testing.assert_close(
        sampler.sample(student, observation, torch.Generator().manual_seed(22)).reconstruction,
        baseline_sampler.sample(baseline, observation, torch.Generator().manual_seed(22)).reconstruction,
        rtol=0, atol=0,
    )

    # Run the shared protocol with two reward criteria in addition to reward.
    from bridge_soc.evaluate_teacher import main as evaluate_teacher

    cfg["sampling"]["clip_output"] = True
    cfg["evaluation"].update(
        seed=21, reward_input="clipped",
        metrics={"psnr": {}, "observation_mse": {}},
        criteria={
            "reward": {"metric": "reward", "mode": "max", "test": True},
            "psnr": {"metric": "psnr", "mode": "max", "test": False},
            "observation_mse": {"metric": "observation_mse", "mode": "min", "test": False},
        },
    )
    cfg["training"]["validation_interval"] = 1
    config_path.write_text(yaml.safe_dump(cfg))
    evaluate_teacher(["--config", str(config_path), "--output", str(tmp_path / "shared")])
    teacher_protocol = json.loads((tmp_path / "shared/teacher/test/protocol.json").read_text())
    for split in ("val", "test"):
        filename = Path(getattr(data.split_manifest, f"{split}_ids")[0]).stem + ".png"
        for folder in (f"teacher/{split}/images", f"references/{split}/gt", f"references/{split}/jpeg"):
            assert (tmp_path / "shared" / folder / filename).is_file()
    assert teacher_protocol["weights"] == "ema"
    assert teacher_protocol["evaluation_seed"] == 21
    assert teacher_protocol["sampler_type"] == "SOCSampler"
    evaluate_teacher(["--config", str(config_path), "--output", str(tmp_path / "repeat"),
                      "--validation-only"])
    for directory in ("shared", "repeat"):
        assert (tmp_path / directory / "teacher/val/per_image.jsonl").is_file()
    assert (tmp_path / "shared/teacher/val/per_image.jsonl").read_bytes() == (
        tmp_path / "repeat/teacher/val/per_image.jsonl").read_bytes()
    assert not (tmp_path / "repeat/teacher/test").exists()
    cfg["sampling"]["num_steps"] = 1
    cfg["evaluation"]["num_steps"] = 2

    def shared_report(self, evaluator, split, step, weights):
        assert self.sampler.num_steps == 1
        assert evaluator.sampler.num_steps == 2
        assert evaluator.seed == 21
        result = controlled_report(self, evaluator, split, step, weights)
        assert result.protocol["reward"]["input"] == "clipped"
        assert "reward_gain" not in result.summary
        assert all("teacher/reward" not in row for row in result.per_image)
        assert "outside_fraction" in result.summary["restoration"]
        if split == "val":
            result.summary["restoration"]["psnr"]["mean"] = float(step)
            result.summary["restoration"]["observation_mse"]["mean"] = abs(step - 2.)
        return result

    monkeypatch.setattr(SOCTrainer, "_report", shared_report)
    shared_first = run("independent_criteria", 1)
    shared_end = run("independent_criteria", 3, resume=shared_first)
    shared_output = shared_end.parents[1]
    for criterion, expected_step in (("reward", 1), ("observation_mse", 2), ("psnr", 3)):
        saved = load_checkpoint(shared_output / "best" / criterion / "checkpoint.pt")
        assert saved["step"] == expected_step
    state = load_checkpoint(shared_end)
    assert len(state["train_ids"]) == state["samples_seen"]
    test_images = shared_output / "test" / "reward" / "images"
    assert [path.name for path in test_images.glob("*.png")] == [
        Path(data.split_manifest.test_ids[0]).stem + ".png"]
    assert json.loads((test_images.parent / "protocol.json").read_text())["step"] == 1


def test_clipiqa_metrics_use_raw_terminal_and_keep_components():
    from types import SimpleNamespace
    from bridge_restore.sampling import SamplingResult
    from bridge_soc.evaluation import compute_reward_metrics

    class Reward:
        def components(self, images):
            return images.flatten(1)

        def __call__(self, images, batch):
            return self.components(images).mean(dim=1)

    raw = torch.tensor([[[[-2., 0., 0.5, 1., 3.]]]])
    result = SamplingResult(raw.clamp(-1, 1), 3, raw)
    config = SimpleNamespace(reward=SimpleNamespace(name="clipiqa", input="clipped"),
                             evaluation={"reward_input": "raw"})
    scores = compute_reward_metrics(result, {}, reward=Reward(), config=config)
    torch.testing.assert_close(scores["reward"], raw.flatten(1).mean(1))
    torch.testing.assert_close(scores["raw_reward"], scores["reward"])
    torch.testing.assert_close(scores["clipped_reward"], result.reconstruction.flatten(1).mean(1))
    torch.testing.assert_close(scores["outside_fraction"], torch.tensor([0.4]))
    assert scores["clipiqa_overall"].item() == -2
    assert scores["clipiqa_noise"].item() == 3
