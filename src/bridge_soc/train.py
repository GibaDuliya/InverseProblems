"""Train a VE-bridge denoiser with Adjoint Matching."""
import argparse
from dataclasses import asdict, replace
import hashlib
from math import ceil
from pathlib import Path

import yaml

from bridge_restore.checkpoint import checkpoint_weights, load_checkpoint
from bridge_restore.rng import seed_everything
from bridge_restore.config import config_from_dict
from bridge_restore.data.splits import save_manifest

from .config import load_soc_config
from .data import build_soc_data
from .evaluation import resolve_evaluation
from .initialization import initialize_control_denoiser, teacher_from_state
from .rewards.jpeg import JPEGConsistencyReward
from .sampling import SOCSampler
from .training import SOCTrainer


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(config):
    seed_everything(config.seed)
    state = load_checkpoint(config.control.teacher_checkpoint)
    if state.get("kind") == "bridge_soc":
        raise ValueError("Expected a base BM/ABM teacher checkpoint")
    base = config_from_dict(state["config"])
    if base.split.mode != "official":
        base.split = replace(base.split, mode="load")
    data = build_soc_data(base, config.training.batch_size, config.seed, config.reward.name)
    if (data.split_manifest.checksum != state["split_checksum"]
            or data.corruption.to_config() != state["corruption_description"]):
        raise ValueError("Teacher checkpoint does not match the split or corruption")
    if not len(data.train_loader) or not len(data.val_loader):
        raise ValueError("SOC requires nonempty training and validation splits")

    steps_per_pass = ceil(len(data.train_loader) / config.training.grad_accum_steps)
    budget = config.training.max_steps or steps_per_pass
    config = replace(config, training=replace(config.training, max_steps=budget),
                     evaluation=resolve_evaluation(base, config))
    print(f"train_images={len(data.train_loader.dataset)} steps_per_pass={steps_per_pass} "
          f"max_steps={budget} partial_pass={budget < steps_per_pass}", flush=True)

    if config.control.teacher_weights is None:
        control = replace(config.control, teacher_weights=checkpoint_weights(state))
        config = replace(config, control=control)
    reference = {"sha256": _file_digest(config.control.teacher_checkpoint),
                 "weights": config.control.teacher_weights}
    teacher = teacher_from_state(state, config.control.teacher_weights, config.training.device)
    del state
    sampling = asdict(base.sampling)
    sampling.update({key: value for key, value in asdict(config.sampling).items() if value is not None})
    config = replace(config, sampling=replace(config.sampling, **sampling))
    sampler = SOCSampler(teacher.bridge, **sampling)
    if config.reward.name == "clipiqa":
        from .rewards.clipiqa import CLIPIQAReward

        reward = CLIPIQAReward(config.training.device)
    else:
        reward = JPEGConsistencyReward(data.corruption.subsampling).to(config.training.device)
    provenance = {
        "teacher": reference, "architecture": asdict(replace(base.model, mode=config.control.mode or teacher.mode)),
        "image_size": base.data.image_size, "bridge": asdict(base.bridge), "sampling": sampling,
        "split_checksum": data.split_manifest.checksum, "corruption": data.corruption.to_config(),
        "data": asdict(base.data),
    }
    return teacher, sampler, reward, data, config, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--skip-final-test", action="store_true")
    parser.add_argument("--smoke-output", help="Run one train batch and validation in a separate directory")
    args = parser.parse_args(argv)
    config = load_soc_config(args.config)
    if args.smoke_output:
        if args.resume:
            parser.error("--smoke-output cannot be combined with --resume")
        config = replace(config, output_dir=args.smoke_output,
                         training=replace(config.training, max_steps=1, validation_interval=1))
    output = Path(config.output_dir)
    if output.exists() and any(output.iterdir()) and args.resume is None:
        raise ValueError("Output directory is nonempty; use a new directory or --resume")

    teacher, sampler, reward, data, config, provenance = prepare(config)
    student = initialize_control_denoiser(teacher, config.control)
    trainer = SOCTrainer(teacher, student, sampler, reward, data, config, provenance)
    if args.resume is not None:
        trainer.resume(args.resume)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8")
    save_manifest(data.split_manifest, output / "split.json")
    trainer.fit(final_test=not (args.smoke_output or args.skip_final_test))


if __name__ == "__main__":
    main()
