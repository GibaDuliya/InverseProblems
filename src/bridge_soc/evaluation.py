"""SOC evaluation settings and reward metrics for the shared evaluator."""
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch
import yaml

from bridge_restore.evaluation.config import EvaluationConfig
from bridge_restore.evaluation.evaluator import RestorationEvaluator, evaluation_subset
from bridge_restore.evaluation.selection import validate_criteria
from bridge_restore.rng import resolve_evaluation_seed

from .adjoint_matching import reward_image
from .config import EVALUATION_FIELDS
from .sampling import SOCSampler


def resolve_evaluation(base, config):
    profile = asdict(base.evaluation)
    if not base.evaluation.enabled and base.data.factory.endswith(":CelebADataset"):
        path = Path("configs/celeba_medium_abm_T1.yaml")
        profile = yaml.safe_load(path.read_text())["evaluation"]
    options = {key: profile[key] for key in EVALUATION_FIELDS & profile.keys()}
    options.update(config.evaluation)
    for key in ("subset_size", "test_subset_size", "batch_size"):
        value = options.get(key)
        if (value is not None or key == "batch_size") and (type(value) is not int or value < 1):
            raise ValueError(f"evaluation.{key} must be a positive integer or a supported null")
    seed = options["subset_seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("evaluation.subset_seed must be a nonnegative 32-bit seed")
    for key in ("metrics", "test_metrics"):
        metrics = options.get(key)
        if key == "test_metrics" and metrics is None:
            continue
        if not isinstance(metrics, dict) or not metrics or "reward" in metrics:
            raise ValueError(f"evaluation.{key} must specify restoration metrics")
    if "seed" in options and (type(options["seed"]) is not int or not 0 <= options["seed"] < 2**32):
        raise ValueError("evaluation.seed must be a nonnegative 32-bit seed")
    if options.get("reward_input", config.reward.input) not in ("raw", "clipped"):
        raise ValueError("evaluation.reward_input must be raw or clipped")
    if "criteria" in options:
        validate_criteria(options["criteria"], {"reward", *options["metrics"]})
        if options["criteria"].get("reward") != {"metric": "reward", "mode": "max", "test": True}:
            raise ValueError("SOC requires maximization of reward for its final test")
        if any(rule["test"] for name, rule in options["criteria"].items() if name != "reward"):
            raise ValueError("SOC tests only the reward winner")
    return options


def split_config(config, split):
    # EvaluationConfig validates a baseline criterion. SOC selection is handled by the trainer.
    profile = EvaluationConfig(**{key: value for key, value in config.evaluation.items()
                                  if key in EVALUATION_FIELDS}, enabled=True, weights="raw",
                               interval=config.training.validation_interval,
                               selection_metric=next(iter(config.evaluation["metrics"])))
    if split == "val":
        return profile
    metrics = profile.test_metrics or profile.metrics
    return replace(profile, subset_size=profile.test_subset_size, metrics=metrics,
                   visual_samples_path=profile.test_visual_samples_path,
                   selection_metric=next(iter(metrics)))


def evaluation_ids(dataset, config, split):
    profile = split_config(config, split)
    indices, visual_ids = evaluation_subset(dataset, profile, split)
    if "kid" in profile.metrics and len(indices) < (profile.metrics["kid"] or {}).get("subset_size", 1000):
        raise ValueError(f"{split} subset is too small for KID")
    return {"sample_ids": [dataset.sample_ids[i] for i in indices], "visual_ids": visual_ids}


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(item, device) for item in value)
    return value


def build_evaluator(data, sampler, config, split):
    profile = split_config(config, split)
    seed = resolve_evaluation_seed(config.seed, config.evaluation.get("seed"), split)
    num_steps = config.evaluation.get("num_steps", sampler.num_steps)
    if num_steps != sampler.num_steps:
        sampler = SOCSampler(sampler.bridge, num_steps=num_steps,
                             start_offset=sampler.start_offset, clip_output=sampler.clip_output)
    loader = data.val_loader if split == "val" else data.test_loader
    return RestorationEvaluator(loader.dataset, data.corruption, sampler, profile,
                                config.training.device, split, seed=seed)


def compute_reward_metrics(result, batch, *, reward, config):
    terminal = result.raw_reconstruction
    mode = config.evaluation.get("reward_input", config.reward.input)
    images = reward_image(terminal, mode)
    batch = to_device(batch, terminal.device)
    metrics = {}
    if config.reward.name == "clipiqa":
        components = reward.components(images)
        names = ("overall", "sharpness", "edges", "resolution", "noise")
        for name, scores in zip(names, components.unbind(dim=1)):
            metrics[f"clipiqa_{name}"] = scores
        values = components.mean(dim=1)
    else:
        values = reward(images, batch)
    metrics["reward"] = values
    if "reward_input" in config.evaluation:
        metrics["raw_reward"] = values if mode == "raw" else reward(terminal, batch)
        metrics["clipped_reward"] = values if mode == "clipped" else reward(terminal.clamp(-1, 1), batch)
        metrics["outside_fraction"] = (terminal.abs() > 1).flatten(1).float().mean(1)
    return metrics


def evaluate_model(evaluator, model, reward, config, provenance, *, weights):
    extra_metrics = partial(compute_reward_metrics, reward=reward, config=config)
    report = evaluator.evaluate(model, extra_metrics=extra_metrics)
    mode = config.evaluation.get("reward_input", config.reward.input)
    report.protocol["config"]["weights"] = weights
    report.protocol.update(
        split=evaluator.split, weights=weights, nfe=report.summary["nfe"],
        reward={"name": config.reward.name, "input": mode},
        teacher=provenance["teacher"], bridge=provenance["bridge"],
        split_checksum=provenance["split_checksum"], corruption=provenance["corruption"],
    )
    return report
