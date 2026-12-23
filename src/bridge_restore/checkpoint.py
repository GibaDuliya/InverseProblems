"""Atomic trusted checkpoints including optimizer, configuration and RNG."""
from pathlib import Path
import os
import json
import tempfile
import torch

from .rng import capture_rng_state, restore_rng_state


def recover_training_log(directory, step, last_validation_step):
    """Discard records beyond the checkpoint and any interrupted final write."""
    path = directory / "metrics.jsonl"
    if not path.exists():
        return
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        temporary = Path(staging) / path.name
        with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as destination:
            for line in source:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break
                if record["step"] > step:
                    break
                if any(key in record for key in ("validation", "validation_loss", "early_stopping")):
                    if last_validation_step is None or record["step"] > last_validation_step:
                        continue
                destination.write(line.rstrip("\n") + "\n")
        temporary.replace(path)


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".checkpoint-")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path, map_location="cpu"):
    """Load only trusted files: optimizer/RNG state needs Python pickle objects."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    if state.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    return state


def checkpoint_weights(state):
    """Infer a single variant for inference, including pre-EMA SOC checkpoints."""
    if "selected_weights" in state:
        return state["selected_weights"]
    if "ema" not in state:
        return "raw"
    weights = state.get("config", {}).get("evaluation", {}).get("weights", "ema")
    return weights if isinstance(weights, str) else weights[0]
