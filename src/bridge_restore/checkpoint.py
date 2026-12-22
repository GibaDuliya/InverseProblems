"""Atomic trusted checkpoints including optimizer, configuration and RNG."""
from pathlib import Path
import os
import tempfile
import torch

from .rng import capture_rng_state, restore_rng_state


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
