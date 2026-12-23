"""Distinguish SOC checkpoints from baseline training checkpoints."""
from bridge_restore.bridge import VEBridge
from bridge_restore.checkpoint import checkpoint_weights, load_checkpoint
from bridge_restore.config import ModelConfig
from bridge_restore.models import build_model

from .sampling import SOCSampler


def load_soc_checkpoint(path):
    state = load_checkpoint(path)
    if state.get("kind") != "bridge_soc":
        raise ValueError("Expected a SOC checkpoint")
    return state


def student_parameters(state, weights):
    if weights == "raw":
        return state["student"]
    if weights != "ema":
        raise ValueError("Student weights must be ema or raw")
    if "ema" not in state:
        raise ValueError("SOC checkpoint has no EMA weights")
    return state["ema"]["parameters"]


def load_student(path, device="cpu", *, weights=None):
    """Use the checkpoint's evaluation weights by default, raw for legacy students."""
    state = load_soc_checkpoint(path)
    if weights is None:
        weights = checkpoint_weights(state)
    bridge = VEBridge(**state["bridge"])
    student = build_model(ModelConfig(**state["architecture"]), bridge, state["image_size"])
    student.load_state_dict(student_parameters(state, weights))
    sampler = SOCSampler(bridge, **state["sampling"])
    return student.to(device).eval(), sampler
