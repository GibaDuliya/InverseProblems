"""Random state shared by training and evaluation."""
from contextlib import contextmanager
import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_evaluation_seed(training_seed, evaluation_seed, split):
    if evaluation_seed is not None:
        if type(evaluation_seed) is not int or not 0 <= evaluation_seed < 2**32:
            raise ValueError("evaluation.seed must be a nonnegative 32-bit integer")
        return evaluation_seed
    offset = {"val": 1, "test": 2}[split]
    return (training_seed + offset) % 2**32


def capture_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


@contextmanager
def isolated_rng(seed):
    state = capture_rng_state()
    try:
        seed_everything(seed)
        yield
    finally:
        restore_rng_state(state)
