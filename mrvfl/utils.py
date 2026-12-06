"""Small helpers shared by every module: seeding and device choice."""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Make Python, NumPy and PyTorch random numbers reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str = "auto") -> torch.device:
    """Pick a torch device. "auto" prefers CUDA, then Apple MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
