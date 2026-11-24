"""Config loading, paths and seeding."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Loads the experiment config and resolves its paths.

    Args:
        path: Path to a YAML config file. Defaults to
            configs/experiment.yaml in the project root.

    Returns:
        The parsed config. Every value in ``paths`` is an absolute path,
        resolved relative to the project root.
    """
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {
        k: str((PROJECT_ROOT / v).resolve()) for k, v in cfg["paths"].items()
    }
    return cfg


def seed_everything(seed: int, cudnn_benchmark: bool = True) -> None:
    """Seeds the Python, NumPy and PyTorch random number generators.

    Args:
        seed: Seed value.
        cudnn_benchmark: Value for torch.backends.cudnn.benchmark. Enabling
            it speeds up convolutions but makes runs less reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = cudnn_benchmark


def parse_folds(spec: str) -> list[int]:
    """Parses a fold specification into a list of fold numbers.

    Args:
        spec: Comma-separated fold numbers and inclusive ranges, for
            example "1-10", "10" or "1,3,5".

    Returns:
        The fold numbers, with ranges expanded in the order given.

    Raises:
        AssertionError: If any fold number is outside 1 to 10.
    """
    folds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            folds.extend(range(int(a), int(b) + 1))
        else:
            folds.append(int(part))
    assert all(1 <= f <= 10 for f in folds), f"Invalid folds: {folds}"
    return folds
