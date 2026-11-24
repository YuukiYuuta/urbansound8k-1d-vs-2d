"""UrbanSound8K official 10-fold split and GPU-resident data.

Splits are selected by the official ``fold`` column and checked for
clip-level leakage.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ALL_FOLDS = set(range(1, 11))


@dataclass(frozen=True)
class FoldSplit:
    """Fold assignment for one run.

    Attributes:
        train_folds: Fold numbers used for training.
        val_fold: Fold number used for validation and monitoring.
        test_fold: Fold number held out for testing.
    """
    train_folds: tuple[int, ...]
    val_fold: int
    test_fold: int


def fold_split(test_fold: int) -> FoldSplit:
    """Returns the fold assignment for a given test fold.

    The validation fold is the one after the test fold, wrapping from 10
    to 1. The training folds are the remaining eight.

    Args:
        test_fold: Test fold number, from 1 to 10.

    Returns:
        The FoldSplit for this test fold.

    Raises:
        AssertionError: If test_fold is outside 1 to 10 or the split
            fails the overlap checks.
    """
    assert test_fold in ALL_FOLDS
    val_fold = test_fold % 10 + 1
    train = tuple(sorted(ALL_FOLDS - {test_fold, val_fold}))
    split = FoldSplit(train, val_fold, test_fold)
    assert_no_fold_overlap(split)
    return split


def assert_no_fold_overlap(split: FoldSplit) -> None:
    """Checks that the train, validation and test folds are disjoint.

    Args:
        split: Fold assignment to check.

    Raises:
        AssertionError: If the folds overlap, or the training folds are not
            eight in number, or the three groups do not cover all ten folds.
    """
    train = set(split.train_folds)
    assert split.val_fold != split.test_fold, "Validation and test folds coincide"
    assert split.val_fold not in train, "Validation fold leaked into training folds"
    assert split.test_fold not in train, "Test fold leaked into training folds"
    assert len(train) == 8, f"Expected 8 training folds, got {len(train)}"
    assert train | {split.val_fold, split.test_fold
                   } == ALL_FOLDS, "Splits do not cover all 10 folds"


def load_meta(cache_dir: str | Path) -> pd.DataFrame:
    """Loads the clip metadata cached as meta.csv.

    Args:
        cache_dir: Directory containing meta.csv.

    Returns:
        A DataFrame with one row per clip, in index order.

    Raises:
        AssertionError: If the file does not hold 8732 clips with
            consecutive ``idx`` values.
    """
    meta = pd.read_csv(Path(cache_dir) / "meta.csv")
    assert len(meta) == 8732 and (meta["idx"].to_numpy() == np.arange(
        len(meta))).all()
    return meta


def split_indices(meta: pd.DataFrame,
                  split: FoldSplit) -> dict[str, np.ndarray]:
    """Returns row indices of the train, validation and test clips.

    Selection uses only the official ``fold`` column. Clip-level leakage
    checks run on both the row indices and the file names.

    Args:
        meta: Clip metadata with ``fold`` and ``slice_file_name`` columns.
        split: Fold assignment to apply.

    Returns:
        A dict with keys "train", "val" and "test" mapping to arrays of
        integer row indices.
    """
    folds = meta["fold"].to_numpy()
    idx = {
        "train": np.flatnonzero(np.isin(folds, split.train_folds)),
        "val": np.flatnonzero(folds == split.val_fold),
        "test": np.flatnonzero(folds == split.test_fold),
    }
    names = {
        k: set(meta["slice_file_name"].to_numpy()[v]) for k, v in idx.items()
    }
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(idx[a]) & set(
            idx[b]), f"Index overlap between {a} and {b}"
        assert not names[a] & names[b], f"File overlap between {a} and {b}"
    assert sum(len(v) for v in idx.values()) == len(meta)
    return idx


class GPUData:
    """Dataset tensors held on one device.

    The waveforms take about 3.1 GB as float32. The optional GAF and MTF
    tensors take about 0.9 GB as float16.
    """

    def __init__(self,
                 cache_dir: str | Path,
                 device: torch.device,
                 load_wave: bool = True,
                 load_gafmtf: bool = False):
        """Loads the cached arrays onto the device.

        Args:
            cache_dir: Directory with meta.csv, waveforms.npy and gafmtf.npy.
            device: Device that holds the tensors.
            load_wave: Whether to load the waveforms.
            load_gafmtf: Whether to load the GAF and MTF images.
        """
        cache_dir = Path(cache_dir)
        self.meta = load_meta(cache_dir)
        self.labels = torch.as_tensor(self.meta["classID"].to_numpy().copy(),
                                      dtype=torch.long,
                                      device=device)
        self.wave = torch.from_numpy(np.load(
            cache_dir / "waveforms.npy")).to(device) if load_wave else None
        self.gafmtf = torch.from_numpy(np.load(
            cache_dir / "gafmtf.npy")).to(device) if load_gafmtf else None
        self.device = device

    def batches(self,
                indices: np.ndarray,
                batch_size: int,
                shuffle: bool,
                generator: torch.Generator | None = None,
                drop_last: bool = False):
        """Yields batches of row indices on the device.

        Args:
            indices: Row indices to iterate over.
            batch_size: Number of indices per batch.
            shuffle: Whether to permute the indices first.
            generator: Optional CPU generator for the permutation.
            drop_last: Whether to skip a final batch that is smaller than
                batch_size.

        Yields:
            A LongTensor of up to batch_size row indices.
        """
        idx = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        if shuffle:
            idx = idx[torch.randperm(len(idx),
                                     generator=generator,
                                     device="cpu").to(self.device)]
        n = len(idx) - (len(idx) % batch_size if drop_last else 0)
        for s in range(0, n, batch_size):
            yield idx[s:s + batch_size]
