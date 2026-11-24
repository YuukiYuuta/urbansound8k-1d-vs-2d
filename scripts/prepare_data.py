"""Caches UrbanSound8K clips as fixed-length waveforms and GAF/MTF images.

Loads every clip, converts it to mono, resamples it to 22050 Hz, zero-pads or
center-crops it to 88,200 samples, and writes data/cache/waveforms.npy and
data/cache/meta.csv. With --gafmtf, it also builds the 3-channel GASF, GADF and
MTF images of the log-RMS envelope from waveforms.npy.

Usage:
    python scripts/prepare_data.py
        Writes the waveform cache.
    python scripts/prepare_data.py --gafmtf
        Writes the GAF/MTF images. Needs waveforms.npy.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config  # noqa: E402


def fix_length(x: np.ndarray, n: int) -> np.ndarray:
    """Pads or center-crops a signal to a fixed number of samples.

    Args:
        x: One-dimensional signal.
        n: Target number of samples.

    Returns:
        Array with exactly n samples. Short signals are zero-padded on the
        right. Long signals are cropped around their center.
    """
    if len(x) < n:
        return np.pad(x, (0, n - len(x)))
    if len(x) > n:
        start = (len(x) - n) // 2
        return x[start:start + n]
    return x


def load_clip(path: Path, sr: int, n: int,
              quality: str) -> tuple[np.ndarray, int, int, int]:
    """Loads one clip as a mono waveform of fixed length.

    Args:
        path: Path to the audio file.
        sr: Target sampling rate in Hz.
        n: Target number of samples.
        quality: soxr resampling quality preset, such as "HQ" or "VHQ".

    Returns:
        Tuple (waveform, original sampling rate, original length in frames,
        original channel count). The waveform is float32 with n samples.
    """
    # The raw array has shape (frames, channels).
    x, sr_orig = sf.read(str(path), dtype="float32", always_2d=True)
    channels, orig_len = x.shape[1], x.shape[0]
    x = x.mean(axis=1)
    if sr_orig != sr:
        x = soxr.resample(x, sr_orig, sr, quality=quality).astype(np.float32)
    return fix_length(x, n), sr_orig, orig_len, channels


def prepare_waveforms(cfg: dict) -> None:
    """Writes the fixed-length waveform cache and its metadata table.

    Args:
        cfg: Parsed configuration with the paths, audio and class settings.

    Raises:
        AssertionError: If the clip count or the class order does not match
            the dataset.
    """
    root = Path(cfg["paths"]["dataset_root"])
    cache = Path(cfg["paths"]["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    sr, n = cfg["audio"]["sr"], cfg["audio"]["n_samples"]
    assert n == int(round(sr * cfg["audio"]["duration_s"]))
    quality = {"soxr_hq": "HQ", "soxr_vhq": "VHQ"}[cfg["audio"]["resampler"]]

    meta = pd.read_csv(root / "metadata" / "UrbanSound8K.csv")
    assert len(meta) == 8732, f"Expected 8732 clips, found {len(meta)}"
    # Class indices must follow the order listed in the config.
    for name, cid in meta.groupby("class")["classID"].first().items():
        assert cfg["classes"][
            cid] == name, f"Class order mismatch: {cid} -> {name}"

    out = np.lib.format.open_memmap(cache / "waveforms.npy",
                                    mode="w+",
                                    dtype=np.float32,
                                    shape=(len(meta), n))
    info = [None] * len(meta)

    def work(i: int):
        row = meta.iloc[i]
        path = root / "audio" / f"fold{row['fold']}" / row["slice_file_name"]
        x, sr_orig, orig_len, ch = load_clip(path, sr, n, quality)
        out[i] = x
        info[i] = (sr_orig, orig_len, ch)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(
            tqdm(ex.map(work, range(len(meta))),
                 total=len(meta),
                 desc="waveforms"))
    out.flush()

    meta = meta.copy()
    meta.insert(0, "idx", np.arange(len(meta)))
    meta["orig_sr"], meta["orig_len"], meta["orig_channels"] = zip(*info)
    meta.to_csv(cache / "meta.csv", index=False)
    print(f"Saved {out.shape} to {cache / 'waveforms.npy'}")
    print(meta.groupby("fold").size().to_string())


def prepare_gafmtf(cfg: dict) -> None:
    """Builds the GAF and MTF image cache from the log-RMS envelope.

    Reads waveforms.npy written by prepare_waveforms and writes gafmtf.npy.

    Args:
        cfg: Parsed configuration with the paths and the gafmtf settings.
    """
    import librosa
    from pyts.image import GramianAngularField, MarkovTransitionField

    cache = Path(cfg["paths"]["cache_dir"])
    g = cfg["gafmtf"]
    wav = np.load(cache / "waveforms.npy", mmap_mode="r")
    env = np.stack([
        librosa.feature.rms(y=np.asarray(w),
                            frame_length=g["frame_length"],
                            hop_length=g["hop_length"],
                            center=True)[0] for w in tqdm(wav, desc="envelope")
    ])
    # Envelope shape is (8732 clips, 268 frames).
    env = np.log(env + g["log_eps"]).astype(np.float64)

    size = g["paa_size"]
    gasf = GramianAngularField(image_size=size,
                               method="summation",
                               sample_range=(-1, 1)).fit_transform(env)
    gadf = GramianAngularField(image_size=size,
                               method="difference",
                               sample_range=(-1, 1)).fit_transform(env)
    mtf = MarkovTransitionField(image_size=size,
                                n_bins=g["mtf_n_bins"],
                                strategy=g["mtf_strategy"]).fit_transform(env)
    # Image shape is (8732 clips, 3 channels, 128, 128).
    imgs = np.stack([gasf, gadf, mtf], axis=1).astype(np.float16)
    np.save(cache / "gafmtf.npy", imgs)
    print(f"Saved {imgs.shape} to {cache / 'gafmtf.npy'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--gafmtf",
                    action="store_true",
                    help="build GAF/MTF images instead of waveforms")
    args = ap.parse_args()
    cfg = load_config(args.config)
    prepare_gafmtf(cfg) if args.gafmtf else prepare_waveforms(cfg)
