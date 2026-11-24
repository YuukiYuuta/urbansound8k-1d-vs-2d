"""Publication figures: shared style, t-SNE and confusion matrices, filterbanks.

Every figure is saved as a 300 DPI PNG and a vector PDF. Figures carry no
plt.title; captions are written in the manuscript.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MM = 1 / 25.4
CLASS_ABBR = {
    "air_conditioner": "AC",
    "car_horn": "CH",
    "children_playing": "CP",
    "dog_bark": "DB",
    "drilling": "DR",
    "engine_idling": "EI",
    "gun_shot": "GS",
    "jackhammer": "JH",
    "siren": "SI",
    "street_music": "SM"
}


def setup_style(cfg: dict) -> None:
    """Sets matplotlib rcParams for publication figures.

    Args:
        cfg: Parsed config with a `figures.font_size` entry.
    """
    fs = cfg["figures"]["font_size"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": fs,
        "axes.labelsize": fs,
        "xtick.labelsize": fs - 1,
        "ytick.labelsize": fs - 1,
        "legend.fontsize": fs - 1,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def class_colors(cfg: dict) -> list:
    """Returns one colour per class from the configured palette.

    Args:
        cfg: Parsed config with `figures.palette` and `classes` entries.

    Returns:
        List of RGBA tuples, one per class, in config order.
    """
    cmap = plt.get_cmap(cfg["figures"]["palette"])
    return [cmap(i) for i in range(len(cfg["classes"]))]


def save_fig(fig, stem: str | Path, dpi: int = 300) -> None:
    """Saves a figure as PNG and PDF, then closes it.

    Args:
        fig: Matplotlib figure to save.
        stem: Output path without file extension.
        dpi: Resolution of the PNG file.
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def _tsne_ax(ax, coords, labels, colors):
    """Draws a t-SNE scatter plot with one colour per class."""
    for c, col in enumerate(colors):
        m = labels == c
        ax.scatter(coords[m, 0],
                   coords[m, 1],
                   s=3,
                   color=col,
                   linewidths=0,
                   alpha=0.85,
                   rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")


def _cm_ax(ax, cm_counts, abbr, annotate=True):
    """Draws a row-normalized confusion matrix, optionally with percentages."""
    cm = cm_counts / cm_counts.sum(1, keepdims=True).clip(min=1)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    n = len(abbr)
    ax.set_xticks(range(n), abbr, rotation=90)
    ax.set_yticks(range(n), abbr)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if annotate:
        for i in range(n):
            for j in range(n):
                v = cm[i, j] * 100
                if v >= 0.5:
                    ax.text(j,
                            i,
                            f"{v:.0f}",
                            ha="center",
                            va="center",
                            fontsize=plt.rcParams["font.size"] - 3,
                            color="white" if cm[i, j] > 0.5 else "black")


def _legend(fig, cfg, colors, ncol, loc="lower center", y=-0.01):
    """Adds a figure-level legend mapping class abbreviations to names."""
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, markersize=4)
        for c in colors
    ]
    names = [f"{CLASS_ABBR[n]}: {n.replace('_', ' ')}" for n in cfg["classes"]]
    fig.legend(handles,
               names,
               loc=loc,
               ncol=ncol,
               frameon=False,
               bbox_to_anchor=(0.5, y),
               handletextpad=0.2,
               columnspacing=0.8)


def plot_tsne_cm(cfg: dict, coords: np.ndarray, labels: np.ndarray,
                 cm_counts: np.ndarray, stem) -> None:
    """Plots t-SNE above a row-normalized confusion matrix for one model.

    The figure uses the single-column width.

    Args:
        cfg: Parsed config with `figures`, `classes` entries.
        coords: t-SNE embedding of shape (N, 2).
        labels: Integer class index for each embedded sample, shape (N,).
        cm_counts: Confusion counts of shape (C, C), rows are true classes.
        stem: Output path without file extension.
    """
    colors, abbr = class_colors(cfg), [CLASS_ABBR[c] for c in cfg["classes"]]
    w = cfg["figures"]["width_single_mm"] * MM
    fig, (a1, a2) = plt.subplots(2,
                                 1,
                                 figsize=(w, w * 2.15),
                                 gridspec_kw={"height_ratios": [1, 1]})
    _tsne_ax(a1, coords, labels, colors)
    _cm_ax(a2, cm_counts, abbr)
    fig.subplots_adjust(bottom=0.17, hspace=0.3)
    _legend(fig, cfg, colors, ncol=2)
    save_fig(fig, stem, cfg["figures"]["dpi"])


def plot_tsne_cm_grid(cfg: dict, panels: list[dict], stem) -> None:
    """Plots t-SNE and confusion matrices for several models side by side.

    The layout follows Hou et al. (Fig. 3).

    Args:
        cfg: Parsed config with `figures`, `classes` entries.
        panels: One dict per model with keys 'label', 'coords', 'labels'
            and 'cm'.
        stem: Output path without file extension.
    """
    colors, abbr = class_colors(cfg), [CLASS_ABBR[c] for c in cfg["classes"]]
    n = len(panels)
    w = cfg["figures"]["width_double_mm"] * MM
    fig, axes = plt.subplots(2, n, figsize=(w, w / n * 2.2), squeeze=False)
    for j, p in enumerate(panels):
        _tsne_ax(axes[0, j], p["coords"], p["labels"], colors)
        _cm_ax(axes[1, j], p["cm"], abbr, annotate=n <= 3)
        axes[0, j].text(0.5,
                        1.03,
                        f"({chr(97 + j)}) {p['label']}",
                        transform=axes[0, j].transAxes,
                        ha="center",
                        va="bottom")
        if j:
            axes[0, j].set_ylabel("")
            axes[1, j].set_ylabel("")
    fig.subplots_adjust(bottom=0.2, wspace=0.25, hspace=0.3)
    # The legend sits below the x-axis labels of the bottom row.
    _legend(fig, cfg, colors, ncol=5, loc="upper center", y=0.06)
    save_fig(fig, stem, cfg["figures"]["dpi"])


def hz_to_mel(f):
    """Converts frequency in Hz to the HTK mel scale.

    Args:
        f: Frequency in Hz, scalar or array.

    Returns:
        Mel value with the same shape as `f`.
    """
    return 2595 * np.log10(1 + f / 700)


def mel_to_hz(m):
    """Converts mel values to frequency in Hz (inverse of `hz_to_mel`).

    Args:
        m: Mel value, scalar or array.

    Returns:
        Frequency in Hz with the same shape as `m`.
    """
    return 700 * (10**(m / 2595) - 1)


def plot_filterbank(cfg: dict,
                    kernels: np.ndarray,
                    stem,
                    n_fft: int = 1024) -> None:
    """Plots first-layer Conv1d kernels as frequency responses.

    Filters are sorted by peak frequency and compared with equally spaced
    Mel-scale centre frequencies.

    Args:
        cfg: Parsed config with `audio.sr` and `figures` entries.
        kernels: First-layer kernels of shape (C, 1, K).
        stem: Output path without file extension.
        n_fft: FFT size used to compute the frequency responses.
    """
    sr = cfg["audio"]["sr"]
    k = kernels.reshape(kernels.shape[0], -1)
    mag = np.abs(np.fft.rfft(k, n=n_fft, axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    peak = freqs[mag.argmax(1)]
    order = np.argsort(peak)
    db = 20 * np.log10(mag[order] / mag[order].max(1, keepdims=True) + 1e-6)
    n = len(order)
    mel_centers = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(sr / 2),
                                        n + 2))[1:-1]

    w = cfg["figures"]["width_double_mm"] * MM
    fig, (a1, a2) = plt.subplots(1,
                                 2,
                                 figsize=(w, w * 0.36),
                                 gridspec_kw={"width_ratios": [1.3, 1]})
    im = a1.imshow(db,
                   aspect="auto",
                   origin="lower",
                   cmap="magma",
                   vmin=-40,
                   vmax=0,
                   extent=[0, sr / 2 / 1000, 0.5, n + 0.5])
    a1.set_xlabel("Frequency (kHz)")
    a1.set_ylabel("Filter (sorted by peak)")
    cb = fig.colorbar(im, ax=a1, pad=0.02)
    cb.set_label("Magnitude (dB)")
    a1.text(-0.12, 1.02, "(a)", transform=a1.transAxes)
    a2.plot(np.arange(1, n + 1),
            peak[order] / 1000,
            "o-",
            ms=3,
            lw=1,
            label="Learned (peak)")
    a2.plot(np.arange(1, n + 1),
            mel_centers / 1000,
            "--",
            lw=1,
            color="gray",
            label=f"Mel scale ({n} bands)")
    a2.set_xlabel("Filter index (sorted)")
    a2.set_ylabel("Center frequency (kHz)")
    a2.legend(frameon=False)
    a2.text(-0.15, 1.02, "(b)", transform=a2.transAxes)
    fig.tight_layout()
    save_fig(fig, stem, cfg["figures"]["dpi"])


def plot_gradcam(cfg: dict, mels: np.ndarray, cams: np.ndarray,
                 class_ids: list[int], stem) -> None:
    """Plots Grad-CAM overlays on Log-Mel inputs, one panel per class.

    The grid has 2 rows and 5 columns.

    Args:
        cfg: Parsed config with `audio.duration_s`, `classes` and `figures`.
        mels: Log-Mel inputs of shape (n, n_mels, frames).
        cams: Grad-CAM maps of shape (n, n_mels, frames), values in [0, 1].
        class_ids: Class index for each panel, length n.
        stem: Output path without file extension.
    """
    w = cfg["figures"]["width_double_mm"] * MM
    fig, axes = plt.subplots(2, 5, figsize=(w, w * 0.5), squeeze=False)
    extent = [0, cfg["audio"]["duration_s"], 0, mels.shape[1]]
    for i, ax in enumerate(axes.flat):
        row, col = divmod(i, 5)
        ax.imshow(mels[i],
                  origin="lower",
                  aspect="auto",
                  cmap="gray_r",
                  extent=extent)
        im = ax.imshow(cams[i],
                       origin="lower",
                       aspect="auto",
                       cmap="jet",
                       alpha=0.45,
                       extent=extent,
                       vmin=0,
                       vmax=1)
        ax.text(0.5,
                1.03,
                f"({chr(97 + i)}) {CLASS_ABBR[cfg['classes'][class_ids[i]]]}",
                transform=ax.transAxes,
                ha="center",
                va="bottom")
        ax.set_xticks([0, 2, 4])
        ax.set_yticks([0, 32, 64])
        ax.tick_params(labelbottom=row == 1, labelleft=col == 0)
        if row == 1:
            ax.set_xlabel("Time (s)")
        if col == 0:
            ax.set_ylabel("Mel bin")
    fig.subplots_adjust(left=0.07,
                        right=0.9,
                        bottom=0.14,
                        top=0.9,
                        wspace=0.15,
                        hspace=0.45)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cb.set_label("Grad-CAM")
    save_fig(fig, stem, cfg["figures"]["dpi"])
