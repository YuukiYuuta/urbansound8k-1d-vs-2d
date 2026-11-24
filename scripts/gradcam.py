"""Grad-CAM for the 2D Log-Mel CNN on the interpretation fold.

For each class, the correctly classified test clip with the highest
true-class probability is selected. CAMs are taken from the final ReLU of
conv block 5 and overlaid on the normalized Log-Mel input.

Usage:
    python scripts/gradcam.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import visualize as V  # noqa: E402
from src.dataset import GPUData, fold_split, split_indices  # noqa: E402
from src.models import build_model  # noqa: E402
from src.transforms import InputBuilder  # noqa: E402
from src.utils import load_config  # noqa: E402

BATCH = 128


def grad_cam(model: nn.Module, x: torch.Tensor, target: torch.Tensor,
             layer: nn.Module) -> torch.Tensor:
    """Computes Grad-CAM maps for the logits of the target classes.

    Args:
        model: Network to explain.
        x: Input batch of shape (B, C, H, W).
        target: Class index for each sample, shape (B,).
        layer: Module whose output is used to build the CAM.

    Returns:
        Min-max normalized CAMs of shape (B, H, W), upsampled to the input
        size.
    """
    store = {}

    def fwd_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            logits = model(x)
            logits.gather(1, target[:, None]).sum().backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    act, grad = store["act"].detach(), store["grad"]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam,
                        size=x.shape[-2:],
                        mode="bilinear",
                        align_corners=False)[:, 0]
    cam_min = cam.amin(dim=(1, 2), keepdim=True)
    cam_max = cam.amax(dim=(1, 2), keepdim=True)
    return (cam - cam_min) / (cam_max - cam_min + 1e-8)


def main():
    """Runs Grad-CAM on the interpretation fold and writes the table and figure."""
    cfg = load_config()
    device = torch.device("cuda")
    fold = cfg["evaluation"]["interpret_fold"]
    seed = cfg["training"]["seed"]
    classes = cfg["classes"]
    tables, figs = Path(cfg["paths"]["tables_dir"]), Path(
        cfg["paths"]["figures_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    V.setup_style(cfg)

    data = GPUData(cfg["paths"]["cache_dir"],
                   device,
                   load_wave=True,
                   load_gafmtf=False)
    idx = split_indices(data.meta, fold_split(fold))["test"]
    labels = data.meta["classID"].to_numpy()[idx]

    ckpt = torch.load(Path(cfg["paths"]["checkpoints_dir"]) / "2d" /
                      f"fold{fold}_seed{seed}.pth",
                      map_location=device,
                      weights_only=False)
    model = build_model("2d", cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    builder = InputBuilder(cfg, data, "2d", None, seed, stats=ckpt["stats"])

    probs = []
    with torch.no_grad():
        for s in range(0, len(idx), BATCH):
            batch = torch.as_tensor(idx[s:s + BATCH],
                                    dtype=torch.long,
                                    device=device)
            probs.append(
                torch.softmax(model(builder(batch, train=False)[0]).float(),
                              1).cpu().numpy())
    probs = np.concatenate(probs)
    pred = probs.argmax(1)

    picks = []
    for c in range(len(classes)):
        cand = np.flatnonzero((pred == labels) & (labels == c))
        picks.append(int(cand[np.argmax(probs[cand, c])]))
    pick_idx = idx[picks]
    targets = torch.as_tensor(labels[picks], dtype=torch.long, device=device)

    x = builder(torch.as_tensor(pick_idx, dtype=torch.long, device=device),
                train=False)[0]
    cams = grad_cam(model, x, targets, model.backbone.last_block).cpu().numpy()
    mels = x[:, 0].cpu().numpy()

    rows = []
    for c, p in enumerate(picks):
        di = int(idx[p])
        rows.append({
            "Class": classes[c],
            "Dataset_Index": di,
            "File": data.meta["slice_file_name"].to_numpy()[di],
            "Probability": round(float(probs[p, c]), 4)
        })
    pd.DataFrame(rows).to_csv(tables / "gradcam_examples.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    V.plot_gradcam(cfg, mels, cams, list(range(len(classes))),
                   figs / "gradcam_2d_mel")
    print(
        f"\nTable -> {tables / 'gradcam_examples.csv'}\nFigure -> {figs / 'gradcam_2d_mel'}.png/.pdf"
    )


if __name__ == "__main__":
    main()
