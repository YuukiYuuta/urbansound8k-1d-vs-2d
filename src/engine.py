"""Shared inference helper.

The model runs in eval mode under torch.no_grad(). The previous training
mode is restored afterwards.
"""
from __future__ import annotations

import numpy as np
import torch

from .dataset import GPUData
from .transforms import InputBuilder


@torch.no_grad()
def run_inference(
        model: torch.nn.Module,
        builder: InputBuilder,
        data: GPUData,
        indices: np.ndarray,
        batch_size: int = 256,
        amp_dtype: torch.dtype = torch.bfloat16) -> dict[str, np.ndarray]:
    """Runs the model over a set of samples and collects its outputs.

    Args:
        model: Model whose forward_features method returns a dict of tensors.
        builder: Callable that builds model inputs from a batch of row indices.
        data: Dataset holding the samples and labels.
        indices: Row indices of the samples to run.
        batch_size: Number of samples per forward pass.
        amp_dtype: Autocast dtype for the forward pass.

    Returns:
        A dict of NumPy arrays. The model outputs among "logits", "emb",
        "emb_1d" and "emb_2d" are stacked along the sample axis. "labels"
        holds the true class labels and "indices" the row indices.
    """
    was_training = model.training
    model.eval()
    out: dict[str, list[torch.Tensor]] = {}
    for b in data.batches(indices, batch_size, shuffle=False):
        inputs = builder(b, train=False)
        with torch.autocast("cuda", dtype=amp_dtype):
            feats = model.forward_features(*inputs)
        for k in ("logits", "emb", "emb_1d", "emb_2d"):
            if k in feats:
                out.setdefault(k, []).append(feats[k].float().cpu())
    model.train(was_training)
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    res["labels"] = data.labels[torch.as_tensor(
        indices, device=data.device)].cpu().numpy()
    res["indices"] = np.asarray(indices)
    return res
