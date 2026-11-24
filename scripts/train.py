"""Trains one model with 10-fold cross-validation.

Usage:
    python scripts/train.py --model 1d --folds 1-10
    python scripts/train.py --model 2d --folds 10 --max-epochs 2
        Smoke test with two epochs on fold 10.

Outputs per fold in checkpoints/{model}/:
    fold{k}_seed{s}.pth          selected checkpoint and normalization stats
    fold{k}_seed{s}_log.csv      per-epoch training log
    fold{k}_seed{s}_result.json  test-fold accuracy and Macro-F1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import GPUData, fold_split, split_indices  # noqa: E402
from src.engine import run_inference  # noqa: E402
from src.models import build_model  # noqa: E402
from src.transforms import InputBuilder  # noqa: E402
from src.utils import load_config, parse_folds, seed_everything  # noqa: E402


def scores(res: dict) -> dict:
    """Computes loss, accuracy and macro-F1 from inference outputs.

    Args:
        res: Dict with "logits" of shape (N, C) and "labels" of shape (N,).

    Returns:
        Dict with the keys "loss", "acc" and "f1".
    """
    pred = res["logits"].argmax(1)
    loss = F.cross_entropy(torch.from_numpy(res["logits"]),
                           torch.from_numpy(res["labels"])).item()
    return {
        "loss": loss,
        "acc": accuracy_score(res["labels"], pred),
        "f1": f1_score(res["labels"], pred, average="macro")
    }


def lr_lambda(warmup_steps: int, total_steps: int):
    """Returns a learning rate multiplier with linear warmup and cosine decay.

    Args:
        warmup_steps: Number of linear warmup steps.
        total_steps: Total number of training steps.

    Returns:
        Function that maps a step index to a learning rate multiplier.
    """

    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


def train_fold(cfg: dict, data: GPUData, model_name: str, fold: int, seed: int,
               out_dir: Path) -> dict:
    """Trains on the training folds, then tests the selected checkpoint.

    Args:
        cfg: Parsed configuration.
        data: Dataset with the waveforms and/or GAF/MTF images on the device.
        model_name: One of "1d", "2d", "fusion" or "matrix".
        fold: Test fold, from 1 to 10.
        seed: Random seed.
        out_dir: Directory for the checkpoint, log and result files.

    Returns:
        Dict with the test metrics and training statistics of the fold.
    """
    t = cfg["training"]
    amp = getattr(torch, t["amp_dtype"])
    seed_everything(seed, t["cudnn_benchmark"])
    split = fold_split(fold)
    idx = split_indices(data.meta, split)
    builder = InputBuilder(cfg, data, model_name, idx["train"], seed)
    model = build_model(model_name, cfg).to(data.device)

    opt = torch.optim.AdamW(model.parameters(),
                            lr=t["lr"],
                            weight_decay=t["weight_decay"])
    steps_per_epoch = len(idx["train"]) // t["batch_size"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda(t["warmup_epochs"] * steps_per_epoch,
                  t["max_epochs"] * steps_per_epoch))
    gen = torch.Generator().manual_seed(seed)
    aux_w = cfg["model"]["fusion_aux_weight"]

    tag = f"fold{fold}_seed{seed}"
    ckpt_path = out_dir / f"{tag}.pth"
    log, best_f1, best_epoch, best_val_epoch, bad = [], -1.0, 0, 0, 0
    patience = t.get("early_stopping_patience")
    selection = t.get("checkpoint", "best_val")
    assert selection in ("best_val", "last")
    print(
        f"\n=== {model_name} | test fold {fold} | val fold {split.val_fold} | train folds {split.train_folds} | "
        f"n_train={len(idx['train'])} n_val={len(idx['val'])} n_test={len(idx['test'])}"
    )
    t0 = time.time()
    for epoch in range(1, t["max_epochs"] + 1):
        model.train()
        te = time.time()
        tot, n = 0.0, 0
        for b in data.batches(idx["train"],
                              t["batch_size"],
                              shuffle=True,
                              generator=gen,
                              drop_last=True):
            inputs = builder(b, train=True)
            y = data.labels[b]
            with torch.autocast("cuda", dtype=amp):
                out = model.forward_features(*inputs)
                loss = F.cross_entropy(out["logits"].float(), y)
                if model_name == "fusion":
                    loss = loss + aux_w * (
                        F.cross_entropy(out["aux_1d"].float(), y) +
                        F.cross_entropy(out["aux_2d"].float(), y))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
            n += len(b)
        val = scores(
            run_inference(model, builder, data, idx["val"],
                          t["eval_batch_size"], amp))
        row = {
            "epoch": epoch,
            "train_loss": tot / n,
            "val_loss": val["loss"],
            "val_acc": val["acc"],
            "val_f1": val["f1"],
            "lr": opt.param_groups[0]["lr"],
            "sec": time.time() - te
        }
        log.append(row)
        improved = val["f1"] > best_f1
        if improved:
            best_f1, best_val_epoch, bad = val["f1"], epoch, 0
        else:
            bad += 1
        last = epoch == t["max_epochs"] or (patience is not None and
                                            bad >= patience)
        if (selection == "best_val" and improved) or (selection == "last" and
                                                      last):
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "stats": {
                        k: v.cpu() for k, v in builder.stats.items()
                    },
                    "model_name": model_name,
                    "fold": fold,
                    "seed": seed,
                    "epoch": epoch,
                    "val": val,
                    "split": split.__dict__,
                    "selection": selection
                }, ckpt_path)
        print(
            f"ep {epoch:3d} | loss {row['train_loss']:.4f} | val loss {val['loss']:.4f} acc {val['acc']:.4f} "
            f"f1 {val['f1']:.4f}{' *' if improved else ''} | {row['sec']:.1f}s",
            flush=True)
        pd.DataFrame(log).to_csv(out_dir / f"{tag}_log.csv", index=False)
        if patience is not None and bad >= patience:
            print(
                f"early stopping at epoch {epoch} (best val {best_val_epoch})")
            break

    ckpt = torch.load(ckpt_path, map_location=data.device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test = scores(
        run_inference(model, builder, data, idx["test"], t["eval_batch_size"],
                      amp))
    result = {
        "model": model_name,
        "fold": fold,
        "seed": seed,
        "best_epoch": best_epoch,
        "selection": selection,
        "val_f1_selected": ckpt["val"]["f1"],
        "best_val_f1": best_f1,
        "best_val_epoch": best_val_epoch,
        "test_acc": test["acc"],
        "test_f1": test["f1"],
        "test_loss": test["loss"],
        "epochs_run": len(log),
        "train_minutes": (time.time() - t0) / 60
    }
    (out_dir / f"{tag}_result.json").write_text(json.dumps(result, indent=2))
    print(
        f"TEST fold {fold}: acc {test['acc']:.4f} | macro-F1 {test['f1']:.4f} | best epoch {best_epoch} | "
        f"{result['train_minutes']:.1f} min")
    return result


def main():
    """Runs training from the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",
                    required=True,
                    choices=["1d", "2d", "fusion", "matrix"])
    ap.add_argument("--folds", default="1-10")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-epochs",
                    type=int,
                    default=None,
                    help="override (smoke tests only)")
    ap.add_argument("--out",
                    default=None,
                    help="override checkpoint dir (smoke tests only)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_epochs:
        cfg["training"]["max_epochs"] = args.max_epochs
    seed = args.seed if args.seed is not None else cfg["training"]["seed"]
    out_dir = Path(args.out) if args.out else Path(
        cfg["paths"]["checkpoints_dir"]) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    data = GPUData(cfg["paths"]["cache_dir"],
                   device,
                   load_wave=args.model != "matrix",
                   load_gafmtf=args.model == "matrix")
    results = [
        train_fold(cfg, data, args.model, f, seed, out_dir)
        for f in parse_folds(args.folds)
    ]

    df = pd.DataFrame(results)
    print("\n" +
          df[["fold", "best_epoch", "test_acc", "test_f1", "train_minutes"
             ]].to_string(index=False))
    print(
        f"MEAN acc {df.test_acc.mean():.4f} +/- {df.test_acc.std(ddof=0):.4f} | "
        f"macro-F1 {df.test_f1.mean():.4f} +/- {df.test_f1.std(ddof=0):.4f}")
    df.to_csv(out_dir / f"summary_seed{seed}.csv", index=False)


if __name__ == "__main__":
    main()
