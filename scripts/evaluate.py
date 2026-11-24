"""Runs the full evaluation and writes all tables and figures to results/.

Usage:
    python scripts/evaluate.py
        Evaluates every model that has checkpoints.
    python scripts/evaluate.py --models 1d 2d
        Evaluates a subset of models.
    python scripts/evaluate.py --recompute
        Ignores cached test-fold inference.

Inference runs under model.eval() and torch.no_grad() (src/engine.py). Outputs
are cached per fold as checkpoints/{model}/fold{k}_seed{s}_test.npz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import metrics as M  # noqa: E402
from src import visualize as V  # noqa: E402
from src.dataset import GPUData, fold_split, split_indices  # noqa: E402
from src.engine import run_inference  # noqa: E402
from src.models import INPUT_TYPE, MODEL_DISPLAY, build_model, dummy_inputs  # noqa: E402
from src.transforms import InputBuilder  # noqa: E402
from src.utils import load_config, seed_everything  # noqa: E402

TRAINED = ["1d", "2d", "fusion", "matrix"]


def complexity(name: str, cfg: dict) -> tuple[float, float]:
    """Counts trainable parameters and multiply-accumulate operations.

    Args:
        name: Model name, as accepted by build_model.
        cfg: Parsed configuration.

    Returns:
        Tuple (parameters in millions, MACs in billions).
    """
    from thop import profile
    model = build_model(name, cfg).eval()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    macs, _ = profile(model, inputs=dummy_inputs(name, cfg, 1), verbose=False)
    return params, macs / 1e9


def load_test_outputs(cfg, data_cache: dict, name: str, fold: int, seed: int,
                      recompute: bool) -> dict | None:
    """Loads cached test-fold outputs, or runs inference when no cache exists.

    Args:
        cfg: Parsed configuration.
        data_cache: Dict of zero-argument loaders for the "wave" and "matrix"
            datasets.
        name: Model name.
        fold: Test fold.
        seed: Random seed used in the checkpoint file names.
        recompute: If True, ignore any cached .npz file.

    Returns:
        Dict of test-fold outputs, or None if the checkpoint does not exist.
    """
    ckdir = Path(cfg["paths"]["checkpoints_dir"]) / name
    ckpt_path = ckdir / f"fold{fold}_seed{seed}.pth"
    npz = ckdir / f"fold{fold}_seed{seed}_test.npz"
    if not ckpt_path.exists():
        return None
    if npz.exists() and not recompute and npz.stat().st_mtime > ckpt_path.stat(
    ).st_mtime:
        return dict(np.load(npz))
    data = data_cache["matrix" if name == "matrix" else "wave"]()
    idx = split_indices(data.meta, fold_split(fold))
    ckpt = torch.load(ckpt_path, map_location=data.device, weights_only=False)
    model = build_model(name, cfg).to(data.device)
    model.load_state_dict(ckpt["model"])
    # Normalization statistics come from the checkpoint and were fitted on
    # the training folds of this fold only.
    builder = InputBuilder(cfg, data, name, None, seed, stats=ckpt["stats"])
    out = run_inference(model, builder, data, idx["test"],
                        cfg["training"]["eval_batch_size"])
    if name == "1d" and fold == cfg["evaluation"]["interpret_fold"]:
        out["first_conv"] = model.backbone.first_conv.weight.detach().float(
        ).cpu().numpy()
    np.savez(npz, **out)
    return out


def mean_std(df: pd.DataFrame, col: str) -> tuple[float, float]:
    """Returns the mean and the population standard deviation of a column.

    Args:
        df: Table containing the column.
        col: Column name.

    Returns:
        Tuple (mean, standard deviation with ddof=0).
    """
    return float(df[col].mean()), float(df[col].std(ddof=0))


def main():
    """Runs the evaluation from the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=TRAINED)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["training"]["seed"]
    seed_everything(seed)
    ev = cfg["evaluation"]
    tables, figs = Path(cfg["paths"]["tables_dir"]), Path(
        cfg["paths"]["figures_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    V.setup_style(cfg)
    classes = cfg["classes"]
    device = torch.device("cuda")

    _data = {}
    data_cache = {
        "wave":
            lambda: _data.setdefault(
                "wave", GPUData(cfg["paths"]["cache_dir"], device, True, False)
            ),
        "matrix":
            lambda: _data.setdefault(
                "matrix", GPUData(cfg["paths"]["cache_dir"], device, False, True
                                 )),
    }

    outs: dict[str, dict[int, dict]] = {}
    for name in args.models:
        for fold in cfg["training"]["folds"]:
            o = load_test_outputs(cfg, data_cache, name, fold, seed,
                                  args.recompute)
            if o is not None:
                outs.setdefault(name, {})[fold] = o
        if name in outs:
            print(f"{name}: {len(outs[name])} folds")
    if "1d" in outs and "2d" in outs:
        common = sorted(set(outs["1d"]) & set(outs["2d"]))
        outs["late"] = {}
        for f in common:
            a, b = outs["1d"][f], outs["2d"][f]
            assert (a["indices"] == b["indices"]).all()
            outs["late"][f] = {
                "logits":
                    np.log(0.5 * softmax(a["logits"], 1) +
                           0.5 * softmax(b["logits"], 1)),
                "labels":
                    a["labels"],
                "indices":
                    a["indices"]
            }
    if not outs:
        sys.exit(
            "No checkpoints found. Train first: python scripts/train.py --model 1d --folds 1-10"
        )

    rows, per_class, cms = [], {}, {}
    for name, folds in outs.items():
        pcf = []
        cms[name] = np.zeros((10, 10), dtype=np.int64)
        for f, o in sorted(folds.items()):
            pred = o["logits"].argmax(1)
            cm_ = M.classification_metrics(o["labels"], pred)
            r = {
                "Model": MODEL_DISPLAY[name],
                "Fold": f,
                "Accuracy": cm_["accuracy"],
                "Macro_F1": cm_["macro_f1"]
            }
            if "emb" in o:
                r.update({
                    k.capitalize(): v for k, v in M.cluster_metrics(
                        o["emb"], o["labels"], ev["knn_k"]).items()
                })
            rows.append(r)
            pcf.append(cm_["per_class_f1"])
            cms[name] += cm_["confusion"]
        per_class[MODEL_DISPLAY[name]] = np.mean(pcf, 0)
    per_fold = pd.DataFrame(rows)
    per_fold.round(4).to_csv(tables / "per_fold_metrics.csv", index=False)
    pd.DataFrame(per_class, index=classes).rename_axis("Class").round(4).to_csv(
        tables / "per_class_f1.csv")
    for name, cm in cms.items():
        d = MODEL_DISPLAY[name]
        pd.DataFrame(cm, index=classes,
                     columns=classes).to_csv(tables / f"confusion_{d}_raw.csv")
        pd.DataFrame(cm / cm.sum(1, keepdims=True),
                     index=classes,
                     columns=classes).round(4).to_csv(tables /
                                                      f"confusion_{d}_norm.csv")

    tsne_fold, tsne_res, panels = ev["tsne"]["fold"], {}, []
    for name in [n for n in TRAINED if n in outs]:
        o = outs[name].get(tsne_fold)
        if o is None:
            continue
        coords = TSNE(n_components=2,
                      perplexity=ev["tsne"]["perplexity"],
                      random_state=ev["tsne"]["random_state"],
                      init=ev["tsne"]["init"]).fit_transform(normalize(
                          o["emb"]))
        tsne_res[name] = M.cluster_metrics(coords,
                                           o["labels"],
                                           ev["knn_k"],
                                           metric="euclidean")
        V.plot_tsne_cm(cfg, coords, o["labels"], cms[name],
                       figs / f"tsne_cm_{MODEL_DISPLAY[name]}")
        panels.append({
            "label": MODEL_DISPLAY[name].replace("_", " "),
            "coords": coords,
            "labels": o["labels"],
            "cm": cms[name]
        })
    if panels:
        V.plot_tsne_cm_grid(cfg, panels, figs / "tsne_cm_all")

    summary = []
    for name in [n for n in TRAINED + ["late"] if n in outs]:
        d = MODEL_DISPLAY[name]
        pf = per_fold[per_fold.Model == d]
        if name == "late":
            p1, m1 = complexity("1d", cfg)
            p2, m2 = complexity("2d", cfg)
            params, macs = p1 + p2, m1 + m2
        else:
            params, macs = complexity(name, cfg)
        r = {
            "Model": d,
            "Input_Type": INPUT_TYPE[name],
            "N_Folds": len(pf),
            "Params_M": params,
            "MACs_G": macs
        }
        r["Accuracy_Mean"], r["Accuracy_Std"] = mean_std(pf, "Accuracy")
        r["Macro_F1_Mean"], r["Macro_F1_Std"] = mean_std(pf, "Macro_F1")
        if "Silhouette" in pf and pf["Silhouette"].notna().any():
            r["Silhouette_Mean"], r["Silhouette_Std"] = mean_std(
                pf, "Silhouette")
            r["Laplacian_Mean"], r["Laplacian_Std"] = mean_std(pf, "Laplacian")
        if name in tsne_res:
            r["Silhouette_tSNE"], r["Laplacian_tSNE"] = tsne_res[name][
                "silhouette"], tsne_res[name]["laplacian"]
        summary.append(r)
    pd.DataFrame(summary).round(4).to_csv(tables / "summary_metrics.csv",
                                          index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))

    pairs = []
    if "1d" in outs and "2d" in outs:
        pairs.append(("A: 1D_CNN vs 2D_Mel (separate models)",
                      [(outs["1d"][f]["emb"], outs["2d"][f]["emb"])
                       for f in sorted(set(outs["1d"]) & set(outs["2d"]))]))
    if "fusion" in outs:
        pairs.append(("B: Fusion E_1D vs E_2D (branches)",
                      [(o["emb_1d"], o["emb_2d"])
                       for _, o in sorted(outs["fusion"].items())]))
    red = []
    for label, embs in pairs:
        cka = [M.linear_cka(a, b) for a, b in embs]
        pcc = [M.mean_abs_cross_pcc(a, b) for a, b in embs]
        mi = [
            M.mean_pca_mi(a, b, ev["mi_pca_components"], ev["mi_n_neighbors"],
                          seed) for a, b in embs
        ]
        red.append({
            "Pair": label,
            "N_Folds": len(embs),
            "CKA_Mean": np.mean(cka),
            "CKA_Std": np.std(cka),
            "PCC_Abs_Mean": np.mean(pcc),
            "PCC_Abs_Std": np.std(pcc),
            "MI_Mean": np.mean(mi),
            "MI_Std": np.std(mi)
        })
    if red:
        pd.DataFrame(red).round(4).to_csv(tables /
                                          "representation_redundancy.csv",
                                          index=False)
        print(pd.DataFrame(red).round(4).to_string(index=False))
    if "late" in outs:
        ov = pd.DataFrame([
            M.error_overlap(outs["1d"][f]["labels"],
                            outs["1d"][f]["logits"].argmax(1),
                            outs["2d"][f]["logits"].argmax(1))
            for f in outs["late"]
        ])
        pd.DataFrame({
            "Mean": ov.mean(),
            "Std": ov.std(ddof=0)
        }).T.round(4).to_csv(tables / "error_overlap.csv")
        print(ov.mean().round(4).to_string())

    o = outs.get("1d", {}).get(ev["interpret_fold"])
    if o is not None and "first_conv" in o:
        V.plot_filterbank(cfg, o["first_conv"], figs / "filterbank_1d")

    print(f"\nTables -> {tables}\nFigures -> {figs}")


if __name__ == "__main__":
    main()
