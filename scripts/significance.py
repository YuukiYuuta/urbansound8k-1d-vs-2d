"""Paired significance tests between models on per-fold metrics.

Runs Wilcoxon signed-rank and paired t-tests for each model pair, with
Holm-Bonferroni correction applied to the Wilcoxon p-values.

Usage:
    python scripts/significance.py

Reads results/tables/per_fold_metrics.csv and writes
results/tables/significance.csv. Pairs whose models are missing from the
input (for example 2D_Matrix before it is trained) are skipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config  # noqa: E402

PAIRS = [
    ("2D_Mel", "1D_CNN"),
    ("Fusion_1D2D", "2D_Mel"),
    ("LateFusion_1D_2D", "2D_Mel"),
    ("LateFusion_1D_2D", "Fusion_1D2D"),
    ("Fusion_1D2D", "1D_CNN"),
    ("2D_Mel", "2D_Matrix"),
]
METRICS = ["Accuracy", "Macro_F1"]
N_FOLDS = 10
ALPHA = 0.05


def holm_bonferroni(p_values: list[float]) -> np.ndarray:
    """Applies the Holm step-down adjustment to a list of p-values.

    The p-values are sorted in ascending order. The j-th smallest (0-based)
    is scaled by (m - j) and capped at 1. A running maximum keeps the
    adjusted values monotonic. The results are mapped back to input order.

    Example:
        p = [0.01, 0.04, 0.03] gives adjusted values [0.03, 0.06, 0.06].

    Args:
        p_values: Raw p-values.

    Returns:
        Adjusted p-values in the same order as the input.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.empty(m)
    running = 0.0
    for j, idx in enumerate(order):
        running = max(running, min(1.0, (m - j) * p[idx]))
        adj_sorted[j] = running
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj


def paired_pvalues(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Computes Wilcoxon and paired t-test p-values for two score vectors.

    Identical scores give p = 1.0 for both tests.

    Args:
        a: Scores of model A, one per fold.
        b: Scores of model B, one per fold.

    Returns:
        Tuple of (Wilcoxon p-value, paired t-test p-value).
    """
    d = a - b
    if np.allclose(d, 0):
        return 1.0, 1.0
    wilcoxon_p = float(stats.wilcoxon(d, alternative="two-sided").pvalue)
    ttest_p = float(stats.ttest_rel(a, b).pvalue)
    return wilcoxon_p, ttest_p


def main():
    """Runs the paired tests for each metric and writes the results table."""
    cfg = load_config()
    tables = Path(cfg["paths"]["tables_dir"])
    df = pd.read_csv(tables / "per_fold_metrics.csv")
    present = set(df["Model"].unique())
    print(f"Models present: {sorted(present)}")

    rows = []
    for metric in METRICS:
        block = []
        for a_name, b_name in PAIRS:
            if a_name not in present or b_name not in present:
                print(
                    f"Skipping {a_name} vs {b_name} ({metric}): model missing")
                continue
            a_s = df[df.Model == a_name].set_index("Fold")[metric].sort_index()
            b_s = df[df.Model == b_name].set_index("Fold")[metric].sort_index()
            assert len(a_s) == N_FOLDS and len(b_s) == N_FOLDS, (a_name, b_name,
                                                                 len(a_s),
                                                                 len(b_s))
            assert list(a_s.index) == list(
                b_s.index), f"Fold mismatch: {a_name} vs {b_name}"
            a, b = a_s.to_numpy(), b_s.to_numpy()
            d = a - b
            w_p, t_p = paired_pvalues(a, b)
            block.append({
                "Metric": metric,
                "Model_A": a_name,
                "Model_B": b_name,
                "N_Folds": len(a),
                "Mean_A": a.mean(),
                "Mean_B": b.mean(),
                "Mean_Diff": d.mean(),
                "Std_Diff": d.std(ddof=1),
                "Wins_A": int((d > 0).sum()),
                "Losses_A": int((d < 0).sum()),
                "Wilcoxon_p": w_p,
                "Ttest_p": t_p,
            })
        if block:
            adj = holm_bonferroni([r["Wilcoxon_p"] for r in block])
            for r, p_adj in zip(block, adj):
                r["Wilcoxon_p_Holm"] = p_adj
                r["Significant_0.05"] = bool(p_adj < ALPHA)
            rows.extend(block)

    out = pd.DataFrame(rows).round(4)
    tables.mkdir(parents=True, exist_ok=True)
    out.to_csv(tables / "significance.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nTables -> {tables / 'significance.csv'}")
    print(
        "Note: with n=10 folds the smallest possible two-sided Wilcoxon p is ~0.002."
    )


if __name__ == "__main__":
    main()
