"""Imbalance-aware metrics and bootstrap confidence intervals.

Accuracy and ROC-AUC look flattering on a ~12% positive class, so the headline
numbers are PR-AUC, recall at a fixed precision, Brier score and calibration.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

Arr = NDArray[np.float64]
IntArr = NDArray[np.int_]


def recall_at_precision(y: IntArr, p: Arr, min_precision: float) -> float:
    """Best recall achievable with precision >= ``min_precision`` (0.0 if unreachable)."""
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def expected_cost(y: IntArr, p: Arr, threshold: float, cost_fn: float, cost_fp: float) -> float:
    """Mean cost per decision at ``threshold`` under the explicit cost matrix."""
    pred = p >= threshold
    fn = np.sum((~pred) & (y == 1))
    fp = np.sum(pred & (y == 0))
    return float((cost_fn * fn + cost_fp * fp) / len(y))


def calibration_table(y: IntArr, p: Arr, bins: int = 10) -> dict[str, list[float]]:
    """Reliability-curve points (quantile bins) as plain lists, JSON-friendly."""
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return {"mean_predicted": mean_pred.tolist(), "fraction_positive": frac_pos.tolist()}


def point_metrics(y: IntArr, p: Arr, min_precision: float) -> dict[str, float]:
    """Threshold-free metrics used both for CV and the final report."""
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        f"recall_at_precision_{min_precision:.2f}": recall_at_precision(y, p, min_precision),
    }


def bootstrap_ci(
    y: IntArr,
    p: Arr,
    fn: Callable[[IntArr, Arr], float],
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Percentile bootstrap CI for ``fn(y, p)``; resamples keep at least one of each class."""
    if len(np.unique(y)) < 2:
        raise ValueError("bootstrap_ci needs both classes present in y")
    rng = np.random.default_rng(seed)
    n = len(y)
    stats: list[float] = []
    while len(stats) < n_boot:
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(fn(y[idx], p[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(fn(y, p)), "ci_low": float(lo), "ci_high": float(hi)}
