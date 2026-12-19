"""Slice (group) metrics: is performance and the decision rate similar across groups?

These are descriptive diagnostics, not a fairness certification. On real
lending data, age is a legally protected attribute and this check would be a
starting point for review, not a pass/fail gate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def slice_metrics(
    y: np.ndarray[Any, Any], p: np.ndarray[Any, Any], groups: pd.Series, threshold: float
) -> dict[str, Any]:
    """Per-group base rate, PR-AUC, selection rate, TPR and FPR plus max gaps."""
    pred = p >= threshold
    per_group: dict[str, dict[str, float]] = {}
    for g in sorted(groups.unique()):
        m = (groups == g).to_numpy()
        yt, pr = y[m], pred[m]
        pos, neg = (yt == 1).sum(), (yt == 0).sum()
        per_group[str(g)] = {
            "n": float(m.sum()),
            "base_rate": float(yt.mean()),
            "pr_auc": float(average_precision_score(yt, p[m])) if pos else float("nan"),
            "selection_rate": float(pr.mean()),
            "tpr": float((pr & (yt == 1)).sum() / pos) if pos else float("nan"),
            "fpr": float((pr & (yt == 0)).sum() / neg) if neg else float("nan"),
        }
    tprs = [v["tpr"] for v in per_group.values()]
    sel = [v["selection_rate"] for v in per_group.values()]
    return {
        "groups": per_group,
        "tpr_gap": float(np.nanmax(tprs) - np.nanmin(tprs)),
        "selection_rate_ratio": float(min(sel) / max(sel)) if max(sel) > 0 else float("nan"),
    }
