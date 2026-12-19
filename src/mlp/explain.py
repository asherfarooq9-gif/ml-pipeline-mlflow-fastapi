"""Model explainability via permutation importance on raw input columns.

Chosen over SHAP because it works on the whole Pipeline (importance is per
original column, one-hot columns do not fragment it) and is model-agnostic.
Computed on the validation set, scored by PR-AUC.
"""

from __future__ import annotations

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from mlp.data import FEATURES, TARGET


def permutation_table(
    model: Pipeline, val: pd.DataFrame, seed: int, repeats: int = 5
) -> pd.DataFrame:
    """Mean/std drop in PR-AUC when each feature is shuffled, sorted descending."""
    res = permutation_importance(
        model,
        val[FEATURES],
        val[TARGET],
        scoring="average_precision",
        n_repeats=repeats,
        random_state=seed,
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": FEATURES,
                "importance_mean": res.importances_mean,
                "importance_std": res.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
