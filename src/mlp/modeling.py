"""Pipeline construction: preprocessing + estimator in ONE sklearn Pipeline.

Why a single Pipeline: imputer/scaler/encoder statistics are learned inside
``fit`` on the training fold only (no leakage under cross-validation), and the
exact same object is what gets logged to MLflow and served, so there is no
train/serve skew in preprocessing.
"""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from mlp.data import CATEGORICAL, NUMERIC

# MLflow serialises sklearn models with skops (no arbitrary pickle execution) and
# refuses types it does not know. These are the only extra types our pipeline needs;
# listing them explicitly is the audit trail for "what can the loader instantiate".
SKOPS_TRUSTED_TYPES = ["numpy.dtype", "xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]


def build_preprocessor() -> ColumnTransformer:
    """Median-impute + scale numerics; one-hot categoricals (unknowns ignored at serve time)."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def build_baseline(seed: int) -> Pipeline:
    """Logistic regression baseline: the bar the boosted model has to beat."""
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )


def build_xgb(seed: int, params: dict[str, Any] | None = None) -> Pipeline:
    """Gradient-boosted trees. ``n_jobs=1`` + fixed seed keeps training deterministic."""
    base: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 3,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": seed,
    }
    base.update(params or {})
    return Pipeline([("prep", build_preprocessor()), ("clf", XGBClassifier(**base))])
