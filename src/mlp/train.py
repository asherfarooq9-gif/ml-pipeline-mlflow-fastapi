"""Training entry point: baseline -> Optuna-tuned XGBoost -> evaluation -> MLflow registry.

Data discipline (this is what the no-leakage test checks):
  * train: fit pipeline + Optuna CV
  * val:   choose decision threshold, permutation importance
  * test:  touched exactly once, for the final report
The registered model is fit on TRAIN ONLY so the validation-chosen threshold stays valid.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import numpy as np
import optuna
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from mlp.config import Settings
from mlp.constants import THRESHOLD_TAG
from mlp.data import (
    FEATURES,
    GROUP_COL,
    TARGET,
    Splits,
    generate,
    stratified_split,
    time_split,
    validate,
)
from mlp.explain import permutation_table
from mlp.fairness import slice_metrics
from mlp.metrics import (
    bootstrap_ci,
    calibration_table,
    expected_cost,
    point_metrics,
    recall_at_precision,
)
from mlp.modeling import SKOPS_TRUSTED_TYPES, build_baseline, build_xgb
from mlp.threshold import choose_threshold, policy_costs

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # no phone-home from training
log = logging.getLogger("mlp.train")
# Only these files are uploaded to the MLflow run. Never log the whole directory: it may hold
# stale files from other commands (late_batch.csv, drift_report.json).
ARTIFACT_FILES = (
    "report.json",
    "permutation_importance.csv",
    "reference_sample.csv",
    "calibration_curve.png",
)


def load_data(settings: Settings) -> pd.DataFrame:
    """Load the cached CSV (re-validated) or generate it deterministically.

    A sidecar records the (n_rows, seed) the cache was generated with; if the current
    settings differ, or the sidecar is missing or unreadable, the cache is regenerated.
    """
    path = settings.data_path
    meta = path.with_name(path.name + ".meta.json")
    want = {"n_rows": settings.n_rows, "seed": settings.seed}
    if path.exists():
        # A cache with no sidecar predates the sidecar: its (n_rows, seed) are unknown, so it is
        # stale by definition and gets regenerated. An unreadable sidecar is treated the same.
        try:
            have = json.loads(meta.read_text()) if meta.exists() else None
        except (OSError, ValueError):
            have = None
        if have == want:
            return validate(pd.read_csv(path))
    df = generate(settings.n_rows, settings.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    meta.write_text(json.dumps(want))
    return df


def proba(model: Pipeline, df: pd.DataFrame) -> np.ndarray[Any, Any]:
    """P(default) for the given rows."""
    return np.asarray(model.predict_proba(df[FEATURES])[:, 1], dtype=float)


def tune(train: pd.DataFrame, settings: Settings) -> tuple[dict[str, Any], float]:
    """Optuna TPE search with a FIXED trial budget, scored by CV PR-AUC on train only."""
    cv = StratifiedKFold(settings.cv_folds, shuffle=True, random_state=settings.seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
        scores = cross_val_score(
            build_xgb(settings.seed, params),
            train[FEATURES],
            train[TARGET],
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
        )
        return float(scores.mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings.seed)
    )
    study.optimize(objective, n_trials=settings.optuna_trials)
    return dict(study.best_params), float(study.best_value)


def evaluate(
    model: Pipeline, df: pd.DataFrame, threshold: float, settings: Settings
) -> dict[str, Any]:
    """Point metrics + bootstrap CIs + decision metrics for one model on one frame."""
    y, p = df[TARGET].to_numpy(), proba(model, df)
    prec = settings.target_precision
    n_boot, seed = settings.bootstrap_samples, settings.seed
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    return {
        "point": point_metrics(y, p, prec),
        "ci": {
            "pr_auc": bootstrap_ci(
                y, p, lambda a, b: point_metrics(a, b, prec)["pr_auc"], n_boot, seed
            ),
            "brier": bootstrap_ci(
                y, p, lambda a, b: point_metrics(a, b, prec)["brier"], n_boot, seed
            ),
            "recall_at_precision": bootstrap_ci(
                y, p, lambda a, b: recall_at_precision(a, b, prec), n_boot, seed
            ),
            "cost_per_decision": bootstrap_ci(
                y,
                p,
                lambda a, b: expected_cost(a, b, threshold, settings.cost_fn, settings.cost_fp),
                n_boot,
                seed,
            ),
        },
        "at_threshold": {
            "threshold": threshold,
            "precision": tp / max(int(pred.sum()), 1),
            "recall": tp / max(int(y.sum()), 1),
            "approval_rate": float(1 - pred.mean()),
        },
        "policy_cost": policy_costs(y, p, threshold, settings.cost_fn, settings.cost_fp),
    }


def _val_point(model: Pipeline, df: pd.DataFrame, settings: Settings) -> dict[str, float]:
    """Cheap validation metrics (no bootstrap: CIs are only reported for the test set)."""
    return point_metrics(df[TARGET].to_numpy(), proba(model, df), settings.target_precision)


def fit_and_threshold(
    build: Pipeline, splits: Splits, settings: Settings
) -> tuple[Pipeline, float]:
    """Fit on train, pick the cost-optimal threshold on val."""
    model = build.fit(splits.train[FEATURES], splits.train[TARGET])
    thr = choose_threshold(
        splits.val[TARGET].to_numpy(), proba(model, splits.val), settings.cost_fn, settings.cost_fp
    )
    return model, thr


def _plot_calibration(table: dict[str, list[float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.plot(table["mean_predicted"], table["fraction_positive"], "o-", label="xgboost (test)")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed default rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_training(settings: Settings) -> dict[str, Any]:
    """Run the whole pipeline, log to MLflow, register + alias the model, return the summary."""
    df = load_data(settings)
    splits = stratified_split(df, settings.seed)
    out = settings.artifacts_dir
    out.mkdir(parents=True, exist_ok=True)

    base_model, base_thr = fit_and_threshold(build_baseline(settings.seed), splits, settings)
    best_params, cv_pr_auc = tune(splits.train, settings)
    model, thr = fit_and_threshold(build_xgb(settings.seed, best_params), splits, settings)

    report: dict[str, Any] = {
        "dataset": "SYNTHETIC (generated locally, fixed seed) - not real-world evidence",
        "n_rows": len(df),
        "default_rate": float(df[TARGET].mean()),
        "split_sizes": {
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
        },
        "best_params": best_params,
        "cv_pr_auc_train": cv_pr_auc,
        "threshold": thr,
        "cost_matrix": {"fn": settings.cost_fn, "fp": settings.cost_fp},
        "baseline_val": _val_point(base_model, splits.val, settings),
        "xgb_val": _val_point(model, splits.val, settings),
        "baseline_test": evaluate(base_model, splits.test, base_thr, settings),
        "xgb_test": evaluate(model, splits.test, thr, settings),
    }
    y_test, p_test = splits.test[TARGET].to_numpy(), proba(model, splits.test)
    calib = calibration_table(y_test, p_test)
    report["calibration_test"] = calib
    report["fairness_test"] = slice_metrics(y_test, p_test, splits.test[GROUP_COL], thr)
    importance = permutation_table(model, splits.val, settings.seed)
    report["permutation_importance_val"] = importance.round(5).to_dict(orient="records")

    ts = time_split(df)
    # Leakage-free out-of-time protocol: hyperparameters are tuned on the EARLY months only
    # (ts.train), the threshold is chosen on the middle months, and the latest months are
    # touched once. Nothing about months >= 24 reaches tuning, fitting or the threshold.
    ts_params, ts_cv = tune(ts.train, settings)
    ts_model, ts_thr = fit_and_threshold(build_xgb(settings.seed, ts_params), ts, settings)
    report["time_split_test"] = evaluate(ts_model, ts.test, ts_thr, settings)
    report["time_split_best_params"] = ts_params
    report["time_split_cv_pr_auc_train"] = ts_cv
    # Previous, optimistic protocol kept for comparison only: it reuses the hyperparameters
    # tuned by CV on a random split whose folds included the test months.
    ts_old_model, ts_old_thr = fit_and_threshold(
        build_xgb(settings.seed, best_params), ts, settings
    )
    report["time_split_test_reused_params"] = evaluate(ts_old_model, ts.test, ts_old_thr, settings)
    report["time_split_sizes"] = {"train": len(ts.train), "val": len(ts.val), "test": len(ts.test)}

    (out / "report.json").write_text(json.dumps(report, indent=2))  # rewritten with the version
    importance.to_csv(out / "permutation_importance.csv", index=False)
    splits.train.sample(2000, random_state=settings.seed)[FEATURES].to_csv(
        out / "reference_sample.csv", index=False
    )
    _plot_calibration(calib, out / "calibration_curve.png")

    report["model_version"] = _log_to_mlflow(settings, report, model, splits, out)
    return report


def _log_to_mlflow(
    settings: Settings, report: dict[str, Any], model: Pipeline, splits: Splits, out: Path
) -> str:
    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_experiment(settings.experiment_name)
    sample = splits.train[FEATURES].head(5)
    with mlflow.start_run(run_name="xgb-tuned"):
        mlflow.log_params({f"xgb_{k}": v for k, v in report["best_params"].items()})
        mlflow.log_params(
            {
                "seed": settings.seed,
                "optuna_trials": settings.optuna_trials,
                "cost_fn": settings.cost_fn,
                "cost_fp": settings.cost_fp,
                "dataset": "synthetic",
            }
        )
        test = report["xgb_test"]
        mlflow.log_metrics({f"test_{k}": v for k, v in test["point"].items()})
        mlflow.log_metrics(
            {f"baseline_test_{k}": v for k, v in report["baseline_test"]["point"].items()}
        )
        mlflow.log_metrics(
            {
                "cv_pr_auc_train": report["cv_pr_auc_train"],
                "threshold": report["threshold"],
                "test_cost_per_decision": test["policy_cost"]["model"],
                "fairness_tpr_gap": report["fairness_test"]["tpr_gap"],
                "fairness_selection_rate_ratio": report["fairness_test"]["selection_rate_ratio"],
                "time_split_test_pr_auc": report["time_split_test"]["point"]["pr_auc"],
            }
        )
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(sample, model.predict_proba(sample)[:, 1]),
            input_example=sample,
            registered_model_name=settings.model_name,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        version = str(info.registered_model_version)
        # report.json must record the version, which only exists after log_model: write it
        # now, then upload exactly the allow-listed files into the same run.
        report["model_version"] = version
        (out / "report.json").write_text(json.dumps(report, indent=2))
        for name in ARTIFACT_FILES:
            mlflow.log_artifact(str(out / name))
    client = MlflowClient(settings.tracking_uri)
    client.set_registered_model_alias(settings.model_name, settings.model_alias, version)
    client.set_model_version_tag(
        settings.model_name, version, THRESHOLD_TAG, str(report["threshold"])
    )
    log.info("registered %s v%s (alias %s)", settings.model_name, version, settings.model_alias)
    return version


def main() -> None:
    """CLI: ``python -m mlp.train``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    rep = run_training(Settings())
    print(json.dumps({k: rep[k] for k in ("model_version", "threshold", "best_params")}, indent=2))
    print("xgb test:", json.dumps(rep["xgb_test"]["point"], indent=2))


if __name__ == "__main__":
    main()
