import os
from pathlib import Path

import pytest

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlp.config import Settings  # noqa: E402
from mlp.data import generate  # noqa: E402
from mlp.train import run_training  # noqa: E402


def small_settings(root: Path) -> Settings:
    """Fast settings isolated in a temp dir (own DB, own artifacts, own data cache)."""
    return Settings(
        n_rows=4_000,
        optuna_trials=2,
        cv_folds=2,
        bootstrap_samples=100,
        data_path=root / "data.csv",
        artifacts_dir=root / "artifacts",
        tracking_uri=f"sqlite:///{root / 'mlflow.db'}",
    )


@pytest.fixture(scope="session")
def df():
    return generate(4_000, seed=7)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """One real end-to-end training run shared by the API / registry / report tests."""
    settings = small_settings(tmp_path_factory.mktemp("run"))
    report = run_training(settings)
    return settings, report
