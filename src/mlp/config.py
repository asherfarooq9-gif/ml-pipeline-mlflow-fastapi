"""Runtime configuration (env vars / .env), validated by pydantic-settings.

Why one Settings object: train, serve and drift scripts must agree on the model
name, tracking URI and the business cost matrix, otherwise the threshold the
trainer picked would silently differ from what the API applies.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All tunables. Override with environment variables prefixed ``MLP_``."""

    model_config = SettingsConfigDict(env_prefix="MLP_", env_file=".env", extra="ignore")

    seed: int = 42
    n_rows: int = Field(20_000, ge=1_000)
    data_path: Path = Path("data/credit_synthetic.csv")
    artifacts_dir: Path = Path("artifacts")

    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "credit-risk-synthetic"
    model_name: str = "credit-risk-xgb"
    model_alias: str = "champion"

    optuna_trials: int = Field(15, ge=1)
    cv_folds: int = Field(3, ge=2)
    bootstrap_samples: int = Field(1000, ge=50)

    # Cost matrix (arbitrary currency units per decision). A missed default (FN)
    # loses principal; a wrongly declined good customer (FP) loses only margin.
    cost_fn: float = Field(8.0, gt=0)
    cost_fp: float = Field(1.0, gt=0)
    target_precision: float = Field(0.30, gt=0, lt=1)
