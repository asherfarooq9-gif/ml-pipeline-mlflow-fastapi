"""Runtime configuration (env vars / .env), validated by pydantic-settings.

Why one Settings object: train, serve and drift scripts must agree on the model
name, tracking URI and the business cost matrix, otherwise the threshold the
trainer picked would silently differ from what the API applies.
"""

from pathlib import Path

from pydantic import Field, SecretStr, field_validator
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

    # --- serving / hardening -------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    # When set, /predict and /metrics require the X-API-Key header and /docs is disabled.
    api_key: SecretStr | None = None
    # Explicit opt-out that lets the API bind a non-loopback host without a key.
    auth_disabled: bool = False
    max_body_bytes: int = Field(16_384, ge=256)
    rate_limit_per_minute: float = Field(600.0, gt=0)  # sustained, per client address
    rate_burst: int = Field(60, ge=1)

    @field_validator("api_key", mode="before")
    @classmethod
    def _normalise_key(cls, v: object) -> object:
        """Empty means unset; surrounding whitespace (e.g. a secret file's newline) is stripped."""
        if v is None:
            return None
        raw = v.get_secret_value() if isinstance(v, SecretStr) else str(v)
        if raw == "":
            return None
        if not raw.strip():
            raise ValueError("MLP_API_KEY is whitespace only; unset it or provide a real key")
        return raw.strip()

    @field_validator("api_key")
    @classmethod
    def _key_not_trivially_short(cls, v: SecretStr | None) -> SecretStr | None:
        if v is not None and len(v.get_secret_value()) < 16:
            raise ValueError("MLP_API_KEY must be at least 16 characters")
        return v
