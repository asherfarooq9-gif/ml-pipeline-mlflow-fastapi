"""Load the registered model + its decision threshold from the local MLflow registry."""

from __future__ import annotations

import os
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from mlp.config import Settings
from mlp.constants import THRESHOLD_TAG

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")


@dataclass(frozen=True)
class LoadedModel:
    """A fitted pipeline plus the metadata the API needs to apply it correctly."""

    pipeline: Pipeline
    threshold: float
    version: str


def load_registered(settings: Settings) -> LoadedModel:
    """Resolve ``models:/<name>@<alias>``; fail loudly if missing or untagged.

    The threshold lives on the model VERSION (a tag), so promoting a new version
    can never pair a model with a stale threshold.
    """
    mlflow.set_tracking_uri(settings.tracking_uri)
    client = MlflowClient(settings.tracking_uri)
    mv = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    raw = (mv.tags or {}).get(THRESHOLD_TAG)
    if raw is None:
        raise RuntimeError(f"model version {mv.version} has no '{THRESHOLD_TAG}' tag")
    # Trusted skops types were recorded in the model at log time (see train.py).
    # Load by the VERSION resolved above, not the alias, so a concurrent alias move cannot
    # pair this version's threshold with a different version's pipeline.
    pipeline = mlflow.sklearn.load_model(f"models:/{settings.model_name}/{mv.version}")
    return LoadedModel(pipeline=pipeline, threshold=float(raw), version=str(mv.version))
