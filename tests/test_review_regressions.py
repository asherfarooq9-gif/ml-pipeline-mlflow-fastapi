"""Regression tests for issues found in the staff review."""

import json
import multiprocessing as mp

import numpy as np
import pandas as pd
import pytest

from mlp.config import Settings
from mlp.data import generate
from mlp.drift import psi_numeric
from mlp.metrics import bootstrap_ci
from mlp.train import load_data


def _bootstrap_single_class(q):
    try:
        bootstrap_ci(np.zeros(50, dtype=int), np.linspace(0, 1, 50), lambda a, b: 0.0, 10, 0)
        q.put("returned")
    except ValueError:
        q.put("ValueError")


def test_bootstrap_ci_single_class_raises_instead_of_hanging():
    q: mp.Queue = mp.Queue()
    proc = mp.Process(target=_bootstrap_single_class, args=(q,))
    proc.start()
    proc.join(10)
    hung = proc.is_alive()
    if hung:
        proc.kill()
    assert not hung, "bootstrap_ci looped forever on a single-class sample"
    assert q.get(timeout=2) == "ValueError"


def test_psi_numeric_constant_reference_does_not_crash():
    ref = pd.Series([0.0] * 200)
    assert psi_numeric(ref, ref) == pytest.approx(0.0, abs=1e-9)
    assert psi_numeric(ref, pd.Series([3.0] * 200)) >= 0.0


def test_load_data_regenerates_when_cached_settings_differ(tmp_path):
    base = Settings(n_rows=1_000, seed=1, data_path=tmp_path / "d.csv")
    first = load_data(base)
    assert len(load_data(base)) == 1_000  # same settings -> cache hit
    other = Settings(n_rows=1_000, seed=2, data_path=tmp_path / "d.csv")
    second = load_data(other)
    assert not first["income"].equals(second["income"])
    bigger = Settings(n_rows=2_000, seed=2, data_path=tmp_path / "d.csv")
    assert len(load_data(bigger)) == 2_000


def test_load_registered_loads_the_version_it_read_the_threshold_from(trained, monkeypatch):
    """The alias must be resolved once; the model is loaded by explicit version."""
    import mlflow.sklearn

    from mlp import registry

    settings, _ = trained
    seen: list[str] = []
    real = mlflow.sklearn.load_model
    monkeypatch.setattr(
        registry.mlflow.sklearn, "load_model", lambda uri, *a, **k: (seen.append(uri), real(uri))[1]
    )
    loaded = registry.load_registered(settings)
    assert seen == [f"models:/{settings.model_name}/{loaded.version}"]


def test_ci_workflow_declares_least_privilege_permissions():
    from pathlib import Path

    text = (Path(__file__).parents[1] / ".github/workflows/ci.yml").read_text()
    assert "permissions:" in text and "contents: read" in text


def test_cache_without_sidecar_is_treated_as_stale(tmp_path):
    cfg = Settings(n_rows=1_000, seed=1, data_path=tmp_path / "d.csv")
    stale = generate(1_500, seed=99)  # an older cache with unknown provenance
    stale.to_csv(cfg.data_path, index=False)
    df = load_data(cfg)
    assert len(df) == 1_000  # regenerated, not the 1500 stale rows
    assert cfg.data_path.with_name("d.csv.meta.json").exists()
    assert len(pd.read_csv(cfg.data_path)) == 1_000


def test_corrupt_sidecar_is_treated_as_stale(tmp_path):
    cfg = Settings(n_rows=1_000, seed=1, data_path=tmp_path / "d.csv")
    load_data(cfg)
    cfg.data_path.with_name("d.csv.meta.json").write_text("{not json")
    assert len(load_data(cfg)) == 1_000
    assert json.loads(cfg.data_path.with_name("d.csv.meta.json").read_text())["seed"] == 1
