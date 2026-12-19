import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlp.api import create_app
from mlp.data import FEATURES, TARGET, stratified_split
from mlp.modeling import build_xgb
from mlp.registry import load_registered

VALID = {
    "age": 35, "income": 60000.0, "loan_amount": 15000.0, "loan_term_months": 36,
    "employment_years": 4.5, "prior_delinquencies": 1, "credit_utilization": 0.4,
    "home_ownership": "rent", "loan_purpose": "car",
}  # fmt: skip


@pytest.fixture
def client(trained):
    settings, _ = trained
    with TestClient(create_app(settings)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_contract(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"default_probability", "decision", "threshold", "model_version"}
    assert 0 <= body["default_probability"] <= 1
    assert body["decision"] == (
        "decline" if body["default_probability"] >= body["threshold"] else "approve"
    )


def test_missing_employment_years_is_allowed(client):
    assert client.post("/predict", json={**VALID, "employment_years": None}).status_code == 200
    without = {k: v for k, v in VALID.items() if k != "employment_years"}
    assert client.post("/predict", json=without).status_code == 200


@pytest.mark.parametrize(
    "patch",
    [
        {"age": 12}, {"income": -5}, {"loan_term_months": 37}, {"home_ownership": "castle"},
        {"credit_utilization": "high"}, {"unknown_field": 1},
    ],
)  # fmt: skip
def test_invalid_input_is_422(client, patch):
    assert client.post("/predict", json={**VALID, **patch}).status_code == 422


def test_required_field_missing_is_422(client):
    bad = {k: v for k, v in VALID.items() if k != "income"}
    assert client.post("/predict", json=bad).status_code == 422


def test_metrics_counters_increment(client):
    client.post("/predict", json=VALID)
    client.post("/predict", json={**VALID, "age": 1})
    text = client.get("/metrics").text
    counts = {
        ln.split()[0]: int(ln.split()[1]) for ln in text.splitlines() if not ln.startswith("#")
    }
    assert counts["predictions_total"] == 1
    assert counts["http_errors_total"] == 1
    assert counts["http_requests_total"] >= 2


def test_startup_fails_loudly_without_registered_model(tmp_path):
    from mlflow.exceptions import MlflowException

    from conftest import small_settings

    with pytest.raises(MlflowException), TestClient(create_app(small_settings(tmp_path))):
        pass  # pragma: no cover


def test_served_prediction_equals_offline_prediction(trained, df, client):
    """API output == registry model offline == an independent refit with the same params/seed."""
    settings, report = trained
    registered = load_registered(settings)
    s = stratified_split(df, settings.seed)  # df fixture differs from training data; any rows work
    rows = s.test.head(25)
    independent = build_xgb(settings.seed, report["best_params"])
    train = stratified_split(
        pd.read_csv(settings.data_path), settings.seed
    ).train  # the exact training frame used by run_training
    independent.fit(train[FEATURES], train[TARGET])

    offline_registry = registered.pipeline.predict_proba(rows[FEATURES])[:, 1]
    offline_refit = independent.predict_proba(rows[FEATURES])[:, 1]
    served = []
    for rec in rows[FEATURES].to_dict(orient="records"):
        rec = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
        served.append(client.post("/predict", json=rec).json()["default_probability"])
    np.testing.assert_allclose(served, offline_registry, atol=1e-9)
    np.testing.assert_allclose(served, offline_refit, atol=1e-6)
    assert client.post("/predict", json=VALID).json()["threshold"] == pytest.approx(
        report["threshold"]
    )


def test_internal_failure_is_500_without_leaking_details(trained, monkeypatch):
    import mlp.api as api

    settings, _ = trained

    def boom(*_a, **_k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(api, "predict_one", boom)
    with TestClient(create_app(settings)) as c:
        r = c.post("/predict", json=VALID)
    assert r.status_code == 500 and "secret" not in r.text


def test_serve_main_binds_loopback_by_default(monkeypatch):
    import mlp.serve as serve

    calls = {}
    monkeypatch.setattr(
        serve.uvicorn, "run", lambda app, host, port: calls.update(host=host, port=port)
    )
    monkeypatch.setattr(serve, "create_app", lambda *_a: object())
    serve.main()
    assert calls == {"host": "127.0.0.1", "port": 8000}


def _counts(client):
    text = client.get("/metrics").text
    return {ln.split()[0]: int(ln.split()[1]) for ln in text.splitlines() if not ln.startswith("#")}


def test_probes_are_not_counted_as_traffic(client):
    for _ in range(3):
        client.get("/health")
        client.get("/metrics")
    client.get("/no-such-route")
    assert _counts(client).get("http_requests_total", 0) == 0


def test_request_counted_even_when_app_raises():
    from fastapi import FastAPI

    from mlp.api import Counters, RequestCountMiddleware

    counters = Counters()
    app = FastAPI()

    @app.post("/predict")
    def boom():
        raise RuntimeError("unhandled")

    app.add_middleware(RequestCountMiddleware, counters=counters, routes=frozenset({"/predict"}))
    with TestClient(app, raise_server_exceptions=False) as c:
        assert c.post("/predict").status_code == 500
    text = counters.render()
    assert "http_requests_total 1" in text and "http_errors_total 1" in text
