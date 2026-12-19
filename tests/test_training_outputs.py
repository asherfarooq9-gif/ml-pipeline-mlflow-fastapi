import json
from pathlib import Path

import pytest

from mlp.registry import load_registered


def test_report_and_artifacts_written(trained):
    settings, report = trained
    out = settings.artifacts_dir
    for name in (
        "report.json",
        "calibration_curve.png",
        "permutation_importance.csv",
        "reference_sample.csv",
    ):
        assert (out / name).exists()
    assert json.loads((out / "report.json").read_text())["threshold"] == report["threshold"]
    assert "SYNTHETIC" in report["dataset"]


def test_report_has_cis_fairness_and_cost_policies(trained):
    _, report = trained
    ci = report["xgb_test"]["ci"]["pr_auc"]
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    assert set(report["fairness_test"]["groups"]) == {"<30", "30-49", "50+"}
    assert set(report["xgb_test"]["policy_cost"]) == {"model", "approve_all", "decline_all"}
    assert report["time_split_test"]["point"]["pr_auc"] > 0
    assert report["permutation_importance_val"][0]["importance_mean"] > 0


def test_model_registered_with_alias_and_threshold(trained):
    settings, report = trained
    loaded = load_registered(settings)
    assert loaded.version == report["model_version"]
    assert loaded.threshold == pytest.approx(report["threshold"])


def test_load_data_validates_cached_file(trained):
    from mlp.train import load_data

    settings, _ = trained
    assert len(load_data(settings)) == settings.n_rows
    bad = settings.data_path.parent / "bad.csv"
    bad.write_text(settings.data_path.read_text().replace(",rent,", ",castle,", 1))
    meta = settings.data_path.with_name(settings.data_path.name + ".meta.json")
    bad.with_name("bad.csv.meta.json").write_text(meta.read_text())  # valid sidecar: cache hit
    with pytest.raises(Exception):  # noqa: B017, PT011
        load_data(settings.model_copy(update={"data_path": bad}))


def test_report_json_on_disk_records_model_version(trained):
    settings, report = trained
    on_disk = json.loads((settings.artifacts_dir / "report.json").read_text())
    assert on_disk["model_version"] == report["model_version"]


def test_mlflow_run_logs_only_allow_listed_artifacts(tmp_path):
    from mlflow import MlflowClient

    from conftest import small_settings
    from mlp.train import ARTIFACT_FILES, run_training

    settings = small_settings(tmp_path)
    out = settings.artifacts_dir
    out.mkdir()
    (out / "late_batch.csv").write_text("stale\n")  # leftovers from `make drift`
    (out / "drift_report.json").write_text("{}")
    report = run_training(settings)
    client = MlflowClient(settings.tracking_uri)
    mv = client.get_model_version(settings.model_name, report["model_version"])
    logged = {a.path for a in client.list_artifacts(mv.run_id) if not a.is_dir}
    assert logged == set(ARTIFACT_FILES)
    # the run's copy of report.json knows its own model version too
    local = client.download_artifacts(mv.run_id, "report.json", str(tmp_path / "dl"))
    assert json.loads(Path(local).read_text())["model_version"] == report["model_version"]


def test_out_of_time_tuning_sees_only_early_months(tmp_path, monkeypatch):
    import mlp.train as train
    from conftest import small_settings
    from mlp.data import TIME_COL

    seen = []
    real_tune = train.tune

    def spy(frame, settings):
        seen.append(int(frame[TIME_COL].max()))
        return real_tune(frame, settings)

    monkeypatch.setattr(train, "tune", spy)
    report = train.run_training(small_settings(tmp_path))
    assert len(seen) == 2  # random-split tuning + out-of-time tuning
    assert seen[0] > 29  # the random-split tuner legitimately sees every month
    assert seen[1] <= 23  # the out-of-time tuner sees only the training months
    assert {"time_split_best_params", "time_split_test_reused_params"} <= set(report)
    assert report["time_split_test"]["point"]["pr_auc"] > 0


def test_report_json_survives_mlflow_failure(tmp_path, monkeypatch):
    import mlp.train as train
    from conftest import small_settings

    def boom(*_a, **_k):
        raise RuntimeError("registry down")

    monkeypatch.setattr(train, "_log_to_mlflow", boom)
    settings = small_settings(tmp_path)
    with pytest.raises(RuntimeError):
        train.run_training(settings)
    assert json.loads((settings.artifacts_dir / "report.json").read_text())["threshold"] > 0
