import json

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
    with pytest.raises(Exception):  # noqa: B017, PT011
        load_data(settings.model_copy(update={"data_path": bad}))
