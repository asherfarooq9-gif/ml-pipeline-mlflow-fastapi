import json

import numpy as np
import pytest

from mlp.drift import drift_report, main, psi_categorical, psi_numeric


def test_no_drift_on_same_distribution(df):
    ref, cur = df.iloc[:2000], df.iloc[2000:]
    rep = drift_report(ref, cur)
    assert rep["flagged"] == []
    assert all(v["psi"] < 0.1 for v in rep["features"].values())


def test_shifted_feature_is_flagged_by_psi_and_ks(df):
    ref = df.iloc[:2000]
    cur = df.iloc[2000:].assign(credit_utilization=lambda d: d["credit_utilization"] + 0.4)
    rep = drift_report(ref, cur)
    assert "credit_utilization" in rep["flagged"]
    feat = rep["features"]["credit_utilization"]
    assert feat["status"] == "alert" and feat["ks_pvalue"] < 1e-6


def test_built_in_time_drift_is_detectable(df):
    early, late = df[df.application_month < 6], df[df.application_month >= 30]
    assert drift_report(early, late)["features"]["credit_utilization"]["psi"] > 0.1


def test_psi_basic_properties():
    a = np.random.default_rng(0).normal(size=3000)
    import pandas as pd

    s = pd.Series(a)
    assert psi_numeric(s, s) == pytest.approx(0.0, abs=1e-9)
    assert psi_numeric(s, s + 3) > 0.25
    assert psi_categorical(pd.Series(["a", "b"] * 50), pd.Series(["a", "b"] * 50)) == pytest.approx(
        0
    )
    assert psi_categorical(pd.Series(["a"] * 100), pd.Series(["b"] * 100)) > 0.25


def test_too_few_rows_rejected(df):
    with pytest.raises(ValueError, match="at least 30"):
        drift_report(df, df.head(5))


def test_cli_exit_codes_and_output(df, tmp_path):
    ref, same, shifted = tmp_path / "r.csv", tmp_path / "s.csv", tmp_path / "x.csv"
    df.iloc[:2000].to_csv(ref, index=False)
    df.iloc[2000:].to_csv(same, index=False)
    df.iloc[2000:].assign(income=lambda d: d.income * 3).to_csv(shifted, index=False)
    out = tmp_path / "rep.json"
    assert main(["--reference", str(ref), "--current", str(same)]) == 0
    assert main(["--reference", str(ref), "--current", str(shifted), "--out", str(out)]) == 1
    assert "income" in json.loads(out.read_text())["flagged"]
