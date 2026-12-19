import numpy as np
import pandas as pd
import pytest

from mlp.fairness import slice_metrics
from mlp.metrics import bootstrap_ci, expected_cost, point_metrics, recall_at_precision
from mlp.threshold import choose_threshold, policy_costs


def test_recall_at_precision_known_case():
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    assert recall_at_precision(y, p, 1.0) == pytest.approx(2 / 3)
    assert recall_at_precision(y, p, 0.75) == pytest.approx(1.0)
    assert recall_at_precision(np.array([0, 0, 1]), np.array([0.9, 0.8, 0.1]), 0.9) == 0.0


def test_expected_cost_counts_fn_and_fp():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.9, 0.1, 0.1])  # one TP, one FP, one FN, one TN
    assert expected_cost(y, p, 0.5, cost_fn=8, cost_fp=1) == pytest.approx((8 + 1) / 4)


def test_threshold_follows_cost_ratio():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.1).astype(int)
    p = np.clip(0.1 + 0.5 * y + rng.normal(0, 0.15, 5000), 0, 1)
    cheap_fn = choose_threshold(y, p, cost_fn=1, cost_fp=1)
    dear_fn = choose_threshold(y, p, cost_fn=20, cost_fp=1)
    assert dear_fn < cheap_fn  # costlier misses => decline more readily
    costs = policy_costs(y, p, dear_fn, 20, 1)
    assert costs["model"] < min(costs["approve_all"], costs["decline_all"])


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = (rng.random(800) < 0.15).astype(int)
    p = np.clip(0.15 + 0.3 * y + rng.normal(0, 0.2, 800), 0.001, 0.999)
    fn = lambda a, b: point_metrics(a, b, 0.3)["pr_auc"]  # noqa: E731
    r1, r2 = bootstrap_ci(y, p, fn, 200, 4), bootstrap_ci(y, p, fn, 200, 4)
    assert r1 == r2
    assert r1["ci_low"] <= r1["estimate"] <= r1["ci_high"]
    assert r1["ci_high"] - r1["ci_low"] > 0


def test_slice_metrics_detects_group_gap():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    p = np.array([0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    groups = pd.Series(["a"] * 4 + ["b"] * 4)
    out = slice_metrics(y, p, groups, 0.5)
    assert out["groups"]["a"]["tpr"] == 1.0
    assert out["groups"]["b"]["tpr"] == 0.0
    assert out["tpr_gap"] == 1.0
    assert out["selection_rate_ratio"] == 0.0
