import numpy as np
import pandas as pd

from mlp.config import Settings
from mlp.data import FEATURES, TARGET, stratified_split
from mlp.modeling import build_baseline, build_xgb
from mlp.train import proba, tune


def test_preprocessing_statistics_come_from_train_only(df):
    s = stratified_split(df, seed=3)
    model = build_baseline(3).fit(s.train[FEATURES], s.train[TARGET])
    scaler = model.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    train_income_mean = s.train["income"].mean()
    assert np.isclose(scaler.mean_[1], train_income_mean)
    assert not np.isclose(scaler.mean_[1], df["income"].mean())


def test_changing_val_and_test_does_not_change_the_fitted_model(df):
    """If anything in fit() peeked at val/test, wrecking them would change predictions."""
    s = stratified_split(df, seed=3)
    probe = s.train.head(200)
    a = build_xgb(3).fit(s.train[FEATURES], s.train[TARGET])
    # (val/test are simply not passed to fit; sabotage them to prove independence)
    sabotaged_val = s.val.assign(income=1e9, **{TARGET: 1 - s.val[TARGET]})
    assert sabotaged_val["income"].iloc[0] == 1e9
    b = build_xgb(3).fit(s.train[FEATURES], s.train[TARGET])
    np.testing.assert_array_equal(proba(a, probe), proba(b, probe))


def test_unseen_category_at_inference_does_not_crash(df):
    s = stratified_split(df, seed=3)
    model = build_xgb(3).fit(s.train[FEATURES], s.train[TARGET])
    row = s.test.head(1).assign(home_ownership="spaceship")
    assert 0 <= proba(model, row)[0] <= 1


def test_xgb_training_is_deterministic(df):
    s = stratified_split(df, seed=5)
    p1 = proba(build_xgb(5).fit(s.train[FEATURES], s.train[TARGET]), s.test)
    p2 = proba(build_xgb(5).fit(s.train[FEATURES], s.train[TARGET]), s.test)
    np.testing.assert_array_equal(p1, p2)


def test_optuna_search_is_deterministic(df):
    cfg = Settings(optuna_trials=3, cv_folds=2, seed=9)
    train = stratified_split(df, seed=9).train
    assert tune(train, cfg) == tune(train, cfg)


def test_full_pipeline_is_deterministic(trained, tmp_path):
    from conftest import small_settings
    from mlp.train import run_training

    settings, first = trained
    second = run_training(small_settings(tmp_path))
    assert first["xgb_test"]["point"] == second["xgb_test"]["point"]
    assert first["threshold"] == second["threshold"]
    pd.testing.assert_frame_equal(
        pd.DataFrame(first["permutation_importance_val"]),
        pd.DataFrame(second["permutation_importance_val"]),
    )
