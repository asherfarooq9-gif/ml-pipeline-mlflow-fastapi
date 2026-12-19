import pandas as pd
import pandera.errors as pe
import pytest

from mlp.data import (
    TARGET,
    TIME_COL,
    generate,
    stratified_split,
    time_split,
    validate,
)


def test_generated_data_passes_schema(df):
    assert len(df) == 4_000
    assert 0.03 < df[TARGET].mean() < 0.3  # imbalanced but learnable


def test_generation_is_deterministic():
    pd.testing.assert_frame_equal(generate(500, 1), generate(500, 1))
    assert not generate(500, 1).equals(generate(500, 2))


@pytest.mark.parametrize(
    ("column", "bad"),
    [
        ("age", 5),
        ("credit_utilization", -0.1),
        ("loan_term_months", 37),
        ("home_ownership", "castle"),
        (TARGET, 2),
    ],
)
def test_schema_rejects_bad_values(df, column, bad):
    broken = df.copy()
    broken.loc[0, column] = bad
    with pytest.raises(pe.SchemaErrors):
        validate(broken)


def test_schema_rejects_missing_and_extra_columns(df):
    with pytest.raises(pe.SchemaErrors):
        validate(df.drop(columns=["income"]))
    with pytest.raises(pe.SchemaErrors):
        validate(df.assign(surprise=1))


def test_missing_values_only_allowed_where_declared(df):
    assert df["employment_years"].isna().any()
    broken = df.copy()
    broken.loc[0, "income"] = float("nan")
    with pytest.raises(pe.SchemaErrors):
        validate(broken)


def test_stratified_split_is_disjoint_stratified_and_complete(df):
    tagged = df.assign(rid=range(len(df)))
    s = stratified_split(tagged, seed=1)
    ids = [set(x["rid"]) for x in (s.train, s.val, s.test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(i) for i in ids) == len(df)
    rates = [x[TARGET].mean() for x in (s.train, s.val, s.test)]
    assert max(rates) - min(rates) < 0.01
    assert len(s.train) == pytest.approx(0.6 * len(df), abs=2)


def test_time_split_respects_time_order(df):
    s = time_split(df)
    assert s.train[TIME_COL].max() < s.val[TIME_COL].min()
    assert s.val[TIME_COL].max() < s.test[TIME_COL].min()
    assert len(s.train) + len(s.val) + len(s.test) == len(df)
