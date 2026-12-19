"""Synthetic credit-risk data, schema validation and leakage-safe splits.

The data is SYNTHETIC: generated from a hand-written logistic model with a fixed
seed. It resembles a credit-default problem but carries no real-world signal, so
metrics on it say nothing about real lending performance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandera.pandas as pa
from sklearn.model_selection import train_test_split

NUMERIC = [
    "age",
    "income",
    "loan_amount",
    "loan_term_months",
    "employment_years",
    "prior_delinquencies",
    "credit_utilization",
]
CATEGORICAL = ["home_ownership", "loan_purpose"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "default"
TIME_COL = "application_month"
GROUP_COL = "age_band"
HOME = ["rent", "mortgage", "own"]
PURPOSE = ["debt_consolidation", "car", "education", "home_improvement", "business"]
AGE_BANDS = ["<30", "30-49", "50+"]

SCHEMA = pa.DataFrameSchema(
    {
        "age": pa.Column(int, pa.Check.in_range(18, 100)),
        "income": pa.Column(float, pa.Check.in_range(1_000, 5_000_000)),
        "loan_amount": pa.Column(float, pa.Check.in_range(500, 1_000_000)),
        "loan_term_months": pa.Column(int, pa.Check.isin([12, 24, 36, 48, 60])),
        "employment_years": pa.Column(float, pa.Check.in_range(0, 60), nullable=True),
        "prior_delinquencies": pa.Column(int, pa.Check.in_range(0, 50)),
        "credit_utilization": pa.Column(float, pa.Check.in_range(0, 1.5)),
        "home_ownership": pa.Column(str, pa.Check.isin(HOME)),
        "loan_purpose": pa.Column(str, pa.Check.isin(PURPOSE)),
        TIME_COL: pa.Column(int, pa.Check.in_range(0, 35)),
        GROUP_COL: pa.Column(str, pa.Check.isin(AGE_BANDS)),
        TARGET: pa.Column(int, pa.Check.isin([0, 1])),
    },
    strict=True,
    coerce=False,
)


def age_band(age: pd.Series) -> pd.Series:
    """Bucket age into the fairness slice column (age is also a model feature)."""
    bands = pd.cut(age, bins=[0, 29, 49, 200], labels=AGE_BANDS)
    return bands.astype(str)


def generate(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Generate the synthetic dataset. Deterministic for a given (n, seed).

    A mild covariate drift is built in: later months skew toward higher
    utilization and larger loans, so the drift check has something to find.
    """
    rng = np.random.default_rng(seed)
    month = rng.integers(0, 36, n)
    drift = month / 35.0
    age = np.clip(rng.normal(41, 12, n), 18, 85).round().astype(int)
    income = np.clip(rng.lognormal(10.9, 0.5, n), 5_000, 2_000_000).round(2)
    loan_amount = np.clip(income * rng.uniform(0.1, 1.2, n) * (1 + 0.25 * drift), 500, 900_000)
    util = np.clip(rng.beta(2, 4, n) + 0.08 * drift, 0, 1.4)
    emp = np.clip(rng.gamma(3.0, 3.0, n), 0, 50).round(1)
    emp[rng.random(n) < 0.04] = np.nan  # realistic missingness
    delinq = rng.poisson(0.4, n).clip(0, 20)
    term = rng.choice([12, 24, 36, 48, 60], n, p=[0.1, 0.2, 0.35, 0.15, 0.2])
    home = rng.choice(HOME, n, p=[0.45, 0.35, 0.2])
    purpose = rng.choice(PURPOSE, n, p=[0.4, 0.2, 0.1, 0.2, 0.1])

    logit = (
        -5.2
        + 3.0 * util
        + 0.7 * delinq
        + 1.4 * (loan_amount / income)
        - 0.03 * np.nan_to_num(emp, nan=5.0)
        - 0.012 * (age - 41)
        + 0.008 * term
        + 0.3 * (home == "rent")
        + 0.4 * (purpose == "business")
        + rng.normal(0, 0.3, n)  # irreducible noise
    )
    default = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "loan_amount": loan_amount.round(2),
            "loan_term_months": term.astype(int),
            "employment_years": emp,
            "prior_delinquencies": delinq.astype(int),
            "credit_utilization": util.round(4),
            "home_ownership": home.astype(str),
            "loan_purpose": purpose.astype(str),
            TIME_COL: month.astype(int),
            TARGET: default,
        }
    )
    df[GROUP_COL] = age_band(df["age"])
    return validate(df)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Validate against SCHEMA; raises ``pandera.errors.SchemaErrors`` on any violation."""
    return SCHEMA.validate(df, lazy=True)


@dataclass(frozen=True)
class Splits:
    """Disjoint train/validation/test frames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def stratified_split(
    df: pd.DataFrame, seed: int, val_size: float = 0.2, test_size: float = 0.2
) -> Splits:
    """60/20/20 stratified split on the target.

    Split happens BEFORE any fitting (imputer, scaler, encoder, model, threshold)
    so nothing learned from val/test can leak into training.
    """
    rest, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    train, val = train_test_split(
        rest, test_size=val_size / (1 - test_size), stratify=rest[TARGET], random_state=seed
    )
    return Splits(
        train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
    )


def time_split(df: pd.DataFrame, train_until: int = 23, val_until: int = 29) -> Splits:
    """Out-of-time split: train on early months, validate on middle, test on the latest."""
    train = df[df[TIME_COL] <= train_until]
    val = df[(df[TIME_COL] > train_until) & (df[TIME_COL] <= val_until)]
    test = df[df[TIME_COL] > val_until]
    return Splits(
        train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
    )
