"""Input drift check: PSI (all features) and KS test (numerics) vs a reference sample.

PSI rule of thumb: <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift.
The thresholds are conventions, not statistical guarantees.

CLI: ``python -m mlp.drift --reference REF.csv --current NEW.csv [--out report.json]``
Exit codes: 0 = no drift, 1 = drift flagged (so it can gate a pipeline), 2 = unusable input
(too few rows, a column that is entirely missing in the reference).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from mlp.data import CATEGORICAL, NUMERIC

PSI_WARN = 0.10
PSI_ALERT = 0.25
EPS = 1e-4


def _psi_from_counts(ref: np.ndarray[Any, Any], cur: np.ndarray[Any, Any]) -> float:
    r = np.clip(ref / ref.sum(), EPS, None)
    c = np.clip(cur / cur.sum(), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """PSI with bin edges from reference quantiles; missing values get their own bin."""
    ref_v, cur_v = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    if len(ref_v) == 0:
        raise ValueError("reference column has no non-missing values; PSI bins are undefined")
    edges = np.unique(np.quantile(ref_v, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant reference feature: a single bin
        edges = np.array([-np.inf, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.append(np.histogram(ref_v, edges)[0], ref.isna().sum())
    c = np.append(np.histogram(cur_v, edges)[0], cur.isna().sum())
    return _psi_from_counts(r.astype(float), c.astype(float))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    """PSI over category frequencies (unseen categories count as their own levels)."""
    levels = sorted(set(ref.unique()) | set(cur.unique()))
    r = ref.value_counts().reindex(levels, fill_value=0).to_numpy(dtype=float)
    c = cur.value_counts().reindex(levels, fill_value=0).to_numpy(dtype=float)
    return _psi_from_counts(r, c)


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame) -> dict[str, Any]:
    """Per-feature PSI (+ KS for numerics) and a status of ok / warn / alert."""
    if len(cur) < 30:
        raise ValueError("Need at least 30 current rows for a meaningful drift check")
    features: dict[str, dict[str, Any]] = {}
    for col in NUMERIC:
        if ref[col].notna().sum() == 0:
            raise ValueError(
                f"reference column '{col}' is entirely missing; cannot build a baseline"
            )
        psi = psi_numeric(ref[col], cur[col])
        if cur[col].notna().sum() == 0:
            # Every current value is missing: PSI (missing-bin) is still defined and huge, but KS
            # has no sample. Report it explicitly instead of crashing or hiding it.
            features[col] = {"psi": psi, "ks_stat": None, "ks_pvalue": None, "all_missing": True}
            continue
        ks = ks_2samp(ref[col].dropna(), cur[col].dropna())
        features[col] = {"psi": psi, "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue)}
    for col in CATEGORICAL:
        features[col] = {"psi": psi_categorical(ref[col], cur[col])}
    for info in features.values():
        info["status"] = (
            "alert"
            if info["psi"] > PSI_ALERT or info.get("all_missing")
            else "warn"
            if info["psi"] > PSI_WARN
            else "ok"
        )
    flagged = [k for k, v in features.items() if v["status"] != "ok"]
    return {
        "n_reference": len(ref),
        "n_current": len(cur),
        "features": features,
        "flagged": flagged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Input drift check (PSI + KS).")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        report = drift_report(pd.read_csv(args.reference), pd.read_csv(args.current))
    except (ValueError, OSError, KeyError) as exc:  # unusable input; not "drift found" (exit 1)
        print(f"drift check could not run: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text)
    print(text)
    return 1 if report["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
