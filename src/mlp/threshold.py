"""Decision threshold chosen by minimising expected cost, not by the 0.5 default.

With a ~12% default rate and FN costing 8x an FP, 0.5 would approve far too
many bad loans. The cost matrix is explicit config so the choice is auditable.
"""

from __future__ import annotations

import numpy as np

from mlp.metrics import Arr, IntArr, expected_cost


def choose_threshold(y: IntArr, p: Arr, cost_fn: float, cost_fp: float) -> float:
    """Grid-search the threshold with the lowest mean cost on the VALIDATION set only."""
    grid = np.linspace(0.01, 0.99, 197)
    costs = [expected_cost(y, p, float(t), cost_fn, cost_fp) for t in grid]
    return float(grid[int(np.argmin(costs))])


def policy_costs(
    y: IntArr, p: Arr, threshold: float, cost_fn: float, cost_fp: float
) -> dict[str, float]:
    """Compare the model policy with the two trivial policies (approve all / decline all)."""
    return {
        "model": expected_cost(y, p, threshold, cost_fn, cost_fp),
        "approve_all": expected_cost(y, p, 2.0, cost_fn, cost_fp),
        "decline_all": expected_cost(y, p, -1.0, cost_fn, cost_fp),
    }
