"""Runtime invariant audit applied to every batch the pipeline produces.

Each check returns the number of violating rows; the pipeline fails (non-zero exit)
if any count is non-zero. The same checks are asserted in the test-suite.
"""

from __future__ import annotations

import numpy as np

from .config import CalibrationConfig
from .domain import BUCKET_OF_RATING, N_RATINGS
from .engine import BatchValuation, ValuationEngine
from .features import COL, FeatureFrame

ABS_TOL = 1e-9


def audit(bv: BatchValuation, calib: CalibrationConfig) -> dict[str, int]:
    n = len(bv)
    if n == 0:
        return {}
    arrays = [bv.spread_mid, bv.spread_lo, bv.spread_hi, bv.ytm, bv.dirty, bv.clean, bv.clean_lo,
              bv.clean_hi, bv.mod_duration, bv.dv01, bv.accrued]
    finite = np.ones(n, dtype=bool)
    for a in arrays:
        finite &= np.all(np.isfinite(a.reshape(n, -1)), axis=1)
    lo, hi, mid = bv.spread_lo, bv.spread_hi, bv.spread_mid[:, None]
    tol = ABS_TOL
    checks = {
        "finite_outputs": ~finite,
        "spread_within_safety_bounds": (lo < calib.spread_floor_bps - tol).any(1) | (hi > calib.spread_cap_bps + tol).any(1),
        "spread_interval_contains_point": ((lo > mid + tol) | (hi < mid - tol)).any(1),
        "intervals_nested_across_levels": (np.diff(lo, axis=1) > tol).any(1) | (np.diff(hi, axis=1) < -tol).any(1),
        "price_interval_contains_point": ((bv.clean_lo > bv.clean[:, None] + ABS_TOL) | (bv.clean_hi < bv.clean[:, None] - ABS_TOL)).any(1),
        "price_positive": bv.dirty <= 0,
        "no_arbitrage_price_bound": (bv.ytm >= 0) & (bv.dirty > bv.cashflow_total + ABS_TOL),
        "clean_dirty_accrued_identity": np.abs(bv.dirty - bv.accrued - bv.clean) > 1e-9,
        "accrued_in_range": (bv.accrued < -ABS_TOL) | (bv.accrued > bv.cashflow_total),
        "yield_equals_benchmark_plus_spread": np.abs(bv.ytm - bv.frame.benchmark_yield - bv.spread_mid / 1e4) > 1e-12,
        "dv01_positive": bv.dv01 <= 0,
        "duration_bounded_by_final_cashflow": (bv.mod_duration <= 0) | (bv.mod_duration > bv.final_time + 1e-9),
    }
    return {k: int(np.count_nonzero(v)) for k, v in checks.items()}


def rating_monotonicity_violations(engine: ValuationEngine, frame: FeatureFrame) -> int:
    """Downgrading one notch (all else fixed) must never lower the point spread."""
    X = frame.X
    r = X[:, COL["rating_ord"]].astype(np.int64)
    ok = r < N_RATINGS - 1
    X0, X1 = X[ok], X[ok].copy()
    X1[:, COL["rating_ord"]] += 1
    m0, _, _ = engine.model.predict(X0)
    m1, _, _ = engine.model.predict(X1)
    prior = engine.prior
    levels = np.maximum.accumulate(prior.level[None, :] + frame.factors[ok][:, BUCKET_OF_RATING], axis=1)
    rows = np.arange(int(ok.sum()))
    s0 = levels[rows, r[ok]] + m0
    s1 = levels[rows, r[ok] + 1] + m1
    return int(np.count_nonzero(s1 < s0 - 1e-12))
