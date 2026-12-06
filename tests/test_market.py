"""Point-in-time market data: no look-ahead, exclusion, lag, robust statistics, monotone anchor."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from illiquid_valuation.anchor import StructuralPrior, daily_factors
from illiquid_valuation.domain import N_RATINGS
from illiquid_valuation.market import MarketDataUnavailable, robust_center


def test_snapshot_has_no_look_ahead(system):
    store = system.store
    for day in (20, 80, 150):
        snap = store.snapshot(day)
        assert snap.peer_day.max() <= day
        assert np.all(store.tape.day[snap.peer_idx] <= day)


def test_exclusion_hides_prints_and_own_history_is_strictly_past(system):
    store = system.store
    day = 120
    today = store.trades_on(day)
    snap = store.snapshot(day, exclude=today)
    assert not np.isin(today, snap.peer_idx).any()
    b = int(store.tape.bond[today[0]])
    _, days_since, _ = snap.own_history(b)
    assert np.isnan(days_since) or days_since >= 1


def test_market_lag_hides_recent_prints_and_marks_anchor_stale(system):
    snap = system.store.snapshot(120, market_lag=5)
    assert snap.peer_day.max() <= 115
    assert snap.factor_stale.all()


def test_suppress_own_history(system):
    store = system.store
    b = int(store.tape.bond[store.trades_on(140)[0]])
    assert store.snapshot(140, suppress_own=True).own_history(b)[2] == 0


def test_day_asof_bounds(system):
    store = system.store
    with pytest.raises(MarketDataUnavailable):
        store.day_asof(store.dates[0] - np.timedelta64(1, "D"))
    with pytest.raises(MarketDataUnavailable):
        store.day_asof(store.dates[-1] + np.timedelta64(1, "D"))
    for k in range(1, 4):                         # weekends / holidays resolve to the prior business day
        d = store.dates[10] + np.timedelta64(k, "D")
        assert store.dates[store.day_asof(d)] <= d < store.dates[store.day_asof(d)] + np.timedelta64(4, "D")


def test_robust_center_rejects_fat_finger():
    z = np.array([0.0, 0.01, -0.02, 0.015, 0.005, 3.0])
    c, keep = robust_center(z, 4.0, 0.05)
    assert not keep[-1] and abs(c) < 0.02


def test_daily_factors_carry_forward_when_thin():
    day = np.array([0, 0, 0, 2, 2, 2])
    bucket = np.zeros(6, int)
    resid = np.array([1.0, 1.0, 1.0, 1.5, 1.5, 1.5])
    F, stale = daily_factors(day, bucket, resid, n_days=3, min_count=3, shrink=0.0)
    assert F[1, 0] == 1.0 and stale[1, 0] and F[2, 0] == 1.5 and not stale[2, 0]


def test_daily_factor_resists_single_outlier_and_shrinks():
    day = np.zeros(4, int)
    bucket = np.zeros(4, int)
    resid = np.array([0.1, 0.1, 0.1, 3.0])            # 20x print in a thin bucket
    F, _ = daily_factors(day, bucket, resid, n_days=1, min_count=3, max_abs=2.0, shrink=3.0)
    assert F[0, 0] == (3 * 0.1 + 3 * 0.0) / 6


@given(st.lists(st.floats(-2, 2), min_size=3, max_size=3),
       st.lists(st.floats(2, 8), min_size=N_RATINGS, max_size=N_RATINGS), st.floats(0.01, 40))
def test_anchor_monotone_in_rating_for_any_market_state(factors, levels, tenor):
    prior = StructuralPrior(np.maximum.accumulate(np.array(levels)), 0.1)
    a = prior.anchor_log(np.arange(N_RATINGS), np.full(N_RATINGS, tenor), np.array(factors))
    assert np.all(np.diff(a) >= 0)
