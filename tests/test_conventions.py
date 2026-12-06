"""Fixed-income maths: exact identities, no-arbitrage bounds and property-based checks."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from illiquid_valuation.conventions import (
    add_months,
    build_cashflow_grid,
    dirty_price,
    price_and_risk,
    yield_from_price,
)

D = np.datetime64


def grid1(settle="2025-03-15", maturity="2030-03-15", coupon=0.08, freq=2):
    return build_cashflow_grid(np.array([D(settle)]), np.array([D(maturity)]), np.array([coupon]), np.array([freq]))


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_par_bond_prices_at_par_on_coupon_date(freq):
    g = grid1(coupon=0.075, freq=freq)
    assert g.accrued[0] == pytest.approx(0.0, abs=1e-12)
    assert dirty_price(g, np.array([0.075]))[0] == pytest.approx(100.0, abs=1e-9)


def test_zero_coupon_is_pure_discount():
    g = grid1(coupon=0.0, freq=1)
    assert dirty_price(g, np.array([0.06]))[0] == pytest.approx(100 / 1.06**5, rel=1e-12)


def test_accrued_interest_half_period():
    g = grid1(settle="2025-06-14", maturity="2030-03-15", coupon=0.08, freq=1)
    # 91 of 365 days into the period 2025-03-15 -> 2026-03-15
    assert g.accrued[0] == pytest.approx(8.0 * 91 / 365, rel=1e-12)


def test_add_months_clamps_month_end():
    out = add_months(np.array([D("2025-01-31"), D("2024-08-31")]), np.array([1, -6]))
    assert out.tolist() == [D("2025-02-28").astype(object), D("2024-02-29").astype(object)]


def test_dv01_matches_finite_difference():
    g = grid1(coupon=0.09)
    y = np.array([0.081])
    _, _, dv01 = price_and_risk(g, y)
    fd = (dirty_price(g, y - 1e-6) - dirty_price(g, y + 1e-6)) / 2e-6 * 1e-4
    assert dv01[0] == pytest.approx(fd[0], rel=1e-7)


def test_rejects_matured_and_bad_frequency():
    with pytest.raises(ValueError):
        grid1(settle="2030-03-15")
    with pytest.raises(ValueError):
        grid1(freq=3)


def test_rejects_non_finite_yield():
    with pytest.raises(ValueError):
        dirty_price(grid1(), np.array([np.nan]))


bond = st.tuples(
    st.integers(0, 3000),                 # settle offset days
    st.integers(1, 365 * 40),             # remaining days
    st.floats(0.0, 0.30),                 # coupon
    st.sampled_from([1, 2, 4, 12]),
    st.floats(0.0, 0.6),                  # yield
)


@given(bond)
def test_price_properties(b):
    off, rem, cpn, f, y = b
    settle = D("2020-01-01") + np.timedelta64(off, "D")
    g = build_cashflow_grid(np.array([settle]), np.array([settle + np.timedelta64(rem, "D")]),
                            np.array([cpn]), np.array([f]))
    p, md, dv01 = price_and_risk(g, np.array([y]))
    assert np.isfinite(p).all() and p[0] > 0
    assert p[0] <= g.undiscounted_total[0] + 1e-9            # no-arbitrage for y >= 0
    assert 0 <= g.accrued[0] <= 100 * cpn / f + 1e-12
    assert 0 < md[0] <= g.final_time_years[0] + 1e-12        # mod duration <= Macaulay <= T
    assert dv01[0] > 0
    p_up = dirty_price(g, np.array([y + 0.001]))
    assert p_up[0] < p[0]                                    # strictly decreasing in yield
    y_back = yield_from_price(g, p)
    assert y_back[0] == pytest.approx(y, abs=1e-9)           # exact round trip


def test_vectorised_equals_scalar(rng):
    n = 64
    settle = np.full(n, D("2025-05-05"))
    mat = settle + rng.integers(30, 365 * 30, n).astype("timedelta64[D]")
    cpn = rng.uniform(0, 0.2, n)
    f = rng.choice([1, 2, 4, 12], n)
    y = rng.uniform(0.0, 0.2, n)
    batch = dirty_price(build_cashflow_grid(settle, mat, cpn, f), y)
    for i in range(n):
        one = dirty_price(build_cashflow_grid(settle[i:i + 1], mat[i:i + 1], cpn[i:i + 1], f[i:i + 1]), y[i:i + 1])
        assert one[0] == pytest.approx(batch[i], rel=1e-14)
