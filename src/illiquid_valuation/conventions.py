"""Vectorised fixed-income conventions for fixed-coupon bullet bonds.

Conventions (documented, deliberately explicit):

* Coupon schedule is generated backwards from maturity in steps of 12/f months
  (day-of-month clamped to month end).
* Accrual and discounting periods use ACT/ACT (ICMA): the fraction of the
  current coupon period elapsed is ``days(prev->settle) / days(prev->next)``.
* Street-convention yield: ``dirty = sum CF_j (1 + y/f)^-(w + j)`` where ``w`` is
  the fraction of the current period still to run.
* Tenor in years for modelling features is ACT/365F.

Everything works on whole batches (``n`` bonds) using an ``(n, P)`` cash-flow
grid, so pricing 10k instruments is a handful of numpy kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

YIELD_LOWER = -0.99   # keeps 1 + y/f > 0 for every supported frequency
YIELD_UPPER = 5.0


def rowsum(a: np.ndarray) -> np.ndarray:
    """Left-to-right row sum. Unlike numpy's pairwise ``sum``, the result does not depend
    on how many zero-padded columns follow, so a bond's price is bitwise identical whether
    it is valued alone or inside a batch with longer-dated bonds."""
    out = np.zeros(a.shape[0])
    for j in range(a.shape[1]):
        out += a[:, j]
    return out


def as_day(x) -> np.ndarray:
    return np.asarray(x, dtype="datetime64[D]")


def year_fraction_act365(start, end) -> np.ndarray:
    return (as_day(end) - as_day(start)).astype(np.int64) / 365.0


def add_months(dates, months) -> np.ndarray:
    """Calendar month arithmetic with end-of-month clamping (vectorised)."""
    dates = as_day(dates)
    months = np.asarray(months, dtype=np.int64)
    month = dates.astype("datetime64[M]")
    day0 = (dates - month.astype("datetime64[D]")).astype(np.int64)
    target = month + months.astype("timedelta64[M]")
    month_len = ((target + 1).astype("datetime64[D]") - target.astype("datetime64[D]")).astype(np.int64)
    return target.astype("datetime64[D]") + np.minimum(day0, month_len - 1).astype("timedelta64[D]")


@dataclass(frozen=True)
class CashflowGrid:
    exponents: np.ndarray      # (n, P) discount exponents in coupon periods (w + j)
    amounts: np.ndarray        # (n, P) cash flows per 100 face, 0 where padded
    freq: np.ndarray           # (n,)
    accrued: np.ndarray        # (n,) accrued interest per 100 face
    coupon_per_period: np.ndarray
    n_flows: np.ndarray        # (n,)

    @property
    def undiscounted_total(self) -> np.ndarray:
        return rowsum(self.amounts)

    @property
    def final_time_years(self) -> np.ndarray:
        """Time to the last cash flow in coupon-period years (Macaulay-duration upper bound)."""
        if self.n_flows.size == 0:
            return np.zeros(0)
        return self.exponents[np.arange(self.n_flows.size), self.n_flows - 1] / self.freq


def build_cashflow_grid(settle, maturity, coupon_rate, freq, face: float = 100.0) -> CashflowGrid:
    settle = as_day(settle)
    maturity = as_day(maturity)
    coupon_rate = np.asarray(coupon_rate, dtype=np.float64)
    freq = np.asarray(freq, dtype=np.int64)
    settle, maturity, coupon_rate, freq = np.broadcast_arrays(settle, maturity, coupon_rate, freq)
    n = settle.shape[0]
    if n == 0:
        z = np.zeros((0, 1))
        e = np.zeros(0)
        return CashflowGrid(z, z, freq, e, e, np.zeros(0, dtype=np.int64))
    if np.any(maturity <= settle):
        raise ValueError("maturity must be strictly after settlement")
    if np.any(~np.isin(freq, (1, 2, 4, 12))):
        raise ValueError("unsupported coupon frequency")

    step = 12 // freq
    tenor_days = (maturity - settle).astype(np.int64)
    kmax = int(np.max(np.ceil(tenor_days / 365.0 * freq))) + 2
    k = np.arange(kmax + 1, dtype=np.int64)
    dates = add_months(maturity[:, None], -(k[None, :] * step[:, None]))     # decreasing in k
    n_flows = (dates > settle[:, None]).sum(axis=1)
    if np.any(n_flows > kmax):  # pragma: no cover - guarded by construction of kmax
        raise RuntimeError("schedule grid too small")
    rows = np.arange(n)
    nxt = dates[rows, n_flows - 1]
    prv = dates[rows, n_flows]
    period_days = (nxt - prv).astype(np.int64)
    w = (nxt - settle).astype(np.int64) / period_days                         # (0, 1]

    P = int(n_flows.max())
    j = np.arange(P)
    mask = j[None, :] < n_flows[:, None]
    exponents = w[:, None] + j[None, :]
    cpn = face * coupon_rate / freq
    amounts = np.where(mask, cpn[:, None], 0.0)
    amounts[rows, n_flows - 1] += face
    accrued = cpn * (1.0 - w)
    return CashflowGrid(exponents, amounts, freq.astype(np.float64), accrued, cpn, n_flows)


def _discount(grid: CashflowGrid, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.float64)
    if np.any(~np.isfinite(y)) or np.any(y <= YIELD_LOWER):
        raise ValueError("yield must be finite and > -99%")
    base = 1.0 + y / grid.freq
    df = base[:, None] ** (-grid.exponents)
    return base, df


def dirty_price(grid: CashflowGrid, y) -> np.ndarray:
    _, df = _discount(grid, y)
    return rowsum(grid.amounts * df)


def price_and_risk(grid: CashflowGrid, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dirty price, modified duration, DV01 per 100 face)."""
    base, df = _discount(grid, y)
    pv = grid.amounts * df
    price = rowsum(pv)
    dpdy = -rowsum(pv * grid.exponents) / (grid.freq * base)
    mod_dur = -dpdy / price
    dv01 = -dpdy * 1e-4
    return price, mod_dur, dv01


def yield_from_price(grid: CashflowGrid, target_dirty, tol: float = 1e-12, max_iter: int = 200) -> np.ndarray:
    """Safeguarded Newton / bisection inversion of the (monotone) price-yield map."""
    target = np.asarray(target_dirty, dtype=np.float64)
    n = target.shape[0]
    lo = np.full(n, YIELD_LOWER + 1e-6)
    hi = np.full(n, YIELD_UPPER)
    p_lo, p_hi = dirty_price(grid, lo), dirty_price(grid, hi)
    if np.any(~np.isfinite(target)) or np.any(target > p_lo) or np.any(target < p_hi):
        raise ValueError("target price outside attainable range")
    y = np.full(n, 0.07)
    for _ in range(max_iter):
        p, _, dv01 = price_and_risk(grid, y)
        f = p - target
        lo = np.where(f > 0, y, lo)      # price too high -> yield must rise
        hi = np.where(f <= 0, y, hi)
        slope = -dv01 * 1e4
        newton = y - f / np.where(slope != 0, slope, -1.0)
        bisect = 0.5 * (lo + hi)
        y_new = np.where((newton > lo) & (newton < hi), newton, bisect)
        if np.max(np.abs(y_new - y)) < tol:
            return y_new
        y = y_new
    return y
