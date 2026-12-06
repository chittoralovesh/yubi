"""Deterministic synthetic Indian-style corporate bond market.

Generative model (log credit spread over the sovereign curve, bond i, day t):

    log s*_{i,t} = a_{rating} + g(tenor_{i,t}) + sector + seniority - liq * log(size/300)
                   + interaction(real-estate x sub-IG) + u_issuer + e_bond      (static)
                   + M_{bucket(i), t}                                         (market factor)
                   + v_{issuer, t}                                            (issuer AR(1) drift)

Observed trade spreads add heteroscedastic Student-t(6) noise whose scale grows with
credit risk and shrinks with issue size, plus rare fat-finger prints. A regime shift
in the test window jumps the market factors (more for lower ratings) and multiplies
the noise volatility -- the model never sees this regime during fit/calibration.

The trade probability depends on issue size, issuer liquidity and rating, so most
bonds are genuinely illiquid (trade on a few percent of days).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .curve import BenchmarkCurve
from .domain import BUCKET_OF_RATING, N_RATINGS, SECTORS, Sector
from .instruments import Universe

BASE_SPREAD_BPS = np.array([55, 75, 95, 125, 165, 205, 255, 330, 410, 510, 690, 900], dtype=np.float64)
SECTOR_EFFECT = np.array([0.0, 0.15, 0.10, 0.05, 0.08, 0.30, -0.15])
SENIORITY_EFFECT = np.array([0.0, 0.12, 0.40])
RATING_PROBS = np.array([0.10, 0.11, 0.13, 0.12, 0.11, 0.10, 0.09, 0.08, 0.06, 0.05, 0.03, 0.02])
REAL_ESTATE = SECTORS.index(Sector.REAL_ESTATE)


@dataclass(frozen=True)
class TradeTape:
    """Columnar trade prints, sorted by day. ``fair_spread_bps`` is NaN for real data."""

    day: np.ndarray
    bond: np.ndarray
    spread_bps: np.ndarray
    fair_spread_bps: np.ndarray
    is_outlier: np.ndarray

    def __post_init__(self) -> None:
        if np.any(np.diff(self.day) < 0):
            raise ValueError("trade tape must be sorted by day")
        if np.any(~np.isfinite(self.spread_bps)) or np.any(self.spread_bps <= 0):
            raise ValueError("trade spreads must be finite and positive")

    def __len__(self) -> int:
        return int(self.day.shape[0])


@dataclass(frozen=True)
class SimulatedMarket:
    universe: Universe
    tape: TradeTape
    dates: np.ndarray                 # datetime64[D] business dates
    curves: tuple[BenchmarkCurve, ...]
    holdout_issuer: np.ndarray        # (n_issuers,) bool, never used for fit / calibration
    config: SimulationConfig


def _static_log_spread(u: Universe, tenor: np.ndarray, issuer_eff: np.ndarray, bond_eff: np.ndarray,
                       idx: np.ndarray) -> np.ndarray:
    r = u.rating[idx]
    t = tenor
    term = 0.16 * np.log1p(t) + 0.10 * np.exp(-((t - 4.0) ** 2) / 8.0)
    liq = -0.10 * (np.log(u.issue_size[idx]) - np.log(300.0))
    inter = 0.25 * ((u.sector[idx] == REAL_ESTATE) & (r >= 7))
    return (np.log(BASE_SPREAD_BPS[r]) + term + SECTOR_EFFECT[u.sector[idx]]
            + SENIORITY_EFFECT[u.seniority[idx]] + liq + inter
            + issuer_eff[u.issuer_code[idx]] + bond_eff[idx])


def simulate_market(cfg: SimulationConfig) -> SimulatedMarket:
    rng = np.random.default_rng(cfg.seed)
    T = cfg.n_days
    dates = np.busday_offset(np.datetime64("2025-01-01"), np.arange(T), roll="forward")

    # --- sovereign curve: Nelson-Siegel factors following small random walks ---
    b0 = np.clip(0.071 + np.cumsum(rng.normal(0, 4e-4, T)), 0.05, 0.10)
    b1 = np.clip(-0.012 + np.cumsum(rng.normal(0, 3e-4, T)), -0.04, 0.02)
    b2 = np.clip(0.006 + np.cumsum(rng.normal(0, 3e-4, T)), -0.03, 0.03)
    curves = tuple(BenchmarkCurve.nelson_siegel(b0[d], b1[d], b2[d], 2.5) for d in range(T))

    # --- issuers ---
    n_iss = cfg.n_issuers
    iss_sector = rng.integers(0, len(SECTORS), n_iss)
    iss_rating = rng.choice(N_RATINGS, size=n_iss, p=RATING_PROBS / RATING_PROBS.sum())
    iss_effect = rng.normal(0, 0.22, n_iss)
    iss_liq = rng.normal(0, 0.6, n_iss)
    holdout = rng.random(n_iss) < cfg.holdout_issuer_frac
    holdout[rng.integers(0, n_iss)] = True
    issuer_ids = np.array([f"ISS{k:04d}" for k in range(n_iss)], dtype=object)

    # --- bonds ---
    counts = rng.integers(cfg.bonds_per_issuer[0], cfg.bonds_per_issuer[1] + 1, n_iss)
    issuer_code = np.repeat(np.arange(n_iss), counts)
    within = np.concatenate([np.arange(c) for c in counts])
    n = issuer_code.size
    seniority = rng.choice(3, size=n, p=[0.45, 0.45, 0.10])
    rating = np.clip(iss_rating[issuer_code] + np.where(seniority == 2, rng.integers(1, 3, n), 0), 0, N_RATINGS - 1)
    horizon_days = int((dates[-1] - dates[0]).astype(np.int64)) + 60
    remaining_days = horizon_days + rng.integers(200, int(14 * 365), n)
    maturity = dates[0] + remaining_days.astype("timedelta64[D]")
    seasoning = rng.integers(30, 8 * 365, n)
    issue_date = dates[0] - seasoning.astype("timedelta64[D]")
    freq = rng.choice(np.array([1, 2, 4]), size=n, p=[0.70, 0.25, 0.05])
    issue_size = np.clip(np.exp(rng.normal(np.log(300.0), 1.0, n)), 10.0, 20000.0)
    orig_tenor = (maturity - issue_date).astype(np.int64) / 365.0
    coupon_raw = 0.071 + BASE_SPREAD_BPS[rating] / 1e4 + 0.002 * np.log1p(orig_tenor) + rng.normal(0, 0.004, n)
    coupon = np.clip(np.round(coupon_raw / 0.0005) * 0.0005, 0.04, 0.16)
    universe = Universe(
        isin=np.array([f"SYN{c:04d}B{w:03d}" for c, w in zip(issuer_code, within)], dtype=object),
        issuer_code=issuer_code, issuer_ids=issuer_ids, sector=iss_sector[issuer_code], rating=rating,
        seniority=seniority, coupon=coupon, freq=freq, issue_date=issue_date, maturity=maturity,
        issue_size=issue_size,
    )
    bond_eff = rng.normal(0, 0.07, n)

    # --- market dynamics ---
    common = np.cumsum(rng.normal(0, 0.006, T))
    vol = np.array([0.006, 0.010, 0.018])
    M = common[:, None] * np.array([0.7, 1.0, 1.4])[None, :] + np.cumsum(rng.normal(0, 1, (T, 3)) * vol, axis=0)
    M[cfg.regime_shift_day:, :] += np.asarray(cfg.shift_log_jump)[None, :]
    rho, sig_v = 0.985, 0.015
    v = np.zeros((T, n_iss))
    v[0] = rng.normal(0, sig_v / np.sqrt(1 - rho**2), n_iss)   # start in the stationary law
    shocks = rng.normal(0, sig_v, (T, n_iss))
    for d in range(1, T):
        v[d] = rho * v[d - 1] + shocks[d]

    # --- trading activity (most bonds are illiquid) ---
    liq_score = 0.9 * (np.log(issue_size) - np.log(300.0)) + iss_liq[issuer_code] - 0.08 * rating
    p_trade = np.clip(1.0 / (1.0 + np.exp(-(-2.9 + liq_score))), 0.003, 0.6)
    traded = rng.random((T, n)) < p_trade[None, :]
    day, bond = np.nonzero(traded)                       # row-major -> sorted by day

    tenor = (maturity[bond] - dates[day]).astype(np.int64) / 365.0
    fair_log = (_static_log_spread(universe, tenor, iss_effect, bond_eff, bond)
                + M[day, BUCKET_OF_RATING[rating[bond]]] + v[day, issuer_code[bond]])
    sigma = 0.035 + 0.006 * rating[bond] + 0.03 * (issue_size[bond] < 100.0)
    sigma = sigma * np.where(day >= cfg.regime_shift_day, cfg.shift_vol_mult, 1.0)
    noise = sigma * rng.standard_t(6, size=day.size) / np.sqrt(1.5)
    outlier = rng.random(day.size) < cfg.fat_finger_prob
    noise += np.where(outlier, rng.choice([-1.0, 1.0], day.size) * rng.uniform(0.7, 1.4, day.size), 0.0)
    tape = TradeTape(
        day=day.astype(np.int64), bond=bond.astype(np.int64),
        spread_bps=np.exp(fair_log + noise), fair_spread_bps=np.exp(fair_log), is_outlier=outlier,
    )
    return SimulatedMarket(universe, tape, dates, curves, holdout, cfg)
