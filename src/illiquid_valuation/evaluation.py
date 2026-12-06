"""Statistical validation: point accuracy, calibration, conditional coverage, baselines."""

from __future__ import annotations

import math

import numpy as np

from .conformal import AdaptiveAlpha, MondrianCalibrator, OnlineConformal, conformal_quantile
from .conventions import build_cashflow_grid, dirty_price
from .datasets import LabeledSet
from .engine import BatchValuation, ValuationEngine
from .features import COL
from .instruments import Universe


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def point_metrics(pred_bps: np.ndarray, obs_bps: np.ndarray, fair_bps: np.ndarray | None = None) -> dict:
    err = pred_bps - obs_bps
    out = {
        "n": int(err.size),
        "mae_bps": float(np.mean(np.abs(err))),
        "median_ae_bps": float(np.median(np.abs(err))),
        "rmse_bps": float(np.sqrt(np.mean(err ** 2))),
        "mape_pct": float(100 * np.mean(np.abs(err) / obs_bps)),
        "bias_bps": float(np.mean(err)),
    }
    if fair_bps is not None and np.all(np.isfinite(fair_bps)):
        out["mae_vs_latent_fair_bps"] = float(np.mean(np.abs(pred_bps - fair_bps)))
    return out


def observed_dirty(bv: BatchValuation, ls: LabeledSet, universe: Universe, dates: np.ndarray) -> np.ndarray:
    b = universe.batch(ls.bond)
    grid = build_cashflow_grid(dates[ls.day], b.maturity, b.coupon, b.freq)
    return dirty_price(grid, bv.frame.benchmark_yield + np.exp(ls.log_spread) / 1e4)


def interval_metrics(bv: BatchValuation, obs_bps: np.ndarray) -> list[dict]:
    rows = []
    for j, level in enumerate(bv.levels):
        lo, hi = bv.spread_lo[:, j], bv.spread_hi[:, j]
        cov = (obs_bps >= lo) & (obs_bps <= hi)
        k, n = int(cov.sum()), int(cov.size)
        a = 1 - level
        winkler = (hi - lo) + (2 / a) * np.maximum(lo - obs_bps, 0) + (2 / a) * np.maximum(obs_bps - hi, 0)
        ci = wilson(k, n)
        rows.append({
            "level": float(level), "coverage": k / n if n else math.nan, "wilson_95": ci,
            "nominal_in_ci": bool(ci[0] <= level <= ci[1]) if n else False,
            "mean_width_bps": float(np.mean(hi - lo)), "median_width_bps": float(np.median(hi - lo)),
            "mean_price_width": float(np.mean(bv.clean_hi[:, j] - bv.clean_lo[:, j])),
            "winkler_bps": float(np.mean(winkler)),
        })
    return rows


def coverage_by(labels: np.ndarray, covered: np.ndarray, width: np.ndarray) -> dict[str, dict]:
    out = {}
    for g in sorted(set(labels.tolist())):
        m = labels == g
        k, n = int(covered[m].sum()), int(m.sum())
        out[str(g)] = {"n": n, "coverage": k / n, "wilson_95": wilson(k, n), "mean_width_bps": float(width[m].mean())}
    return out


def calibration_curve(engine: ValuationEngine, ls: LabeledSet, issuer: np.ndarray,
                      grid=np.round(np.r_[np.arange(0.05, 0.951, 0.05), 0.975, 0.99], 3)) -> list[dict]:
    _, z_lo, z_hi, *_ = engine.predict_z(ls.frame, issuer, np.asarray(grid))
    z = ls.z[:, None]
    cov = ((z >= z_lo) & (z <= z_hi)).mean(axis=0)
    return [{"nominal": float(g), "empirical": float(c)} for g, c in zip(grid, cov)]


def homoscedastic_baseline(engine: ValuationEngine, cal: LabeledSet, test: LabeledSet, level: float,
                           labels: np.ndarray) -> dict:
    """Plain split conformal on |residual| (one global width): shows why Mondrian+CQR matters."""
    q = conformal_quantile(np.sort(np.abs(cal.z - engine.model.predict(cal.frame.X)[0])), 1 - level)
    mid = engine.model.predict(test.frame.X)[0]
    a = test.frame.anchor_log
    lo, hi = np.exp(a + mid - q), np.exp(a + mid + q)
    s = np.exp(test.log_spread)
    cov = (s >= lo) & (s <= hi)
    return {"level": level, "coverage": float(cov.mean()), "mean_width_bps": float(np.mean(hi - lo)),
            "by_group": coverage_by(labels, cov, hi - lo)}


def block_bootstrap_diff(err_a: np.ndarray, err_b: np.ndarray, blocks: np.ndarray, reps: int = 1000,
                         seed: int = 0) -> dict:
    """Day-block bootstrap CI for mean(|err_a|) - mean(|err_b|) (cross-sectional dependence safe)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(blocks, return_inverse=True)
    da = np.bincount(inv, np.abs(err_a))
    db = np.bincount(inv, np.abs(err_b))
    cnt = np.bincount(inv)
    draws = rng.integers(0, uniq.size, (reps, uniq.size))
    diffs = (da[draws].sum(1) - db[draws].sum(1)) / cnt[draws].sum(1)
    point = float((np.abs(err_a).sum() - np.abs(err_b).sum()) / err_a.size)
    return {"diff_mae_bps": point, "ci95": (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)))}


def baselines(ls: LabeledSet) -> dict[str, np.ndarray]:
    """Industry heuristics, all point-in-time and anchor-aware (i.e. deliberately strong)."""
    a = ls.frame.anchor_log
    X = ls.frame.X
    own = X[:, COL["own_z"]]
    iss = X[:, COL["issuer_z"]]
    matrix = np.exp(a)
    carry = np.exp(a + np.where(np.isfinite(own), own, 0.0))
    peer = np.exp(a + np.where(np.isfinite(own), own, np.where(np.isfinite(iss), iss, 0.0)))
    return {"matrix_rating_tenor": matrix, "last_trade_market_adjusted": carry,
            "last_trade_then_issuer_peer": peer}


def online_backtest(engine: ValuationEngine, test: LabeledSet, issuer: np.ndarray, cal: LabeledSet,
                    cal_issuer: np.ndarray, levels: np.ndarray, window_days: int, gamma: float) -> dict:
    """Day-by-day replay: value with yesterday's calibration, then ingest today's prints."""
    online = OnlineConformal(MondrianCalibrator(engine.calibrator.min_group_size), window_days,
                             AdaptiveAlpha(1 - levels, gamma))
    cal_scores = engine.scores(cal.frame, cal.z)
    online.seed(cal.day, cal_scores, engine.keys(cal.frame, cal_issuer))
    online.calibrator.fit(cal_scores, engine.keys(cal.frame, cal_issuer))
    covered = np.zeros((len(test), levels.size), dtype=bool)
    width = np.zeros((len(test), levels.size))
    alpha_path = []
    for day in np.unique(test.day):
        rows = np.flatnonzero(test.day == day)
        frame = test.frame.take(rows)
        _, z_lo, z_hi, *_ = engine.predict_z(frame, issuer[rows], levels, alphas=online.aci.current(),
                                             calibrator=online.calibrator)
        z = test.z[rows][:, None]
        cov = (z >= z_lo) & (z <= z_hi)
        covered[rows] = cov
        a = frame.anchor_log[:, None]
        lo_c, hi_c = np.log(engine.cfg.calib.spread_floor_bps), np.log(engine.cfg.calib.spread_cap_bps)
        width[rows] = np.exp(np.clip(a + z_hi, lo_c, hi_c)) - np.exp(np.clip(a + z_lo, lo_c, hi_c))
        alpha_path.append({"day": int(day), "alpha": online.aci.current().tolist()})
        online.observe(int(day), engine.scores(frame, test.z[rows]), engine.keys(frame, issuer[rows]), ~cov)
    return {"covered": covered, "width": width, "alpha_path": alpha_path}
