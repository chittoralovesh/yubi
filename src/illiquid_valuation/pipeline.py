"""End-to-end orchestration: simulate -> fit -> calibrate -> out-of-sample + stress -> audit -> bench."""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .anchor import StructuralPrior
from .bench import run_benchmarks
from .config import PipelineConfig
from .conformal import MondrianCalibrator
from .datasets import SCENARIOS, LabeledSet, build_labeled
from .domain import BUCKET_NAMES, TIER_NAMES, ValuationRequest
from .engine import BatchValuation, ValuationEngine
from .evaluation import (
    baselines,
    block_bootstrap_diff,
    calibration_curve,
    coverage_by,
    homoscedastic_baseline,
    interval_metrics,
    observed_dirty,
    online_backtest,
    point_metrics,
    wilson,
)
from .invariants import audit, rating_monotonicity_violations
from .market import MarketDataStore
from .synthetic import SimulatedMarket, TradeTape, simulate_market


@dataclass
class TrainedSystem:
    cfg: PipelineConfig
    market: SimulatedMarket
    store: MarketDataStore
    engine: ValuationEngine
    train: LabeledSet
    cal: LabeledSet
    issuer_role: np.ndarray      # per issuer: 0 train, 1 calibration-only, 2 holdout (test-only)
    timings: dict


def issuer_roles(market: SimulatedMarket, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    role = np.where(market.holdout_issuer, 2, 0)
    candidates = np.flatnonzero(role == 0)
    n_cal = max(1, int(round(frac * candidates.size)))
    role[rng.choice(candidates, n_cal, replace=False)] = 1
    return role


def build_system(cfg: PipelineConfig, log: Callable[[str], None] = print) -> TrainedSystem:
    timings: dict[str, float] = {}
    t = time.perf_counter()
    market = simulate_market(cfg.sim)
    u, tape, sim = market.universe, market.tape, cfg.sim
    role = issuer_roles(market, cfg.calib.calibration_issuer_frac, cfg.sim.seed + 1)
    timings["simulate_s"] = time.perf_counter() - t
    log(f"[1/5] simulated {len(u)} bonds, {u.issuer_ids.size} issuers, {len(tape)} prints over {sim.n_days} days")

    t = time.perf_counter()
    fit_rows = (tape.day >= sim.warmup_days) & (tape.day < sim.train_end) & (role[u.issuer_code[tape.bond]] == 0)
    tenor = (u.maturity[tape.bond] - market.dates[tape.day]).astype(np.int64) / 365.0
    prior = StructuralPrior.fit(u.rating[tape.bond][fit_rows], tenor[fit_rows], np.log(tape.spread_bps[fit_rows]),
                                tape.day[fit_rows], sim.n_days, cfg.market.min_factor_trades)
    store = MarketDataStore(u, tape, market.dates, market.curves, prior, cfg.market)
    train = build_labeled(store, range(sim.warmup_days, sim.train_end), eligible_issuer=role == 0,
                          cfg=cfg.data, augment=True)
    cal = build_labeled(store, range(sim.train_end, sim.cal_end), eligible_issuer=role <= 1,
                        cfg=cfg.data, augment=True)
    timings["features_s"] = time.perf_counter() - t
    log(f"[2/5] built {len(train)} training / {len(cal)} calibration rows (cross-fitted, augmented)")

    t = time.perf_counter()
    engine = ValuationEngine.train(cfg, prior, train.frame, train.z, np.flatnonzero(role == 0),
                                   cal.frame, cal.z, u.issuer_code[cal.bond])
    timings["fit_calibrate_s"] = time.perf_counter() - t
    log(f"[3/5] fitted median/quantile GBDTs + Mondrian conformal ({len(engine.calibrator.group_sizes())} nodes)")
    return TrainedSystem(cfg, market, store, engine, train, cal, role, timings)


def _covered(bv: BatchValuation, obs: np.ndarray, j: int) -> np.ndarray:
    return (obs >= bv.spread_lo[:, j]) & (obs <= bv.spread_hi[:, j])


def _scenario_block(sysm: TrainedSystem, ls: LabeledSet, store: MarketDataStore | None = None) -> tuple[dict, BatchValuation]:
    u, dates, eng = sysm.market.universe, sysm.market.dates, sysm.engine
    bv = eng.value_frame(ls.frame, u.batch(ls.bond), dates[ls.day])
    obs = np.exp(ls.log_spread)
    return {
        "point": point_metrics(bv.spread_mid, obs, np.exp(ls.fair_log)),
        "intervals": interval_metrics(bv, obs),
        "invariant_violations": audit(bv, sysm.cfg.calib),
    }, bv


def _adversarial_payload_check(sysm: TrainedSystem) -> dict:
    """Malformed / hostile payloads must be rejected at the boundary (counted, not raised)."""
    good = sysm.market.universe.terms(0).model_dump(mode="json")
    vdate = str(sysm.market.dates[-1])
    cases = {
        "nan_coupon": {**good, "coupon_rate": float("nan")},
        "inf_size": {**good, "issue_size_cr": float("inf")},
        "negative_coupon": {**good, "coupon_rate": -0.01},
        "absurd_coupon": {**good, "coupon_rate": 5.0},
        "maturity_before_issue": {**good, "maturity_date": good["issue_date"]},
        "unknown_rating": {**good, "rating": "D-"},
        "unknown_sector": {**good, "sector": "CRYPTO"},
        "extra_field": {**good, "price_override": 101.0},
        "injection_isin": {**good, "isin": "'; DROP TABLE bonds;--"},
        "zero_size": {**good, "issue_size_cr": 0},
        "bad_frequency": {**good, "coupon_frequency": 3},
        "tenor_over_50y": {**good, "maturity_date": "2099-01-01", "issue_date": "2025-01-01"},
    }
    rejected = 0
    for payload in cases.values():
        try:
            ValuationRequest.model_validate({"bond": payload, "valuation_date": vdate})
        except ValueError:
            rejected += 1
    return {"cases": len(cases), "rejected": rejected}


def evaluate(sysm: TrainedSystem, log: Callable[[str], None] = print) -> dict:
    cfg, store, eng, m = sysm.cfg, sysm.store, sysm.engine, sysm.market
    u, sim = m.universe, cfg.sim
    test_days = range(sim.cal_end, sim.n_days)
    t = time.perf_counter()
    test = build_labeled(store, test_days, eligible_issuer=None, cfg=cfg.data, augment=False)
    issuer = u.issuer_code[test.bond]
    base, bv = _scenario_block(sysm, test)
    obs = np.exp(test.log_spread)
    j90 = int(np.argmin(np.abs(bv.levels - 0.90)))
    cov90 = _covered(bv, obs, j90)
    w90 = bv.spread_hi[:, j90] - bv.spread_lo[:, j90]
    role_names = np.array(["TRAIN_ISSUER", "CALIBRATION_ONLY_ISSUER", "UNSEEN_HOLDOUT_ISSUER"])
    regime = np.where(test.day >= sim.regime_shift_day, "POST_SHIFT", "PRE_SHIFT")
    groups = {
        "regime": coverage_by(regime, cov90, w90),
        "issuer_role": coverage_by(role_names[sysm.issuer_role[issuer]], cov90, w90),
        "evidence_tier": coverage_by(np.array(TIER_NAMES)[test.frame.tier], cov90, w90),
        "rating_bucket": coverage_by(np.array(BUCKET_NAMES)[test.frame.bucket], cov90, w90),
        "mondrian_node": coverage_by(bv.group_name.astype(str), cov90, w90),
    }
    pre = regime == "PRE_SHIFT"
    base["pre_shift_intervals"] = interval_metrics(_subset(bv, pre), obs[pre])
    base["post_shift_intervals"] = interval_metrics(_subset(bv, ~pre), obs[~pre])
    base["coverage_90_by_group"] = groups

    price_obs = observed_dirty(bv, test, u, m.dates)
    base["price_mae_per_100"] = float(np.mean(np.abs(bv.dirty - price_obs)))
    base["price_mae_bps_equivalent"] = float(np.mean(np.abs(bv.dirty - price_obs) / bv.dv01))

    bl = {}
    for name, pred in baselines(test).items():
        bl[name] = point_metrics(pred, obs)
        bl[name]["model_minus_baseline"] = block_bootstrap_diff(bv.spread_mid - obs, pred - obs, test.day)
    base["baselines"] = bl
    base["calibration_curve"] = calibration_curve(eng, test.take(pre), issuer[pre])
    base["calibration_curve_post_shift"] = calibration_curve(eng, test.take(~pre), issuer[~pre])
    labels = np.array([f"{BUCKET_NAMES[b]}/{TIER_NAMES[t]}" for b, t in zip(test.frame.bucket, test.frame.tier)])
    base["homoscedastic_split_conformal_90"] = homoscedastic_baseline(eng, sysm.cal, test, 0.90, labels)
    base["mondrian_cqr_90_by_cell"] = coverage_by(labels, cov90, w90)
    log(f"[4/5] out-of-sample: {len(test)} rows, MAE {base['point']['mae_bps']:.1f} bps, "
        f"90% coverage {base['intervals'][j90]['coverage']:.3f}")

    # --- exchangeable control: even/odd-day split of the calibration window ---
    base["exchangeable_control"] = exchangeable_control(sysm, bv.levels)

    # --- online operation: rolling recalibration + adaptive conformal inference ---
    cal_issuer = u.issuer_code[sysm.cal.bond]
    on = online_backtest(eng, test, issuer, sysm.cal, cal_issuer, bv.levels, cfg.calib.online_window_days,
                         cfg.calib.aci_gamma)
    online = []
    for j, lv in enumerate(bv.levels):
        c = on["covered"][:, j]
        online.append({"level": float(lv), "coverage": float(c.mean()), "pre_shift": float(c[pre].mean()),
                       "post_shift": float(c[~pre].mean()), "mean_width_bps": float(on["width"][:, j].mean()),
                       "static_coverage": base["intervals"][j]["coverage"],
                       "static_post_shift": float(_covered(bv, obs, j)[~pre].mean())})
    base["online_aci"] = {"levels": online,
                          "by_issuer_role_90": coverage_by(role_names[sysm.issuer_role[issuer]], on["covered"][:, j90], on["width"][:, j90])}

    # --- stress scenarios ---
    stress = {}
    for name, lag in (("missing_quotes", 0), ("stale_market", 5)):
        ls = build_labeled(store, test_days, eligible_issuer=None, cfg=cfg.data, augment=False, scenario=name, lag=lag)
        stress[name], _ = _scenario_block(sysm, ls)
    rng = np.random.default_rng(cfg.sim.seed + 99)
    tape = m.tape
    bad = rng.random(len(tape)) < 0.05
    shock = np.exp(np.where(bad, rng.choice([-1.0, 1.0], len(tape)) * rng.uniform(0.7, 1.4, len(tape)), 0.0))
    dirty_tape = TradeTape(tape.day, tape.bond, tape.spread_bps * shock, tape.fair_spread_bps, tape.is_outlier | bad)
    dirty_store = MarketDataStore(u, dirty_tape, m.dates, m.curves, eng.prior, cfg.market)
    ls = build_labeled(dirty_store, test_days, eligible_issuer=None, cfg=cfg.data, augment=False,
                       label_spread=tape.spread_bps)
    stress["fat_finger_feed_5pct"], _ = _scenario_block(sysm, ls)
    log("[5/5] stress: " + ", ".join(f"{k} MAE {v['point']['mae_bps']:.1f} bps / 90% cov "
                                       f"{v['intervals'][j90]['coverage']:.3f}" for k, v in stress.items()))

    viol = dict(base["invariant_violations"])
    for v in stress.values():
        for k, c in v["invariant_violations"].items():
            viol[k] = viol.get(k, 0) + c
    viol["rating_monotonicity"] = rating_monotonicity_violations(eng, test.frame)
    adv = _adversarial_payload_check(sysm)
    viol["adversarial_payload_accepted"] = adv["cases"] - adv["rejected"]
    return {
        "test_rows": len(test), "out_of_sample": base, "stress": stress,
        "invariants": {"violations": viol, "total": int(sum(viol.values())), "rows_audited":
                       len(test) * (1 + len(stress)), "adversarial_payloads": adv},
        "eval_s": time.perf_counter() - t,
    }


def exchangeable_control(sysm: TrainedSystem, levels: np.ndarray) -> list[dict]:
    """Calibrate on even days, test on odd days of the calibration window (approximately
    exchangeable): isolates the finite-sample guarantee from temporal drift."""
    eng, cal = sysm.engine, sysm.cal
    scores = eng.scores(cal.frame, cal.z)
    keys = eng.keys(cal.frame, sysm.market.universe.issuer_code[cal.bond])
    even = cal.day % 2 == 0
    mc = MondrianCalibrator(max(30, sysm.cfg.calib.min_group_size // 2)).fit(scores[even], keys[even])
    t, _, _ = mc.thresholds(keys[~even], 1 - levels)
    cov = scores[~even][:, None] <= t
    return [{"level": float(lv), "coverage": float(cov[:, j].mean()), "n": int(cov.shape[0]),
             "wilson_95": wilson(int(cov[:, j].sum()), int(cov.shape[0]))} for j, lv in enumerate(levels)]


def _subset(bv: BatchValuation, mask: np.ndarray) -> BatchValuation:
    fields = {}
    for k in bv.__dataclass_fields__:
        v = getattr(bv, k)
        if k == "levels":
            fields[k] = v
        elif k == "frame":
            fields[k] = v.take(np.flatnonzero(mask))
        elif k == "ood_flags":
            fields[k] = [f for f, keep in zip(v, mask) if keep]
        else:
            fields[k] = v[mask]
    return BatchValuation(**fields)


def environment() -> dict:
    import os

    import numpy
    import pydantic
    import scipy
    import sklearn

    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor() or "n/a", "cpu_count": os.cpu_count(),
            "numpy": numpy.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
            "pydantic": pydantic.__version__, "package": __version__}


def run(cfg: PipelineConfig, out_dir: Path, bench: bool = True, log: Callable[[str], None] = print) -> dict:
    from .report import write_reports

    t0 = time.perf_counter()
    sysm = build_system(cfg, log)
    report = {"config": asdict(cfg), "environment": environment(), "timings": sysm.timings}
    report["calibration_nodes"] = sysm.engine.calibrator.group_sizes()
    report["data"] = {
        "bonds": len(sysm.market.universe), "issuers": int(sysm.market.universe.issuer_ids.size),
        "prints": len(sysm.market.tape), "train_rows": len(sysm.train), "calibration_rows": len(sysm.cal),
        "train_rows_by_scenario": {s: int((sysm.train.scenario == i).sum()) for i, s in enumerate(SCENARIOS)},
        "median_trade_days_per_bond": float(np.median(np.bincount(sysm.market.tape.bond,
                                                                   minlength=len(sysm.market.universe)))),
    }
    report.update(evaluate(sysm, log))
    if bench:
        t = time.perf_counter()
        days = np.arange(cfg.sim.cal_end, cfg.sim.n_days)
        report["benchmarks"] = run_benchmarks(sysm.engine, sysm.store, days, cfg.bench)
        report["timings"]["bench_s"] = time.perf_counter() - t
        b = report["benchmarks"]["single_request"]
        log(f"bench: single request p50 {b['p50_ms']:.2f} ms / p95 {b['p95_ms']:.2f} / p99 {b['p99_ms']:.2f}")
    report["timings"]["total_s"] = time.perf_counter() - t0
    report["timings"]["within_budget"] = report["timings"]["total_s"] <= cfg.time_budget_s
    out_dir.mkdir(parents=True, exist_ok=True)
    write_reports(report, out_dir)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=_json_default))
    log(f"invariant violations: {report['invariants']['total']} | total {report['timings']['total_s']:.1f}s "
        f"| reports in {out_dir}")
    return report


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
