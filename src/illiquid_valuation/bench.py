"""Latency / throughput benchmarks (wall-clock, ``time.perf_counter_ns``).

* single:   end-to-end request path (JSON-shaped dict -> pydantic validation -> features ->
            3 GBDT predictions -> conformal bands -> pricing -> response model), warm snapshot.
* snapshot: cost of building a point-in-time market snapshot (cache miss path).
* batch:    vectorised ``value_batch`` throughput for increasing batch sizes.
* dynamic:  bursty workload -- heavy-tailed batch sizes over random as-of dates, cold cache.
"""

from __future__ import annotations

import time

import numpy as np

from .config import BenchConfig
from .domain import ValuationRequest
from .engine import SnapshotCache, ValuationEngine
from .market import MarketDataStore


def _pct(ns: list[int] | np.ndarray) -> dict:
    a = np.asarray(ns, dtype=np.float64) / 1e6
    return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "max_ms": float(a.max())}


def run_benchmarks(engine: ValuationEngine, store: MarketDataStore, days: np.ndarray, cfg: BenchConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    u = store.universe
    alive_day = int(days[-1])
    payloads = []
    for _ in range(cfg.single_requests):
        i = int(rng.integers(0, len(u)))
        payloads.append({"bond": u.terms(i).model_dump(mode="json"),
                         "valuation_date": str(store.dates[alive_day])})

    cache = SnapshotCache()
    engine.value_requests([ValuationRequest.model_validate(payloads[0])], store, cache)  # warm-up
    single = []
    for p in payloads:
        t0 = time.perf_counter_ns()
        req = ValuationRequest.model_validate(p)
        engine.value_requests([req], store, cache)
        single.append(time.perf_counter_ns() - t0)
    single_stats = _pct(single)
    single_stats["throughput_rps"] = float(1e9 / np.mean(single))

    snap_ns = []
    for d in rng.choice(days, size=min(60, days.size), replace=True):
        t0 = time.perf_counter_ns()
        store.snapshot(int(d))
        snap_ns.append(time.perf_counter_ns() - t0)

    snap = store.snapshot(alive_day)
    batch_rows = []
    for size in cfg.batch_sizes:
        ns = []
        for _ in range(max(cfg.batch_repeats, min(50, 1000 // size))):
            b = u.batch(rng.integers(0, len(u), size))
            t0 = time.perf_counter_ns()
            engine.value_batch(snap, b)
            ns.append(time.perf_counter_ns() - t0)
        st = _pct(ns)
        st["batch_size"] = int(size)
        st["instruments_per_s"] = float(size * 1e9 / np.median(ns))
        st["us_per_instrument"] = float(np.median(ns) / 1e3 / size)
        batch_rows.append(st)

    sizes = np.clip(np.round(np.exp(rng.normal(np.log(20), 1.2, cfg.dynamic_requests))), 1, 2000).astype(int)
    dyn_ns, total = [], 0
    t_all = time.perf_counter_ns()
    for size in sizes:
        d = int(rng.choice(days))
        t0 = time.perf_counter_ns()
        engine.value_batch(store.snapshot(d), u.batch(rng.integers(0, len(u), size)))
        dyn_ns.append(time.perf_counter_ns() - t0)
        total += int(size)
    elapsed = (time.perf_counter_ns() - t_all) / 1e9
    dyn = _pct(dyn_ns)
    dyn.update({"total_instruments": total, "instruments_per_s": total / elapsed,
                "batch_size_p50": float(np.median(sizes)), "batch_size_max": int(sizes.max())})
    return {"single_request": single_stats, "snapshot_build": _pct(snap_ns), "batch": batch_rows,
            "dynamic_workload": dyn}
