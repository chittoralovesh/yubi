"""Command-line entry point: ``python -m illiquid_valuation {run,serve}``."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import PipelineConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="illiquid_valuation", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="simulate -> train -> calibrate -> evaluate -> stress -> audit -> bench")
    run_p.add_argument("--out", type=Path, default=Path("artifacts"))
    run_p.add_argument("--no-bench", action="store_true", help="skip latency benchmarks")
    run_p.add_argument("--small", action="store_true", help="fast reduced configuration")
    bench_p = sub.add_parser("bench", help="train, then run latency/throughput benchmarks only")
    bench_p.add_argument("--small", action="store_true")
    srv = sub.add_parser("serve", help="train, then serve the REST API")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--small", action="store_true")
    args = parser.parse_args(argv)
    cfg = PipelineConfig.small() if args.small else PipelineConfig()

    if args.cmd == "run":
        from .pipeline import run

        report = run(cfg, args.out, bench=not args.no_bench)
        ok = report["invariants"]["total"] == 0 and report["timings"]["within_budget"]
        return 0 if ok else 1

    if args.cmd == "bench":
        import json

        import numpy as np

        from .bench import run_benchmarks
        from .pipeline import build_system

        sysm = build_system(cfg)
        days = np.arange(cfg.sim.cal_end, cfg.sim.n_days)
        print(json.dumps(run_benchmarks(sysm.engine, sysm.store, days, cfg.bench), indent=2))
        return 0

    import uvicorn

    from .api import create_app
    from .pipeline import build_system

    app = create_app(build_system(cfg))
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level=os.environ.get("LOG_LEVEL", "info"))
    return 0
