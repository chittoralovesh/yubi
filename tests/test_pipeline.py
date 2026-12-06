"""End-to-end smoke test of the full routine (reduced config): reports, invariants, calibration."""

from __future__ import annotations

import json

from illiquid_valuation.config import PipelineConfig
from illiquid_valuation.pipeline import run


def test_end_to_end_small(tmp_path):
    rep = run(PipelineConfig.small(), tmp_path, bench=True, log=lambda *_: None)
    assert rep["invariants"]["total"] == 0
    assert rep["invariants"]["adversarial_payloads"]["rejected"] == rep["invariants"]["adversarial_payloads"]["cases"]
    for name in ("report.json", "REPORT.md", "dashboard.html"):
        assert (tmp_path / name).stat().st_size > 0
    data = json.loads((tmp_path / "report.json").read_text())
    oos = data["out_of_sample"]
    # model must beat the naive rating/tenor matrix
    assert oos["point"]["mae_bps"] < oos["baselines"]["matrix_rating_tenor"]["mae_bps"]
    # online (rolling + ACI) coverage at 90% close to nominal even through the regime shift
    online90 = next(r for r in oos["online_aci"]["levels"] if abs(r["level"] - 0.9) < 1e-9)
    assert abs(online90["coverage"] - 0.9) < 0.05
    b = data["benchmarks"]["single_request"]
    assert b["p50_ms"] > 0 and b["p99_ms"] >= b["p50_ms"]
