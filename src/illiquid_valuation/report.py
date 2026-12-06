"""Human-readable outputs: Markdown benchmark report + self-contained HTML dashboard (inline SVG)."""

from __future__ import annotations

import html
from pathlib import Path


def _f(x, nd=3) -> str:
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(_f(c) if isinstance(c, float) else str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _interval_rows(ivs: list[dict]) -> list[list]:
    return [[f"{r['level']:.0%}", r["coverage"], f"[{r['wilson_95'][0]:.3f}, {r['wilson_95'][1]:.3f}]",
             r["mean_width_bps"], r["mean_price_width"], r["winkler_bps"]] for r in ivs]


def markdown(rep: dict) -> str:
    oos, st, inv, tm = rep["out_of_sample"], rep["stress"], rep["invariants"], rep["timings"]
    env = rep["environment"]
    p = oos["point"]
    lines = [
        "# Benchmark report -- illiquid bond valuation & uncertainty calibration", "",
        f"Environment: Python {env['python']} | {env['platform']} | {env['cpu_count']} logical CPUs | "
        f"numpy {env['numpy']} | scikit-learn {env['scikit_learn']}", "",
        f"Data: {rep['data']['bonds']} bonds / {rep['data']['issuers']} issuers / {rep['data']['prints']} prints; "
        f"median prints per bond over the whole history: {rep['data']['median_trade_days_per_bond']:.0f}; "
        f"test rows: {rep['test_rows']}", "",
        f"Runtime: total {tm['total_s']:.1f}s (budget 180s) -- simulate {tm['simulate_s']:.1f}s, features "
        f"{tm['features_s']:.1f}s, fit+calibrate {tm['fit_calibrate_s']:.1f}s, bench {tm.get('bench_s', 0):.1f}s", "",
        "## Invariants", "",
        f"**Total violations: {inv['total']}** across {inv['rows_audited']} audited valuations; adversarial "
        f"payloads rejected {inv['adversarial_payloads']['rejected']}/{inv['adversarial_payloads']['cases']}.", "",
        _table(["invariant", "violations"], [[k, v] for k, v in inv["violations"].items()]), "",
        "## Point accuracy (out-of-sample, temporal + unseen issuers)", "",
        _table(["model", "MAE bps", "median AE bps", "RMSE bps", "MAPE %", "model-minus-baseline MAE [95% day-block CI]"],
               [["**GBDT on anchor-relative z (this)**", p["mae_bps"], p["median_ae_bps"], p["rmse_bps"], p["mape_pct"], "--"]]
               + [[k, v["mae_bps"], v["median_ae_bps"], v["rmse_bps"], v["mape_pct"],
                   f"{v['model_minus_baseline']['diff_mae_bps']:.1f} [{v['model_minus_baseline']['ci95'][0]:.1f}, "
                   f"{v['model_minus_baseline']['ci95'][1]:.1f}]"] for k, v in oos["baselines"].items()]),
        "", f"MAE vs latent fair spread (noise-free truth): {p.get('mae_vs_latent_fair_bps', float('nan')):.1f} bps; "
        f"price MAE {oos['price_mae_per_100']:.3f} per 100 face (= {oos['price_mae_bps_equivalent']:.1f} bp of yield via DV01).", "",
        "## Interval calibration -- static split conformal (frozen at end of calibration window)", "",
        "All test rows:", "",
        _table(["level", "coverage", "Wilson 95% CI", "mean width bps", "mean price width", "Winkler bps"],
               _interval_rows(oos["intervals"])), "",
        "Pre regime shift (exchangeable regime):", "",
        _table(["level", "coverage", "Wilson 95% CI", "mean width bps", "mean price width", "Winkler bps"],
               _interval_rows(oos["pre_shift_intervals"])), "",
        "Exchangeable control (calibrate on even days, test on odd days of the calibration window):", "",
        _table(["level", "coverage", "Wilson 95% CI", "n"],
               [[f"{r['level']:.0%}", r["coverage"], f"[{r['wilson_95'][0]:.3f}, {r['wilson_95'][1]:.3f}]", r["n"]]
                for r in oos["exchangeable_control"]]), "",
        "## Online operation -- rolling recalibration + Adaptive Conformal Inference", "",
        _table(["level", "static all", "static post-shift", "online all", "online pre", "online post", "online width bps"],
               [[f"{r['level']:.0%}", r["static_coverage"], r["static_post_shift"], r["coverage"], r["pre_shift"],
                 r["post_shift"], r["mean_width_bps"]] for r in oos["online_aci"]["levels"]]), "",
        "## Conditional coverage at 90% (static)", "",
    ]
    for gname, g in oos["coverage_90_by_group"].items():
        if gname == "mondrian_node":
            continue
        lines += [f"**{gname}**", "", _table(["group", "n", "coverage", "Wilson 95% CI", "mean width bps"],
                  [[k, v["n"], v["coverage"], f"[{v['wilson_95'][0]:.3f}, {v['wilson_95'][1]:.3f}]",
                    v["mean_width_bps"]] for k, v in g.items()]), ""]
    hb = oos["homoscedastic_split_conformal_90"]
    lines += ["**Mondrian studentised CQR vs homoscedastic split conformal, 90%, per cell**", "",
              _table(["cell", "n", "Mondrian-CQR cov", "Mondrian width", "homoscedastic cov", "homoscedastic width"],
                     [[k, v["n"], v["coverage"], v["mean_width_bps"], hb["by_group"][k]["coverage"],
                       hb["by_group"][k]["mean_width_bps"]] for k, v in oos["mondrian_cqr_90_by_cell"].items()]), "",
              "## Stress scenarios (static calibration)", "",
              _table(["scenario", "MAE bps", "50% cov", "90% cov", "95% cov", "99% cov", "90% width bps", "violations"],
                     [[k, v["point"]["mae_bps"]] + [_cov(v, lv) for lv in (0.5, 0.9, 0.95, 0.99)]
                      + [_width(v, 0.9), sum(v["invariant_violations"].values())] for k, v in st.items()]), ""]
    if "benchmarks" in rep:
        b = rep["benchmarks"]
        s = b["single_request"]
        lines += ["## Latency & throughput", "",
                  _table(["path", "n", "p50 ms", "p95 ms", "p99 ms", "max ms", "throughput"],
                         [["single request (validate->features->GBDT->conformal->price)", s["n"], s["p50_ms"], s["p95_ms"],
                           s["p99_ms"], s["max_ms"], f"{s['throughput_rps']:.0f} req/s"],
                          ["snapshot build (cache miss)", b["snapshot_build"]["n"], b["snapshot_build"]["p50_ms"],
                           b["snapshot_build"]["p95_ms"], b["snapshot_build"]["p99_ms"], b["snapshot_build"]["max_ms"], "--"],
                          ["dynamic bursty workload (per batch)", b["dynamic_workload"]["n"], b["dynamic_workload"]["p50_ms"],
                           b["dynamic_workload"]["p95_ms"], b["dynamic_workload"]["p99_ms"], b["dynamic_workload"]["max_ms"],
                           f"{b['dynamic_workload']['instruments_per_s']:.0f} instr/s"]]), "",
                  _table(["batch size", "p50 ms", "p99 ms", "us / instrument", "instruments / s"],
                         [[r["batch_size"], r["p50_ms"], r["p99_ms"], r["us_per_instrument"], f"{r['instruments_per_s']:.0f}"]
                          for r in b["batch"]]), ""]
    return "\n".join(lines)


def _cov(v: dict, level: float):
    for r in v["intervals"]:
        if abs(r["level"] - level) < 1e-9:
            return r["coverage"]
    return "--"


def _width(v: dict, level: float):
    for r in v["intervals"]:
        if abs(r["level"] - level) < 1e-9:
            return r["mean_width_bps"]
    return "--"


def _online90(oos: dict) -> float:
    return next(r["coverage"] for r in oos["online_aci"]["levels"] if abs(r["level"] - 0.9) < 1e-9)


def _svg_calibration(curves: dict[str, list[dict]]) -> str:
    W, H, P = 420, 420, 45
    sx = lambda v: P + v * (W - 2 * P)  # noqa: E731
    sy = lambda v: H - P - v * (H - 2 * P)  # noqa: E731
    colors = ["#2563eb", "#dc2626", "#059669"]
    parts = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="calibration curve">',
             f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" stroke="#9ca3af" stroke-dasharray="4"/>',
             f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(0)}" stroke="#374151"/>',
             f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(0)}" y2="{sy(1)}" stroke="#374151"/>']
    for t in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<text x="{sx(t)}" y="{sy(0) + 16}" font-size="11" text-anchor="middle">{t:.2f}</text>')
        parts.append(f'<text x="{sx(0) - 8}" y="{sy(t) + 4}" font-size="11" text-anchor="end">{t:.2f}</text>')
    parts.append(f'<text x="{W / 2}" y="{H - 8}" font-size="12" text-anchor="middle">nominal coverage</text>')
    parts.append(f'<text x="12" y="{H / 2}" font-size="12" text-anchor="middle" transform="rotate(-90 12 {H / 2})">empirical coverage</text>')
    for k, (name, pts) in enumerate(curves.items()):
        path = " ".join(f"{'M' if i == 0 else 'L'}{sx(p['nominal']):.1f},{sy(p['empirical']):.1f}" for i, p in enumerate(pts))
        parts.append(f'<path d="{path}" fill="none" stroke="{colors[k]}" stroke-width="2"/>')
        parts += [f'<circle cx="{sx(p["nominal"]):.1f}" cy="{sy(p["empirical"]):.1f}" r="2.5" fill="{colors[k]}"/>' for p in pts]
        parts.append(f'<text x="{sx(0.05)}" y="{sy(0.95) + 16 * k}" font-size="12" fill="{colors[k]}">{html.escape(name)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_bars(groups: dict[str, dict], target: float) -> str:
    items = list(groups.items())
    W, rowh, P = 560, 22, 210
    H = rowh * len(items) + 40
    sx = lambda v: P + v * (W - P - 20)  # noqa: E731
    parts = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="coverage by group">']
    for i, (name, g) in enumerate(items):
        y = 10 + i * rowh
        lo, hi = g["wilson_95"]
        parts.append(f'<text x="{P - 8}" y="{y + 14}" font-size="11" text-anchor="end">{html.escape(name)} (n={g["n"]})</text>')
        parts.append(f'<rect x="{sx(0)}" y="{y + 4}" width="{sx(g["coverage"]) - sx(0):.1f}" height="12" fill="#93c5fd"/>')
        parts.append(f'<line x1="{sx(lo):.1f}" y1="{y + 10}" x2="{sx(hi):.1f}" y2="{y + 10}" stroke="#1e3a8a" stroke-width="2"/>')
    parts.append(f'<line x1="{sx(target)}" y1="5" x2="{sx(target)}" y2="{H - 25}" stroke="#dc2626" stroke-dasharray="4"/>')
    for t in (0, 0.5, 0.9, 1):
        parts.append(f'<text x="{sx(t)}" y="{H - 8}" font-size="11" text-anchor="middle">{t:.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def dashboard(rep: dict, md: str) -> str:
    oos = rep["out_of_sample"]
    curves = {"pre-shift (static)": oos["calibration_curve"], "post-shift (static)": oos["calibration_curve_post_shift"]}
    cells = oos["mondrian_cqr_90_by_cell"]
    roles = oos["coverage_90_by_group"]["issuer_role"]
    body = html.escape(md)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Illiquid valuation -- diagnostics</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#111827;max-width:1100px}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px}} .row{{display:flex;gap:32px;flex-wrap:wrap}}
pre{{background:#f9fafb;border:1px solid #e5e7eb;padding:12px;overflow:auto;font-size:12px}}
.kpi{{display:inline-block;border:1px solid #e5e7eb;border-radius:8px;padding:10px 16px;margin:4px}}
.kpi b{{display:block;font-size:20px}}</style></head><body>
<h1>Illiquid bond valuation -- calibration diagnostics</h1>
<div>
<span class="kpi">MAE<b>{oos['point']['mae_bps']:.1f} bps</b></span>
<span class="kpi">90% coverage (static)<b>{_cov(oos, 0.9):.3f}</b></span>
<span class="kpi">90% coverage (online ACI)<b>{_online90(oos):.3f}</b></span>
<span class="kpi">Invariant violations<b>{rep['invariants']['total']}</b></span>
<span class="kpi">p99 latency<b>{rep.get('benchmarks', {}).get('single_request', {}).get('p99_ms', float('nan')):.2f} ms</b></span>
</div>
<div class="row"><div><h2>Reliability diagram</h2>{_svg_calibration(curves)}</div>
<div><h2>90% coverage by Mondrian cell (static, with Wilson 95% CI)</h2>{_svg_bars(cells, 0.9)}
<h2>90% coverage by issuer role</h2>{_svg_bars(roles, 0.9)}</div></div>
<h2>Full report</h2><pre>{body}</pre></body></html>"""


def write_reports(rep: dict, out_dir: Path) -> None:
    md = markdown(rep)
    (out_dir / "REPORT.md").write_text(md, encoding="utf-8")
    (out_dir / "dashboard.html").write_text(dashboard(rep, md), encoding="utf-8")
