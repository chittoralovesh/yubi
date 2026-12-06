# Illiquid Bond Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge — Problem 2.** An inference engine that prices fixed-income
instruments that rarely (or never) trade, returning a point estimate **and** distribution-free
confidence bands (50/80/90/95/99%) in spread, yield and clean-price space. Every valuation
passes a runtime invariant audit.

## One-command run

```bash
make docker-run
```

That builds the pinned container and runs the full pipeline end to end with `--network none`:
simulate market → fit → calibrate → out-of-sample + stress evaluation → invariant audit →
latency benchmarks. Reports land in `./artifacts/`. It takes about 25–45 s of compute on a
laptop CPU (budget: 180 s). It needs no internet and no API keys at runtime.

Without Docker (Python 3.11):

```bash
pip install --require-hashes --no-deps -r requirements.lock
make run                        # or: PYTHONPATH=src python -m illiquid_valuation run --out artifacts
make test                       # 95 tests: unit, property-based, adversarial, invariant, end-to-end
```

| target | what it does |
|---|---|
| `make run` / `make run-small` | full pipeline / reduced config (~10 s) |
| `make test` / `make docker-test` | test-suite locally / inside the container |
| `make bench` | latency + throughput benchmarks only |
| `make serve` / `make docker-serve` | REST API on `:8000` (OpenAPI UI at `/docs`) |
| `make lock` | re-resolve `requirements.in` → hash-pinned `requirements.lock` |

The process exits non-zero if **any** invariant is violated or the time budget is exceeded.

## Outputs

* `artifacts/REPORT.md`: accuracy vs baselines, coverage tables with Wilson CIs, conditional
  coverage per Mondrian cell, online-vs-static calibration, stress scenarios, latency percentiles.
* `artifacts/dashboard.html`: self-contained diagnostic dashboard (reliability diagram,
  coverage-by-cell bars, KPIs). No JavaScript, no CDN.
* `artifacts/report.json`: every number, machine-readable.

## Architecture & execution flow

```
             ┌────────────────────────── offline (make run) ──────────────────────────┐
 synthetic   │  StructuralPrior.fit      MarketDataStore          build_labeled         │
 market  ───►│  (rating levels, tenor ─► (trade tape, daily   ─► (cross-fitted,       ─┐│
 (seeded)    │   slope, ridge LS)         robust factors,         point-in-time rows,   ││
             │                            per-bond history)       augmentation)         ││
             │                                                                          ▼│
             │  QuantileTriplet.fit (median + q10 + q90 GBDT, monotone) ─► CompiledForest │
             │  MondrianCalibrator.fit (studentised CQR scores per bucket×tier×novelty)   │
             │  evaluate: OOS, stress, OnlineConformal(ACI) replay, invariant audit, bench│
             └────────────────────────────────────────────────────────────────────────────┘

 request ─► pydantic validation ─► MarketSnapshot (as-of, LRU-cached) ─► build_features
        ─► z = median(x), d_lo, d_hi ─► t_α per Mondrian node ─► spread band = anchor·e^{z ± t·d}
        ─► yield = G-sec(T) + spread ─► vectorised ACT/ACT cash-flow pricing ─► response + diagnostics
```

```mermaid
flowchart LR
  A[ValuationRequest] -->|validate| B[MarketSnapshot\npoint-in-time]
  B --> C[Features\nown / issuer / sector evidence]
  C --> D[Compiled GBDT\nmedian + q10/q90]
  D --> E[Mondrian conformal\nbucket x tier x novelty]
  E --> F[Spread band]
  F --> G[Yield & price band\nmonotone map]
  G --> H[Invariant audit]
```

### Model

1. **Anchor.** `log s ≈ cummax_r(level_r + F_t,bucket) + β·log1p(T)`. The daily bucket factor
   `F` is a gated, shrunk median of that day's prints, so a market-wide regime shift moves the
   anchor rather than forcing the trees to extrapolate.
2. **Learned residual.** The target is `z = log(spread) − anchor`. Features combine term-sheet
   attributes with point-in-time peer evidence in anchor-relative units: own last prints, issuer
   curve, sector×bucket prints, counts, ages and staleness. Peer prints pass a plausibility gate
   and a median/MAD filter. Missing evidence stays `NaN` and is handled natively by the trees,
   never imputed.
3. **Uncertainty.** Studentised CQR score `max((m−y)/d_lo, (y−m)/d_hi)`. Thresholds are conformal
   quantiles per Mondrian cell (rating bucket × evidence tier × new-issuer), falling back
   cell → tier → novelty → global when a cell is thin. Intervals are nested across levels by
   construction.
4. **Online mode.** Rolling 50-day recalibration plus Adaptive Conformal Inference holds coverage
   through drift and regime shifts.
5. **Pricing.** Bands map spread → yield → price through strictly monotone functions, so price
   bands inherit the spread coverage exactly.

## Repository layout

```
src/illiquid_valuation/
  domain.py        validated request/response contract (pydantic, extra=forbid, no NaN/inf)
  conventions.py   vectorised schedules, ACT/ACT pricing, duration/DV01, yield solver
  curve.py         sovereign benchmark curve (validated nodes)
  synthetic.py     deterministic market simulator (illiquidity, regime shift, fat fingers)
  anchor.py        structural prior + robust daily factors
  market.py        MarketDataStore / point-in-time MarketSnapshot (exclude, suppress, lag)
  features.py      feature builder (single code path for training and serving)
  datasets.py      cross-fitted leakage-free labelled rows + scenario modes
  models.py        monotone GBDT triplet + parity-verified CompiledForest
  conformal.py     conformal quantile, Mondrian calibrator, ACI, online recalibration
  engine.py        ValuationEngine: bands, pricing, request interface, snapshot LRU
  invariants.py    runtime invariant audit
  evaluation.py    metrics, Wilson CIs, day-block bootstrap, baselines, online replay
  bench.py         latency / throughput / dynamic workload benchmarks
  report.py        Markdown + HTML dashboard
  pipeline.py      orchestration;  cli.py / __main__.py entry points;  api.py FastAPI
tests/             unit, hypothesis property tests, adversarial payloads, invariants, API, e2e
```

## Invariants enforced (runtime audit + tests)

finite outputs · spread ∈ [1, 5000] bps · point ∈ band · bands nested across levels · price band
contains point · price > 0 · price ≤ undiscounted cash flows when y ≥ 0 (no-arbitrage) ·
clean = dirty − accrued · 0 ≤ accrued ≤ one coupon · yield = benchmark + spread · DV01 > 0 ·
0 < modified duration ≤ time to last cash flow · point spread non-decreasing in rating /
seniority / peer evidence (monotone GBDT constraints + cummax anchor) · hostile payloads rejected
at the boundary · bitwise-identical result whether a bond is valued alone or in a batch ·
deterministic training.

## REST API

```bash
make serve   # then:
curl -s localhost:8000/v1/valuations -H 'content-type: application/json' -d '{
  "bond": {"isin":"NEWBOND01","issuer_id":"ACME","sector":"NBFC","rating":"A+",
           "seniority":"SENIOR_SECURED","coupon_rate":0.095,"coupon_frequency":1,
           "issue_date":"2024-03-01","maturity_date":"2029-03-01","issue_size_cr":250},
  "valuation_date":"2026-03-20","confidence_levels":[0.9,0.99]}'
```

The response carries the spread, YTM, clean/dirty price, accrued interest, modified duration and
DV01. Each band has spread, yield and clean-price bounds. Diagnostics include the evidence tier,
the Mondrian node used and its size, peer counts, staleness, out-of-distribution flags and
saturation. `422` is returned for invalid payloads or dates outside the market-data window.

## Reproducibility

* Base image pinned by tag **and** sha256 digest. All 31 transitive packages pinned with hashes,
  installed with `--require-hashes --no-deps`.
* Every random draw comes from seeds in `config.py`; GBDT early stopping is off;
  `PYTHONHASHSEED=0`.
* No network at runtime (`docker run --network none`).

## Data note

No public tick-level corporate bond data can be shipped offline, so the engine is trained and
evaluated on a seeded, documented simulator (`synthetic.py`). It has issuer/sector/seniority
structure, heteroscedastic Student-t noise, rare fat-finger prints, realistic illiquidity
(median 14 prints per bond over 320 days), unseen issuers and an unannounced regime shift. The
engine itself only sees a trade tape, a benchmark curve and term sheets, so a real feed plugs
into `MarketDataStore` unchanged.
