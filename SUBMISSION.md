**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Lovesh Chittora
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BAI10985
**GitHub Repository Link:** https://github.com/chittoralovesh/yubi
**Target Commit Hash:** a1f385999f5d1909704579b4fbfb83b91003bc04

## 1. Problem Definition
Most corporate bonds print rarely but are marked daily. From a term sheet and sparse, stale, noisy prints of the bond, issuer and peers, estimate spread, yield and price with bands of *guaranteed* coverage, even for never-traded bonds and new issuers.

## 2. Solution Approach with Usecase
- Analyst submits term sheet + as-of date (CLI, batch, REST).
- The engine builds point-in-time own, issuer and sector evidence, predicts the spread relative to a structural anchor, attaches 50–99% conformal bands, and maps them monotonically to yield and clean price. It also returns DV01 and diagnostics (evidence tier, calibration cell, staleness, OOD flags).
- **Trade-offs:** GBDT over neural nets or Gaussian processes: tabular data, missing evidence, monotone constraints, millisecond inference. Conformal over Bayesian intervals: finite-sample guarantees without a likelihood, at the cost of exchangeability, which online ACI relaxes.

## 3. User Interface Design
CLI (`run | bench | serve`); self-contained HTML dashboard (reliability diagram, per-cell coverage); FastAPI (`/v1/valuations`, `/batch`, OpenAPI; invalid input → 422).

## 4. System Architecture & Technical Approach
- **Formulation:** `z = log s − A`, `A = cummax_r(level_r + F_t,bucket) + β·log1p(T)`. `F` is a gated, shrunk daily median, so regime shifts move the anchor, not the trees. Median and q10/q90 GBDTs give `m, d_lo, d_hi`. The score is `max((m−z)/d_lo, (z−m)/d_hi)` and the band is `[m − t_α d_lo, m + t_α d_hi]`. `t_α` is the ⌈(n+1)(1−α)⌉-th score in a **Mondrian** cell (rating bucket × evidence tier × new-issuer), with fallback for thin cells. Price uses ACT/ACT discounting at G-sec(T) + spread; being strictly decreasing in yield, it inherits coverage exactly.
- **No leakage:** cross-fitted snapshots hide each day's fold of prints; training adds suppressed-history and lagged-market copies; calibration includes issuers unseen in training.
- **Runtime:** struct-of-arrays numpy, dict-indexed peer groups, memoised snapshots, LRU cache. Trees compiled to flat arrays (parity ≤1e-9 vs sklearn): 40× faster single-row inference.

## 5. Invariants, Concurrency & Edge Conditions
- **Audited per valuation (any violation fails the run):** finite outputs; spread ∈ [1, 5000] bps; point inside band; nested bands; 0 < price ≤ undiscounted cash flows (no-arbitrage); clean = dirty − accrued; DV01 > 0; duration ≤ time to last cash flow; spread monotone in rating, seniority and peer evidence; bitwise-identical single vs batch; deterministic training. Stateless requests; immutable snapshots.
- **Tests (92):** property tests (yield round-trip, no-arbitrage, score ⇔ band); 25 hostile payloads (NaN/inf, injection, extra fields); missing quotes; stale feed; 20× fat-finger print; unseen issuer; out-of-envelope tenor; 3-day maturity; coverage simulation.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Docker `python:3.11.9-slim` (digest-pinned), WSL2, i7-13700H, `--network none`. Data: 732 bonds, 14,747 prints (median 14 per bond in 320 days); temporal split; 15% of issuers unseen; mid-test regime shift (+15–45% spreads, 1.6× volatility). Metrics identical on Windows and Linux.
- **Accuracy (3,179 OOS prints):** MAE 98.2 bps vs rating/tenor matrix 207.6 (Δ −109, 95% day-block CI [−119, −100]) and adjusted last trade 104.1 (Δ −5.9 [−9.4, −2.3]).
- **Coverage at 50/80/90/95/99%:**
  - Exchangeable control: 0.505/0.791/0.890/0.946/0.991.
  - Online ACI, *through the shift*: 0.500/0.799/0.899/0.949/0.990.
  - Frozen calibrator: 0.853 at 90% under drift, hence the online mode.
  - Per cell at 90%: Mondrian 0.79–0.90; homoscedastic conformal 0.66–0.96.
- **Stress, 90%, frozen:** missing quotes 0.869; stale feed 0.835; 5% fat-finger feed 0.835 (MAE +3%).
- **Latency:** single request p50/p95/p99 1.27/1.92/2.29 ms; 13.5k instruments/s at batch 1,000; bursty p99 28 ms. Full run 12.9 s (budget 180 s).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** compiled trees trade memory for latency. The median model uses squared loss on winsorised targets because sklearn's L1/quantile leaf refits break monotonicity. Fallback and running-max nesting give up width for guarantees. Data is simulated (no offline tick data).
- **Bottlenecks at 10×:**
  - Per-row Python feature loop (~50% of batch time): group-vectorise or Numba.
  - Snapshot memory (window × prints): Arrow day-partitions, incremental factors.
  - O(n log n) daily recalibration: streaming quantile sketches.
  - Training beyond ~70k rows: LightGBM.
  - Service is stateless: scale horizontally.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Claude Opus 5.5 (Claude Code): design, code, tests, docs.
- **Flaw 1:** the AI assumed monotone constraints hold for sklearn's L1/quantile HistGradientBoosting. The monotonicity audit found 190 violations: for those losses sklearn refits leaf values after growing each tree. Fixed with squared loss on MAD-winsorised targets; 0 violations, guarded by a property test.
- **Flaw 2:** the AI-written simulator initialised issuer drift at zero, so dispersion grew and coverage looked broken (0.80). Fixed with stationary initialisation, plus an even/odd-day exchangeable control separating method error from drift.
