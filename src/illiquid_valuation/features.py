"""Feature construction: term-sheet attributes + robust, staleness-aware peer evidence.

All peer evidence is expressed in anchor-relative units (z = log spread - anchor), so
peer signals transfer across ratings, tenors and market regimes. Peer prints pass a
median/MAD outlier gate before aggregation, which neutralises fat-finger trades.
Missing evidence is encoded as NaN (handled natively by the gradient-boosted trees),
never imputed with a fabricated number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .domain import N_BUCKETS, SECTORS
from .instruments import BondBatch
from .market import MarketSnapshot

# (name, monotone constraint): +1 => estimate non-decreasing in the feature, ceteris paribus
FEATURE_SPEC: tuple[tuple[str, int], ...] = (
    ("rating_ord", +1),
    ("seniority_ord", +1),
    ("log_issue_size", -1),
    ("tenor_years", 0),
    ("coupon_gap", 0),
    ("age_years", 0),
    *((f"sector_{sec.value.lower()}", 0) for sec in SECTORS),
    ("coupon_freq", 0),
    ("own_z", +1),
    ("own_days_since", 0),
    ("own_n", 0),
    ("issuer_z", +1),
    ("issuer_n", 0),
    ("issuer_tenor_gap", 0),
    ("issuer_age", 0),
    ("sector_z", +1),
    ("sector_n", 0),
    ("anchor_stale", 0),
)
FEATURE_NAMES: tuple[str, ...] = tuple(n for n, _ in FEATURE_SPEC)
MONOTONIC_CST: tuple[int, ...] = tuple(c for _, c in FEATURE_SPEC)
COL = {n: i for i, n in enumerate(FEATURE_NAMES)}
SECTOR_COLS = np.array([COL[f"sector_{sec.value.lower()}"] for sec in SECTORS])


@dataclass(frozen=True)
class FeatureFrame:
    X: np.ndarray               # (n, n_features)
    tier: np.ndarray            # (n,) evidence tier 0/1/2
    bucket: np.ndarray          # (n,) rating bucket
    anchor_log: np.ndarray      # (n,)
    benchmark_yield: np.ndarray
    tenor: np.ndarray
    n_own: np.ndarray
    days_since_own: np.ndarray  # NaN if none
    n_issuer: np.ndarray
    n_sector: np.ndarray
    stale: np.ndarray
    factors: np.ndarray         # (n, N_BUCKETS) market factors the anchor was built from

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @staticmethod
    def concat(frames: list[FeatureFrame]) -> FeatureFrame:
        return FeatureFrame(*(np.concatenate([getattr(f, k) for f in frames])
                              for k in FeatureFrame.__dataclass_fields__))

    def take(self, idx: np.ndarray) -> FeatureFrame:
        return FeatureFrame(*(getattr(self, k)[idx] for k in FeatureFrame.__dataclass_fields__))


def evidence_tier(days_since_own: np.ndarray, n_issuer: np.ndarray, stale: np.ndarray,
                  fresh_days: int) -> np.ndarray:
    has_own = np.isfinite(days_since_own)
    fresh = has_own & (days_since_own <= fresh_days)
    tier = np.where(fresh, 0, np.where(has_own | (n_issuer > 0), 1, 2))
    return np.where(stale, 2, tier).astype(np.int64)


def build_features(snap: MarketSnapshot, batch: BondBatch) -> FeatureFrame:
    cfg = snap.store.cfg
    prior = snap.store.prior
    n = len(batch)
    tenor = (batch.maturity - snap.settle).astype(np.int64) / 365.0
    if np.any(tenor <= 0):
        raise ValueError("instrument matured on or before settlement")
    bucket = batch.bucket
    bench = snap.curve.yield_at(tenor)
    anchor = prior.anchor_log(batch.rating, tenor, snap.factors)
    stale = snap.factor_stale[bucket]

    X = np.full((n, len(FEATURE_NAMES)), np.nan)
    X[:, COL["rating_ord"]] = batch.rating
    X[:, COL["seniority_ord"]] = batch.seniority
    X[:, COL["log_issue_size"]] = np.log(batch.issue_size)
    X[:, COL["tenor_years"]] = tenor
    X[:, COL["coupon_gap"]] = batch.coupon - bench
    X[:, COL["age_years"]] = np.maximum((snap.settle - batch.issue_date).astype(np.int64), 0) / 365.0
    X[:, SECTOR_COLS] = 0.0
    X[np.arange(n), SECTOR_COLS[batch.sector]] = 1.0
    X[:, COL["coupon_freq"]] = batch.freq
    X[:, COL["anchor_stale"]] = stale.astype(np.float64)

    n_own = np.zeros(n, dtype=np.int64)
    n_iss = np.zeros(n, dtype=np.int64)
    n_sec = np.zeros(n, dtype=np.int64)
    days_own = np.full(n, np.nan)
    sector_key = batch.sector * N_BUCKETS + bucket
    for i in range(n):
        b = int(batch.bond_idx[i])
        oz, od, on = snap.own_history(b)
        X[i, COL["own_z"]], days_own[i], n_own[i] = oz, od, on
        X[i, COL["own_days_since"]] = od
        X[i, COL["own_n"]] = on

        if batch.issuer_code[i] >= 0:
            p = snap.peer_summary("issuer", batch.issuer_code[i], b)
            if p is not None:
                X[i, COL["issuer_z"]], n_iss[i] = p[0], p[1]
                X[i, COL["issuer_tenor_gap"]] = p[2] - tenor[i]
                X[i, COL["issuer_age"]] = p[3]
        X[i, COL["issuer_n"]] = n_iss[i]

        p = snap.peer_summary("sector", sector_key[i], b)
        if p is not None:
            X[i, COL["sector_z"]], n_sec[i] = p[0], p[1]
        X[i, COL["sector_n"]] = n_sec[i]

    tier = evidence_tier(days_own, n_iss, stale, cfg.fresh_own_days)
    return FeatureFrame(X, tier, bucket.astype(np.int64), anchor, bench, tenor, n_own, days_own,
                        n_iss, n_sec, stale, np.tile(snap.factors, (n, 1)))
