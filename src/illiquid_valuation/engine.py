"""Valuation engine: features -> (median, quantile widths) -> conformal bands -> prices.

Spread space -> yield space -> price space mappings are all monotone, so a calibrated
spread interval maps to a price interval with *identical* coverage (price is a strictly
decreasing function of yield): P(price in [P(y_hi), P(y_lo)]) = P(spread in [s_lo, s_hi]).
"""

from __future__ import annotations

import datetime as dt
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .anchor import StructuralPrior
from .config import PipelineConfig
from .conformal import MondrianCalibrator, mondrian_keys, studentized_scores
from .conventions import build_cashflow_grid, dirty_price, price_and_risk
from .domain import (
    N_RATINGS,
    TIER_NAMES,
    Diagnostics,
    IntervalBand,
    ValuationRequest,
    ValuationResult,
)
from .features import COL, FeatureFrame, build_features
from .instruments import BondBatch
from .market import MarketDataStore, MarketSnapshot
from .models import QuantileTriplet


@dataclass(frozen=True)
class TrainingEnvelope:
    tenor_range: tuple[float, float]
    log_size_range: tuple[float, float]
    ratings_seen: np.ndarray

    @classmethod
    def from_frame(cls, frame: FeatureFrame) -> TrainingEnvelope:
        X = frame.X
        seen = np.zeros(N_RATINGS, dtype=bool)
        seen[np.unique(X[:, COL["rating_ord"]].astype(np.int64))] = True
        return cls(
            (float(X[:, COL["tenor_years"]].min()), float(X[:, COL["tenor_years"]].max())),
            (float(X[:, COL["log_issue_size"]].min()), float(X[:, COL["log_issue_size"]].max())),
            seen,
        )

    def check(self, X: np.ndarray) -> tuple[np.ndarray, list[list[str]]]:
        t, s = X[:, COL["tenor_years"]], X[:, COL["log_issue_size"]]
        f_t = (t < self.tenor_range[0]) | (t > self.tenor_range[1])
        f_s = (s < self.log_size_range[0]) | (s > self.log_size_range[1])
        f_r = ~self.ratings_seen[X[:, COL["rating_ord"]].astype(np.int64)]
        flags = [
            [name for name, hit in (("TENOR_OUTSIDE_TRAINING", a), ("ISSUE_SIZE_OUTSIDE_TRAINING", b),
                                    ("RATING_UNSEEN_IN_TRAINING", c)) if hit]
            for a, b, c in zip(f_t, f_s, f_r)
        ]
        return f_t | f_s | f_r, flags


@dataclass
class BatchValuation:
    levels: np.ndarray
    frame: FeatureFrame
    z_mid: np.ndarray
    z_lo: np.ndarray            # (n, L)
    z_hi: np.ndarray
    spread_mid: np.ndarray      # bps
    spread_lo: np.ndarray       # (n, L) bps
    spread_hi: np.ndarray
    ytm: np.ndarray
    ytm_lo: np.ndarray
    ytm_hi: np.ndarray
    dirty: np.ndarray
    clean: np.ndarray
    accrued: np.ndarray
    clean_lo: np.ndarray        # (n, L)
    clean_hi: np.ndarray
    dirty_lo: np.ndarray
    dirty_hi: np.ndarray
    mod_duration: np.ndarray
    dv01: np.ndarray
    cashflow_total: np.ndarray
    final_time: np.ndarray
    group_name: np.ndarray
    group_n: np.ndarray
    ood: np.ndarray
    ood_flags: list[list[str]]
    saturated: np.ndarray

    def __len__(self) -> int:
        return int(self.spread_mid.shape[0])


class ValuationEngine:
    def __init__(self, cfg: PipelineConfig, prior: StructuralPrior, model: QuantileTriplet,
                 calibrator: MondrianCalibrator, envelope: TrainingEnvelope, train_issuers: np.ndarray):
        self.cfg, self.prior, self.model, self.calibrator, self.envelope = cfg, prior, model, calibrator, envelope
        self.train_issuers = np.unique(np.asarray(train_issuers, dtype=np.int64))
        self.levels = np.asarray(sorted(cfg.calib.levels), dtype=np.float64)

    def is_novel(self, issuer_code: np.ndarray) -> np.ndarray:
        """Issuer absent from the training rows (membership only -- no per-issuer values)."""
        return ~np.isin(issuer_code, self.train_issuers)

    def keys(self, frame: FeatureFrame, issuer_code: np.ndarray) -> np.ndarray:
        return mondrian_keys(frame.bucket, frame.tier, self.is_novel(issuer_code))

    def scores(self, frame: FeatureFrame, z: np.ndarray) -> np.ndarray:
        mid, d_lo, d_hi = self.model.predict(frame.X)
        return studentized_scores(z, mid, d_lo, d_hi)

    # ---------------------------------------------------------------- training
    @classmethod
    def train(cls, cfg: PipelineConfig, prior: StructuralPrior, train: FeatureFrame, z_train: np.ndarray,
              train_issuers: np.ndarray, cal: FeatureFrame, z_cal: np.ndarray,
              cal_issuers: np.ndarray) -> ValuationEngine:
        model = QuantileTriplet(cfg.model).fit(train.X, z_train)
        engine = cls(cfg, prior, model, MondrianCalibrator(cfg.calib.min_group_size),
                     TrainingEnvelope.from_frame(train), train_issuers)
        engine.calibrator.fit(engine.scores(cal, z_cal), engine.keys(cal, cal_issuers))
        return engine

    # --------------------------------------------------------------- inference
    def predict_z(self, frame: FeatureFrame, issuer_code: np.ndarray, levels: np.ndarray,
                  alphas: np.ndarray | None = None, calibrator: MondrianCalibrator | None = None):
        mid, d_lo, d_hi = self.model.predict(frame.X)
        alphas = 1.0 - levels if alphas is None else np.asarray(alphas, dtype=np.float64)
        cal = self.calibrator if calibrator is None else calibrator
        t, names, sizes = cal.thresholds(self.keys(frame, issuer_code), alphas)
        ood, flags = self.envelope.check(frame.X)
        t = np.where(ood[:, None], t * self.cfg.calib.ood_inflation, t)
        with np.errstate(invalid="ignore"):
            z_lo = mid[:, None] - t * d_lo[:, None]
            z_hi = mid[:, None] + t * d_hi[:, None]
        return mid, z_lo, z_hi, names, sizes, ood, flags

    def value_batch(self, snap: MarketSnapshot, batch: BondBatch, levels: Sequence[float] | None = None,
                    alphas: np.ndarray | None = None, calibrator: MondrianCalibrator | None = None
                    ) -> BatchValuation:
        return self.value_frame(build_features(snap, batch), batch, snap.settle, levels, alphas, calibrator)

    def value_frame(self, frame: FeatureFrame, batch: BondBatch, settle, levels=None,
                    alphas: np.ndarray | None = None, calibrator: MondrianCalibrator | None = None
                    ) -> BatchValuation:
        lv = self.levels if levels is None else np.asarray(sorted(levels), dtype=np.float64)
        mid, z_lo, z_hi, names, sizes, ood, flags = self.predict_z(frame, batch.issuer_code, lv, alphas, calibrator)
        lo_cap = np.log(self.cfg.calib.spread_floor_bps)
        hi_cap = np.log(self.cfg.calib.spread_cap_bps)
        a = frame.anchor_log
        raw_lo, raw_hi = a[:, None] + z_lo, a[:, None] + z_hi
        saturated = np.any(raw_lo < lo_cap, axis=1) | np.any(raw_hi > hi_cap, axis=1)
        s_mid = np.exp(np.clip(a + mid, lo_cap, hi_cap))
        s_lo = np.exp(np.clip(raw_lo, lo_cap, hi_cap))
        s_hi = np.exp(np.clip(raw_hi, lo_cap, hi_cap))

        bench = frame.benchmark_yield
        ytm = bench + s_mid / 1e4
        ytm_lo = bench[:, None] + s_lo / 1e4
        ytm_hi = bench[:, None] + s_hi / 1e4
        settle_arr = np.broadcast_to(np.asarray(settle, dtype="datetime64[D]"), batch.maturity.shape)
        grid = build_cashflow_grid(settle_arr, batch.maturity, batch.coupon, batch.freq)
        dirty, mod_dur, dv01 = price_and_risk(grid, ytm)
        L = lv.size
        dirty_lo = np.empty((len(batch), L))
        dirty_hi = np.empty((len(batch), L))
        for j in range(L):
            dirty_lo[:, j] = dirty_price(grid, ytm_hi[:, j])   # high yield -> low price
            dirty_hi[:, j] = dirty_price(grid, ytm_lo[:, j])
        acc = grid.accrued
        return BatchValuation(
            levels=lv, frame=frame, z_mid=mid, z_lo=z_lo, z_hi=z_hi,
            spread_mid=s_mid, spread_lo=s_lo, spread_hi=s_hi, ytm=ytm, ytm_lo=ytm_lo, ytm_hi=ytm_hi,
            dirty=dirty, clean=dirty - acc, accrued=acc,
            clean_lo=dirty_lo - acc[:, None], clean_hi=dirty_hi - acc[:, None],
            dirty_lo=dirty_lo, dirty_hi=dirty_hi, mod_duration=mod_dur, dv01=dv01,
            cashflow_total=grid.undiscounted_total, final_time=grid.final_time_years, group_name=names, group_n=sizes,
            ood=ood, ood_flags=flags, saturated=saturated,
        )

    # ------------------------------------------------------- request interface
    def value_requests(self, requests: Sequence[ValuationRequest], store: MarketDataStore,
                       cache: SnapshotCache | None = None) -> list[ValuationResult]:
        out: list[ValuationResult | None] = [None] * len(requests)
        groups: dict[tuple, list[int]] = {}
        for i, r in enumerate(requests):
            groups.setdefault((r.valuation_date, r.confidence_levels), []).append(i)
        for (vdate, levels), idx in groups.items():
            day = store.day_asof(vdate)
            snap = cache.get(store, day, vdate) if cache else store.snapshot(day, settle=np.datetime64(vdate, "D"))
            batch = BondBatch.from_terms([requests[i].bond for i in idx], store.isin_index, store.issuer_index)
            bv = self.value_batch(snap, batch, levels)
            for k, res in enumerate(to_results(bv, batch, vdate, store.dates[day].astype(object))):
                out[idx[k]] = res
        return out  # type: ignore[return-value]


class SnapshotCache:
    """Small LRU so repeated requests for the same as-of date reuse one snapshot."""

    def __init__(self, maxsize: int = 32):
        self.maxsize = maxsize
        self._d: OrderedDict[tuple, MarketSnapshot] = OrderedDict()

    def get(self, store: MarketDataStore, day: int, settle: dt.date) -> MarketSnapshot:
        key = (id(store), day, settle)
        snap = self._d.get(key)
        if snap is None:
            snap = store.snapshot(day, settle=np.datetime64(settle, "D"))
            self._d[key] = snap
            if len(self._d) > self.maxsize:
                self._d.popitem(last=False)
        else:
            self._d.move_to_end(key)
        return snap


def to_results(bv: BatchValuation, batch: BondBatch, valuation_date: dt.date, market_date: dt.date
               ) -> list[ValuationResult]:
    f = bv.frame
    results = []
    for i in range(len(bv)):
        bands = [
            IntervalBand(
                level=float(bv.levels[j]),
                spread_bps_lo=float(bv.spread_lo[i, j]), spread_bps_hi=float(bv.spread_hi[i, j]),
                yield_lo=float(bv.ytm_lo[i, j]), yield_hi=float(bv.ytm_hi[i, j]),
                clean_price_lo=float(bv.clean_lo[i, j]), clean_price_hi=float(bv.clean_hi[i, j]),
            )
            for j in range(bv.levels.size)
        ]
        dso = f.days_since_own[i]
        diag = Diagnostics(
            info_tier=TIER_NAMES[int(f.tier[i])], calibration_group=str(bv.group_name[i]),
            calibration_n=int(bv.group_n[i]), n_own_trades=int(f.n_own[i]),
            days_since_own_trade=None if not np.isfinite(dso) else int(dso),
            n_issuer_peers=int(f.n_issuer[i]), n_sector_peers=int(f.n_sector[i]),
            anchor_stale=bool(f.stale[i]), ood_flags=list(bv.ood_flags[i]),
            interval_saturated=bool(bv.saturated[i]),
        )
        results.append(ValuationResult(
            isin=str(batch.isin[i]), valuation_date=valuation_date, market_date=market_date,
            benchmark_yield=float(f.benchmark_yield[i]), spread_bps=float(bv.spread_mid[i]),
            yield_to_maturity=float(bv.ytm[i]), clean_price=float(bv.clean[i]),
            dirty_price=float(bv.dirty[i]), accrued_interest=float(bv.accrued[i]),
            modified_duration=float(bv.mod_duration[i]), dv01=float(bv.dv01[i]),
            intervals=bands, diagnostics=diag,
        ))
    return results
