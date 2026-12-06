"""Leakage-free labelled datasets via cross-fitted point-in-time snapshots.

A labelled row is "a bond that printed on day t, valued as if it had *not* printed".
Each day's prints are split into K folds; fold k is valued from a snapshot that hides
all of fold k's day-t prints (its own history strictly before t is visible). The model
therefore never sees its own label, neither directly nor through the anchor or peers.

Scenario modes reuse exactly the same path:
* ``base``            -- normal operation;
* ``missing_quotes``  -- the instrument's own trade history is suppressed (never traded);
* ``stale_market``    -- the whole feed is lagged by ``lag`` days (vendor outage).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DatasetConfig
from .features import FeatureFrame, build_features
from .market import MarketDataStore

SCENARIOS: tuple[str, ...] = ("base", "missing_quotes", "stale_market")


@dataclass(frozen=True)
class LabeledSet:
    frame: FeatureFrame
    trade_idx: np.ndarray
    bond: np.ndarray
    day: np.ndarray
    log_spread: np.ndarray
    fair_log: np.ndarray
    scenario: np.ndarray        # index into SCENARIOS

    @property
    def z(self) -> np.ndarray:
        return self.log_spread - self.frame.anchor_log

    def __len__(self) -> int:
        return int(self.bond.shape[0])

    def take(self, mask: np.ndarray) -> LabeledSet:
        idx = np.flatnonzero(mask) if mask.dtype == bool else mask
        return LabeledSet(self.frame.take(idx), self.trade_idx[idx], self.bond[idx], self.day[idx],
                          self.log_spread[idx], self.fair_log[idx], self.scenario[idx])

    @staticmethod
    def concat(sets: list[LabeledSet]) -> LabeledSet:
        sets = [s for s in sets if len(s)]
        return LabeledSet(FeatureFrame.concat([s.frame for s in sets]),
                          *(np.concatenate([getattr(s, k) for s in sets])
                            for k in ("trade_idx", "bond", "day", "log_spread", "fair_log", "scenario")))


def fold_of(bond: np.ndarray, day: int, k: int) -> np.ndarray:
    return (bond * 7919 + day * 104729) % k


def _rows(store: MarketDataStore, day: int, idx: np.ndarray, scenario: str, folds: int, lag: int,
          label_spread: np.ndarray | None) -> list[LabeledSet]:
    if idx.size == 0:
        return []
    tape = store.tape
    bonds = tape.bond[idx]
    out = []
    if scenario == "stale_market":
        groups = [(idx, store.snapshot(day, market_lag=lag))]
    else:
        f = fold_of(bonds, day, folds)
        groups = [(idx[f == k], None) for k in range(folds)]
    spreads = tape.spread_bps if label_spread is None else label_spread
    for sel, snap in groups:
        if sel.size == 0:
            continue
        if snap is None:
            snap = store.snapshot(day, exclude=sel, suppress_own=(scenario == "missing_quotes"))
        frame = build_features(snap, store.universe.batch(tape.bond[sel]))
        out.append(LabeledSet(frame, sel, tape.bond[sel], np.full(sel.size, day),
                              np.log(spreads[sel]), np.log(tape.fair_spread_bps[sel]),
                              np.full(sel.size, SCENARIOS.index(scenario))))
    return out


def build_labeled(store: MarketDataStore, days: range, *, eligible_issuer: np.ndarray | None,
                  cfg: DatasetConfig, augment: bool, scenario: str = "base", lag: int = 0,
                  label_spread: np.ndarray | None = None) -> LabeledSet:
    """Rows for ``days``. ``eligible_issuer`` masks issuers allowed as labelled rows."""
    rng = np.random.default_rng(cfg.seed + days.start)
    parts: list[LabeledSet] = []
    tape = store.tape
    for day in days:
        idx = store.trades_on(day)
        if eligible_issuer is not None:
            idx = idx[eligible_issuer[store.universe.issuer_code[tape.bond[idx]]]]
        parts += _rows(store, day, idx, scenario, cfg.folds, lag, label_spread)
        if augment and idx.size:
            m = idx[rng.random(idx.size) < cfg.missing_quote_frac]
            parts += _rows(store, day, m, "missing_quotes", cfg.folds, 0, label_spread)
            s = idx[rng.random(idx.size) < cfg.stale_market_frac]
            parts += _rows(store, day, s, "stale_market", cfg.folds,
                           int(rng.integers(1, cfg.max_market_lag + 1)), label_spread)
    if not parts:
        raise ValueError("no labelled rows in the requested window")
    return LabeledSet.concat(parts)
