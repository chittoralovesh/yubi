"""Market-data store and point-in-time snapshots.

A ``MarketSnapshot`` is the *only* view of market data the feature builder gets.
It is constructed point-in-time (no look-ahead), can hide arbitrary trades
(cross-fitting / leave-fold-out), suppress instrument history (missing quotes),
or lag the whole market (stale feed). Training rows and live requests go through
the identical snapshot -> feature path, so there is no train/serve skew.

Peer groups are pre-indexed by key (issuer, sector x bucket) so a peer lookup is
O(1) dict access + O(k) work on the k peers -- never a scan of the whole tape.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from .anchor import StructuralPrior, daily_factors, factor_for_subset
from .config import MarketConfig
from .curve import BenchmarkCurve
from .domain import BUCKET_OF_RATING, N_BUCKETS
from .instruments import Universe
from .synthetic import TradeTape


def robust_center(z: np.ndarray, k: float, floor: float) -> tuple[float, np.ndarray]:
    """Median after a median/MAD outlier gate (fat-finger prints are discarded)."""
    med = float(np.median(z))
    dev = np.abs(z - med)
    scale = max(1.4826 * float(np.median(dev)), floor)
    keep = dev <= k * scale
    return float(np.median(z[keep])), keep


class MarketDataUnavailable(LookupError):
    """No market data exists as of the requested date."""


def _group_index(keys: np.ndarray) -> tuple[np.ndarray, dict[int, tuple[int, int]]]:
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    uniq, start, cnt = np.unique(sk, return_index=True, return_counts=True)
    return order, {int(k): (int(s), int(s + c)) for k, s, c in zip(uniq, start, cnt)}


class MarketDataStore:
    def __init__(self, universe: Universe, tape: TradeTape, dates: np.ndarray,
                 curves: tuple[BenchmarkCurve, ...], prior: StructuralPrior, cfg: MarketConfig):
        if len(curves) != dates.size:
            raise ValueError("one benchmark curve per business date required")
        self.universe, self.tape, self.dates, self.curves, self.prior, self.cfg = (
            universe, tape, np.asarray(dates, dtype="datetime64[D]"), curves, prior, cfg)
        self.n_days = int(self.dates.size)
        self.isin_index = {str(s): i for i, s in enumerate(universe.isin)}
        self.issuer_index = {str(s): i for i, s in enumerate(universe.issuer_ids)}

        b = tape.bond
        self.t_rating = universe.rating[b]
        self.t_bucket = BUCKET_OF_RATING[self.t_rating]
        self.t_issuer = universe.issuer_code[b]
        self.t_sector_key = universe.sector[b] * N_BUCKETS + self.t_bucket
        self.t_tenor = (universe.maturity[b] - self.dates[tape.day]).astype(np.int64) / 365.0
        self.t_resid = np.log(tape.spread_bps) - prior.base_log(self.t_rating, self.t_tenor)
        self.F, self.F_stale = daily_factors(tape.day, self.t_bucket, self.t_resid, self.n_days,
                                             cfg.min_factor_trades, cfg.max_abs_z, cfg.factor_shrink)
        self.t_z_hist = self.t_resid - self.F[tape.day, self.t_bucket]
        self.day_ptr = np.searchsorted(tape.day, np.arange(self.n_days + 1), side="left")

        order = np.lexsort((tape.day, b))
        self.own_order = order
        self.own_day = tape.day[order]
        self.own_z = self.t_z_hist[order]
        self.bond_ptr = np.searchsorted(b[order], np.arange(len(universe) + 1), side="left")

    # ------------------------------------------------------------------ dates
    def day_asof(self, date: dt.date | np.datetime64) -> int:
        d = np.datetime64(date, "D")
        if d < self.dates[0] or d > self.dates[-1]:
            raise MarketDataUnavailable(f"no market data as of {d}; store covers {self.dates[0]}..{self.dates[-1]}")
        return int(np.searchsorted(self.dates, d, side="right") - 1)

    def trades_on(self, day: int) -> np.ndarray:
        return np.arange(self.day_ptr[day], self.day_ptr[day + 1])

    # --------------------------------------------------------------- snapshot
    def snapshot(self, day: int, *, exclude: np.ndarray | None = None, suppress_own: bool = False,
                 market_lag: int = 0, settle: np.datetime64 | None = None) -> MarketSnapshot:
        if not 0 <= day < self.n_days:
            raise MarketDataUnavailable(f"day {day} outside store")
        lag = int(max(0, min(market_lag, day)))
        cutoff = day - lag                                  # last day whose prints are visible
        lo_day = max(0, day - max(self.cfg.issuer_window, self.cfg.sector_window))
        idx = np.arange(self.day_ptr[lo_day], self.day_ptr[cutoff + 1])
        if exclude is not None and exclude.size:
            idx = idx[~np.isin(idx, exclude)]

        if lag == 0:
            today = idx[self.tape.day[idx] == day]
            prev = self.F[day - 1] if day > 0 else np.zeros(N_BUCKETS)
            f_today, stale = factor_for_subset(self.t_bucket[today], self.t_resid[today], prev,
                                               self.cfg.min_factor_trades, self.cfg.max_abs_z,
                                               self.cfg.factor_shrink)
        else:
            f_today, stale = self.F[cutoff].copy(), np.ones(N_BUCKETS, dtype=bool)

        tday = self.tape.day[idx]
        is_today = tday == day
        z = np.where(is_today, self.t_resid[idx] - f_today[self.t_bucket[idx]], self.t_z_hist[idx])
        plausible = np.abs(z) <= self.cfg.max_abs_z          # e.g. 20x fat-finger prints
        idx, tday, z = idx[plausible], tday[plausible], z[plausible]
        return MarketSnapshot(
            store=self, day=day, cutoff=cutoff, suppress_own=suppress_own,
            settle=self.dates[day] if settle is None else np.datetime64(settle, "D"),
            curve=self.curves[day], factors=f_today, factor_stale=stale,
            peer_idx=idx, peer_z=z, peer_day=tday,
        )


@dataclass
class MarketSnapshot:
    store: MarketDataStore
    day: int
    cutoff: int
    suppress_own: bool
    settle: np.datetime64
    curve: BenchmarkCurve
    factors: np.ndarray
    factor_stale: np.ndarray
    peer_idx: np.ndarray
    peer_z: np.ndarray
    peer_day: np.ndarray

    def __post_init__(self) -> None:
        s, cfg = self.store, self.store.cfg
        bond = s.tape.bond[self.peer_idx]
        tenor = s.t_tenor[self.peer_idx]
        iss_mask = self.peer_day >= self.day - cfg.issuer_window
        sec_mask = self.peer_day >= self.day - cfg.sector_window
        self._issuer = self._index(s.t_issuer[self.peer_idx], iss_mask, bond, tenor)
        self._sector = self._index(s.t_sector_key[self.peer_idx], sec_mask, bond, tenor)
        self._memo: dict[tuple, tuple | None] = {}

    def _index(self, keys, mask, bond, tenor):
        keys = keys[mask]
        order, groups = _group_index(keys)
        sel = np.flatnonzero(mask)[order]
        return (groups, self.peer_z[sel], bond[sel], tenor[sel], self.day - self.peer_day[sel])

    # ---------------------------------------------------------------- queries
    def peer_summary(self, kind: str, key: int, exclude_bond: int) -> tuple[float, int, float, float] | None:
        """Memoised robust summary (center, n_kept, mean tenor, mean age) of a peer group.

        The cache key collapses ``exclude_bond`` to -1 when that bond has no print in the
        group, so all non-member requests share one computation per group and snapshot.
        """
        groups, z, bond, tenor, age = self._issuer if kind == "issuer" else self._sector
        span = groups.get(int(key))
        if span is None:
            return None
        s, e = span
        member = exclude_bond >= 0 and bool(np.any(bond[s:e] == exclude_bond))
        mkey = (kind, int(key), exclude_bond if member else -1)
        if mkey in self._memo:
            return self._memo[mkey]
        keep = bond[s:e] != exclude_bond if member else slice(None)
        zz, tt, aa = z[s:e][keep], tenor[s:e][keep], age[s:e][keep]
        res = None
        if zz.size:
            c, ok = robust_center(zz, self.store.cfg.mad_k, self.store.cfg.mad_floor)
            res = (c, int(ok.sum()), float(tt[ok].mean()), float(aa[ok].mean()))
        self._memo[mkey] = res
        return res

    def own_history(self, bond_idx: int) -> tuple[float, float, int]:
        """(robust z of last k own prints, days since last, count) strictly before today."""
        if bond_idx < 0 or self.suppress_own:
            return np.nan, np.nan, 0
        mkey = ("own", bond_idx)
        hit = self._memo.get(mkey)
        if hit is not None:
            return hit  # type: ignore[return-value]
        res = self._own_history(bond_idx)
        self._memo[mkey] = res
        return res

    def _own_history(self, bond_idx: int) -> tuple[float, float, int]:
        s = self.store
        lo, hi = s.bond_ptr[bond_idx], s.bond_ptr[bond_idx + 1]
        days = s.own_day[lo:hi]
        last_visible = min(self.cutoff, self.day - 1)
        ok = (days <= last_visible) & (days >= self.day - s.cfg.own_lookback)
        ok &= np.abs(s.own_z[lo:hi]) <= s.cfg.max_abs_z
        n = int(ok.sum())
        if n == 0:
            return np.nan, np.nan, 0
        zs = s.own_z[lo:hi][ok][-s.cfg.own_max_trades:]
        return float(np.median(zs)), float(self.day - days[ok][-1]), n
