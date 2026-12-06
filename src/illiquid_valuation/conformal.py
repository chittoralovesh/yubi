"""Distribution-free uncertainty: studentised CQR with Mondrian (group-wise) calibration.

Nonconformity score (asymmetric, heteroscedastic, scale-free):

    s(x, y) = max( (m(x) - y) / d_lo(x),  (y - m(x)) / d_hi(x) ) >= 0,

with m the conditional-median model and d_lo = m - q_lo, d_hi = q_hi - m from
conditional-quantile models. The interval for level 1 - a is

    C_a(x) = [ m - t_a d_lo,  m + t_a d_hi ],   t_a = conformal quantile of the scores.

Properties (proved in docs, checked in tests):
* finite-sample marginal coverage >= 1 - a under exchangeability (split conformal);
* coverage holds *within* each Mondrian cell (rating bucket x evidence tier) that has
  enough calibration points; thin cells fall back tier -> global;
* intervals are nested across levels because t_a is monotone in a.

``AdaptiveAlpha`` implements Adaptive Conformal Inference (Gibbs & Candes, 2021) for
online operation under distribution shift: a_{t+1} = a_t + gamma (a* - err_t).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .domain import BUCKET_NAMES, TIER_NAMES


def conformal_quantile(sorted_scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if n is too small."""
    n = sorted_scores.size
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n or n == 0:
        return math.inf
    return float(sorted_scores[k - 1])


def studentized_scores(y: np.ndarray, mid: np.ndarray, d_lo: np.ndarray, d_hi: np.ndarray) -> np.ndarray:
    return np.maximum((mid - y) / d_lo, (y - mid) / d_hi)


def min_calibration_size(alpha: float) -> int:
    return math.ceil(1.0 / alpha) - 1


# Mondrian key columns and the fallback hierarchy (finest cell first, global last).
KEY_COLUMNS: tuple[str, ...] = ("bucket", "tier", "novel")
HIERARCHY: tuple[tuple[int, ...], ...] = ((0, 1, 2), (1, 2), (2,), ())
_KEY_LABELS = (BUCKET_NAMES, TIER_NAMES, ("KNOWN_ISSUER", "NEW_ISSUER"))


def mondrian_keys(bucket: np.ndarray, tier: np.ndarray, novel: np.ndarray) -> np.ndarray:
    return np.column_stack([bucket, tier, novel.astype(np.int64)]).astype(np.int64)


@dataclass
class MondrianCalibrator:
    """Group-conditional split conformal with a hierarchical fallback for thin cells."""

    min_group_size: int = 150
    _scores: dict[tuple, np.ndarray] = field(default_factory=dict)

    def fit(self, scores: np.ndarray, keys: np.ndarray) -> MondrianCalibrator:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.size == 0 or np.any(~np.isfinite(scores)):
            raise ValueError("calibration scores must be non-empty and finite")
        self._scores = {}
        for cols in HIERARCHY:
            if not cols:
                self._scores[((), ())] = np.sort(scores)
                continue
            sub = keys[:, cols]
            uniq, inv = np.unique(sub, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            for g, vals in enumerate(uniq):
                self._scores[(cols, tuple(int(v) for v in vals))] = np.sort(scores[inv == g])
        return self

    @staticmethod
    def node_name(node: tuple) -> str:
        cols, vals = node
        parts = ["*"] * len(KEY_COLUMNS)
        for c, v in zip(cols, vals):
            parts[c] = _KEY_LABELS[c][v]
        return "/".join(parts)

    def resolve(self, key: tuple[int, ...], alpha: float) -> tuple[tuple, float]:
        """Deepest node with enough calibration mass for this alpha, and its threshold."""
        need = max(self.min_group_size, min_calibration_size(alpha))
        for cols in HIERARCHY:
            node = (cols, tuple(key[c] for c in cols))
            sc = self._scores.get(node)
            if sc is not None and sc.size >= need:
                return node, conformal_quantile(sc, alpha)
        node = ((), ())
        return node, conformal_quantile(self._scores[node], alpha)

    def thresholds(self, keys: np.ndarray, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-row thresholds (n, L) plus the node name/size used at the *first* level."""
        alphas = np.asarray(alphas, dtype=np.float64)
        n = keys.shape[0]
        t = np.empty((n, alphas.size))
        names = np.empty(n, dtype=object)
        sizes = np.empty(n, dtype=np.int64)
        if n == 0:
            return t, names, sizes
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        for g, key in enumerate(uniq):
            rows = inv == g
            k = tuple(int(v) for v in key)
            for j, a in enumerate(alphas):
                node, thr = self.resolve(k, float(a))
                t[rows, j] = thr
                if j == 0:
                    names[rows] = self.node_name(node)
                    sizes[rows] = self._scores[node].size
        # Different levels may resolve to different nodes; a running max over increasing
        # confidence restores nestedness and can only widen (never invalidate) intervals.
        order = np.argsort(-alphas, kind="stable")
        t[:, order] = np.maximum.accumulate(t[:, order], axis=1)
        return t, names, sizes

    def group_sizes(self) -> dict[str, int]:
        return {self.node_name(k): int(v.size) for k, v in self._scores.items()}


@dataclass
class OnlineConformal:
    """Rolling-window recalibration + ACI, for production operation under drift.

    Realised prints become labels the next day. The calibrator is refit daily on the
    last ``window_days`` of scores; ``AdaptiveAlpha`` corrects residual miscoverage.
    """

    calibrator: MondrianCalibrator
    window_days: int
    aci: AdaptiveAlpha
    _buf: list[tuple[int, np.ndarray, np.ndarray]] = field(default_factory=list)

    def seed(self, days: np.ndarray, scores: np.ndarray, keys: np.ndarray) -> None:
        for d in np.unique(days):
            m = days == d
            self._buf.append((int(d), scores[m], keys[m]))

    def observe(self, day: int, scores: np.ndarray, keys: np.ndarray, miss: np.ndarray) -> None:
        self.aci.update(miss)
        self._buf.append((day, scores, keys))
        self._buf = [b for b in self._buf if b[0] > day - self.window_days]
        self.calibrator = MondrianCalibrator(self.calibrator.min_group_size).fit(
            np.concatenate([b[1] for b in self._buf]), np.concatenate([b[2] for b in self._buf]))


@dataclass
class AdaptiveAlpha:
    """Online miscoverage tracking (ACI). One running alpha per nominal level."""

    target: np.ndarray
    gamma: float = 0.005
    lo: float = 1e-3
    hi: float = 0.999
    alpha: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.target = np.asarray(self.target, dtype=np.float64)
        self.alpha = self.target.copy()

    def current(self) -> np.ndarray:
        """Clipped running alphas, forced monotone in the targets' order so bands stay nested."""
        a = np.clip(self.alpha, self.lo, self.hi)
        order = np.argsort(-self.target, kind="stable")
        a[order] = np.minimum.accumulate(a[order])
        return a

    def update(self, miss: np.ndarray) -> None:
        """``miss``: (n_obs, L) booleans, applied sequentially in arrival order."""
        for row in np.atleast_2d(miss):
            self.alpha = self.alpha + self.gamma * (self.target - row.astype(np.float64))
