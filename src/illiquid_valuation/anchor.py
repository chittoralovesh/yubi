"""Structural anchor: rating/tenor prior plus robust daily market factors.

The learned model never predicts absolute spread levels. It predicts the log-ratio

    z = log(spread) - anchor(rating, tenor, day),
    anchor = cummax_r( level[r] + F[day, bucket(r)] ) + slope * log1p(tenor)

where ``F`` is the median residual of the day's trades in each rating bucket. A
market-wide (multiplicative) regime shift therefore moves the anchor, not the
learned residual -- the trees never have to extrapolate to unseen spread levels.
The cumulative max over ratings makes the anchor monotone in rating every day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .domain import BUCKET_OF_RATING, N_BUCKETS, N_RATINGS


@dataclass(frozen=True)
class StructuralPrior:
    level: np.ndarray       # (N_RATINGS,) non-decreasing log-spread levels
    tenor_slope: float

    def base_log(self, rating, tenor) -> np.ndarray:
        return self.level[np.asarray(rating, dtype=np.int64)] + self.tenor_slope * np.log1p(tenor)

    def rating_levels(self, factors: np.ndarray) -> np.ndarray:
        """Monotone per-rating log level for one day given bucket factors (3,)."""
        return np.maximum.accumulate(self.level + factors[BUCKET_OF_RATING])

    def anchor_log(self, rating, tenor, factors: np.ndarray) -> np.ndarray:
        return self.rating_levels(factors)[np.asarray(rating, dtype=np.int64)] + self.tenor_slope * np.log1p(tenor)

    @classmethod
    def fit(cls, rating: np.ndarray, tenor: np.ndarray, log_spread: np.ndarray, day: np.ndarray,
            n_days: int, min_count: int = 3, ridge: float = 1e-3) -> StructuralPrior:
        """Alternating fit: (levels, slope) by ridge least squares <-> daily bucket factors."""
        rating = np.asarray(rating, dtype=np.int64)
        X = np.zeros((rating.size, N_RATINGS + 1))
        X[np.arange(rating.size), rating] = 1.0
        X[:, -1] = np.log1p(tenor)
        target = log_spread.copy()
        prior = cls(np.zeros(N_RATINGS), 0.0)
        for _ in range(3):
            A = X.T @ X + ridge * np.eye(X.shape[1])
            coef = np.linalg.solve(A, X.T @ target)
            level = coef[:-1].copy()
            seen = np.bincount(rating, minlength=N_RATINGS) > 0
            if not seen.all():  # unseen ratings: interpolate from seen neighbours
                level[~seen] = np.interp(np.flatnonzero(~seen), np.flatnonzero(seen), level[seen])
            prior = cls(np.maximum.accumulate(level), float(coef[-1]))
            resid = log_spread - prior.base_log(rating, tenor)
            F, _ = daily_factors(day, BUCKET_OF_RATING[rating], resid, n_days, min_count)
            target = log_spread - F[day, BUCKET_OF_RATING[rating]]
        return prior


def robust_factor(vals: np.ndarray, prev: float, min_count: int, max_abs: float, shrink: float
                  ) -> tuple[float, bool]:
    """One bucket's factor for one day: gate -> median -> shrink toward yesterday.

    Prints further than ``max_abs`` (log units) from yesterday's level are implausible and
    dropped; the median of the rest is shrunk toward ``prev`` with pseudo-count ``shrink``
    so a thin bucket cannot be dragged by one print. Returns (factor, stale).
    """
    vals = vals[np.abs(vals - prev) <= max_abs]
    if vals.size < min_count:
        return prev, True
    n = vals.size
    return (n * float(np.median(vals)) + shrink * prev) / (n + shrink), False


def daily_factors(day: np.ndarray, bucket: np.ndarray, resid: np.ndarray, n_days: int,
                  min_count: int = 3, max_abs: float = 2.0, shrink: float = 3.0
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Robust bucket factor per day; carried forward when a bucket is too thin.

    Returns ``F`` (n_days, N_BUCKETS) and ``stale`` (same shape, True where carried).
    """
    F = np.zeros((n_days, N_BUCKETS))
    stale = np.ones((n_days, N_BUCKETS), dtype=bool)
    order = np.lexsort((bucket, day))
    key = day[order] * N_BUCKETS + bucket[order]
    vals = resid[order]
    bounds = np.searchsorted(key, np.arange(n_days * N_BUCKETS + 1))
    prev = np.zeros(N_BUCKETS)
    for d in range(n_days):
        for b in range(N_BUCKETS):
            k = d * N_BUCKETS + b
            F[d, b], stale[d, b] = robust_factor(vals[bounds[k]:bounds[k + 1]], prev[b], min_count, max_abs, shrink)
        prev = F[d]
    return F, stale


def factor_for_subset(bucket: np.ndarray, resid: np.ndarray, fallback: np.ndarray, min_count: int = 3,
                      max_abs: float = 2.0, shrink: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Today's factor from the *visible* subset of today's prints (fallback = yesterday)."""
    f = fallback.copy()
    stale = np.ones(N_BUCKETS, dtype=bool)
    for b in range(N_BUCKETS):
        f[b], stale[b] = robust_factor(resid[bucket == b], float(fallback[b]), min_count, max_abs, shrink)
    return f, stale
