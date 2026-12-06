"""Conditional median + quantile gradient-boosted models on the anchor-relative target.

Three ``HistGradientBoostingRegressor`` models share monotone constraints (rating,
seniority, issue size, peer evidence), native NaN handling and native categorical
splits. Early stopping is disabled so fitting is a deterministic function of
(data, seed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import ModelConfig
from .features import MONOTONIC_CST

PARITY_ATOL = 1e-9


def _make(cfg: ModelConfig, loss: str, quantile: float | None = None) -> HistGradientBoostingRegressor:
    kw = dict(
        loss=loss, max_iter=cfg.max_iter, learning_rate=cfg.learning_rate,
        max_leaf_nodes=cfg.max_leaf_nodes, min_samples_leaf=cfg.min_samples_leaf,
        l2_regularization=cfg.l2_regularization, categorical_features=None,
        monotonic_cst=list(MONOTONIC_CST), early_stopping=False, random_state=cfg.random_state,
    )
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


@dataclass(frozen=True)
class CompiledForest:
    """A fitted HGBR flattened into padded (trees x nodes) arrays.

    sklearn's ``predict`` pays a per-tree dispatch cost (~30 us/tree, thread-pool spin-up),
    which dominates single-instrument latency. Here every tree is walked simultaneously
    with a fixed number of vectorised gather steps (= max depth). Parity with sklearn is
    verified at compile time; on any mismatch the caller falls back to sklearn.
    """

    feature: np.ndarray
    threshold: np.ndarray
    missing_left: np.ndarray
    left: np.ndarray
    right: np.ndarray
    is_leaf: np.ndarray
    value: np.ndarray
    baseline: float
    depth: int

    @classmethod
    def from_sklearn(cls, model: HistGradientBoostingRegressor) -> CompiledForest:
        trees = [it[0].nodes for it in model._predictors]
        if any(np.any(t["is_categorical"]) for t in trees):
            raise ValueError("categorical splits are not supported by the compiled predictor")
        T, N = len(trees), max(t.shape[0] for t in trees)
        out = {k: np.zeros((T, N), dtype=d) for k, d in (
            ("feature", np.int64), ("threshold", np.float64), ("missing_left", bool), ("left", np.int64),
            ("right", np.int64), ("is_leaf", bool), ("value", np.float64))}
        out["is_leaf"][:] = True
        for i, t in enumerate(trees):
            n = t.shape[0]
            out["feature"][i, :n] = t["feature_idx"]
            out["threshold"][i, :n] = t["num_threshold"]
            out["missing_left"][i, :n] = t["missing_go_to_left"].astype(bool)
            out["left"][i, :n] = t["left"]
            out["right"][i, :n] = t["right"]
            out["is_leaf"][i, :n] = t["is_leaf"].astype(bool)
            out["value"][i, :n] = t["value"]
        depth = int(max(int(t["depth"].max()) for t in trees)) + 1
        return cls(**out, baseline=float(np.ravel(model._baseline_prediction)[0]), depth=depth)

    def __post_init__(self) -> None:
        # Flatten to 1-D node arrays with global child ids: one contiguous gather per step.
        T, N = self.feature.shape
        off = (np.arange(T) * N)[:, None]
        flat = {
            "_f": self.feature.ravel(), "_t": self.threshold.ravel(), "_m": self.missing_left.ravel(),
            "_l": (self.left + off).ravel(), "_r": (self.right + off).ravel(), "_leaf": self.is_leaf.ravel(),
            "_v": self.value.ravel(), "_root": off.ravel(),
        }
        for k, v in flat.items():
            object.__setattr__(self, k, v)

    def predict(self, X: np.ndarray, chunk: int = 1024) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, d = X.shape
        out = np.empty(n)
        for s in range(0, n, chunk):
            Xc = X[s:s + chunk].ravel()
            m = min(chunk, n - s)
            node = np.broadcast_to(self._root, (m, self._root.size)).copy()
            base = (np.arange(m) * d)[:, None]
            for _ in range(self.depth):
                leaf = self._leaf[node]
                if leaf.all():
                    break
                x = Xc[base + self._f[node]]
                go_left = np.where(np.isnan(x), self._m[node], x <= self._t[node])
                node = np.where(leaf, node, np.where(go_left, self._l[node], self._r[node]))
            out[s:s + m] = self.baseline + self._v[node].sum(axis=1)
        return out


def compile_or_fallback(model: HistGradientBoostingRegressor, X_check: np.ndarray):
    """Return a fast predictor proven identical to ``model.predict`` on ``X_check``."""
    try:
        cf = CompiledForest.from_sklearn(model)
    except (AttributeError, KeyError, ValueError):  # pragma: no cover - sklearn internals changed
        return model.predict
    if np.max(np.abs(cf.predict(X_check) - model.predict(X_check))) > PARITY_ATOL:  # pragma: no cover
        return model.predict
    return cf.predict


@dataclass
class QuantileTriplet:
    cfg: ModelConfig

    def __post_init__(self) -> None:
        # Squared loss keeps sklearn's monotone-constraint guarantee intact (the L1 / quantile
        # losses re-estimate leaf values after growing each tree, which can break it).
        # Robustness to fat-finger labels comes from winsorising the target instead.
        self.mid = _make(self.cfg, "squared_error")
        self.lo = _make(self.cfg, "quantile", self.cfg.quantile_lo)
        self.hi = _make(self.cfg, "quantile", self.cfg.quantile_hi)

    def fit(self, X: np.ndarray, y: np.ndarray) -> QuantileTriplet:
        if np.any(~np.isfinite(y)):
            raise ValueError("training targets must be finite")
        med = float(np.median(y))
        mad = 1.4826 * float(np.median(np.abs(y - med)))
        self.clip_ = (med - self.cfg.winsor_k * mad, med + self.cfg.winsor_k * mad)
        self.mid.fit(X, np.clip(y, *self.clip_))
        self.lo.fit(X, y)
        self.hi.fit(X, y)
        check = X[:: max(1, X.shape[0] // 2000)]
        self._fast = tuple(compile_or_fallback(m, check) for m in (self.mid, self.lo, self.hi))
        self.compiled = all(f.__self__.__class__ is CompiledForest for f in self._fast)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (median, lower half-width, upper half-width); widths floored, never crossing."""
        f_mid, f_lo, f_hi = self._fast
        mid, lo, hi = f_mid(X), f_lo(X), f_hi(X)
        floor = self.cfg.min_half_width
        d_lo = np.maximum(mid - np.minimum(lo, hi), floor)
        d_hi = np.maximum(np.maximum(lo, hi) - mid, floor)
        return mid, d_lo, d_hi
