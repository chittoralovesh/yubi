"""Sovereign benchmark curve (par-yield nodes, linear interpolation, flat extrapolation)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STANDARD_TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40], dtype=np.float64)
MIN_YIELD, MAX_YIELD = -0.05, 0.50


@dataclass(frozen=True)
class BenchmarkCurve:
    tenors: np.ndarray
    yields: np.ndarray

    def __post_init__(self) -> None:
        t = np.asarray(self.tenors, dtype=np.float64)
        y = np.asarray(self.yields, dtype=np.float64)
        if t.ndim != 1 or t.shape != y.shape or t.size < 2:
            raise ValueError("curve needs >= 2 matching 1-D nodes")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
            raise ValueError("curve nodes must be finite")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("curve tenors must be positive and strictly increasing")
        if np.any(y < MIN_YIELD) or np.any(y > MAX_YIELD):
            raise ValueError("curve yields outside sane range")
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "yields", y)

    def yield_at(self, tenor_years) -> np.ndarray:
        return np.interp(np.asarray(tenor_years, dtype=np.float64), self.tenors, self.yields)

    @classmethod
    def nelson_siegel(cls, beta0: float, beta1: float, beta2: float, tau: float,
                      tenors: np.ndarray = STANDARD_TENORS) -> BenchmarkCurve:
        x = tenors / tau
        load = (1 - np.exp(-x)) / x
        return cls(tenors, beta0 + beta1 * load + beta2 * (load - np.exp(-x)))
