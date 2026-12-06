"""Typed, immutable configuration for every stage of the pipeline.

All randomness flows from the seeds declared here, so a given config is a
complete, reproducible specification of a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_LEVELS: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95, 0.99)


@dataclass(frozen=True)
class SimulationConfig:
    """Synthetic market: issuers, bonds, sovereign curve, latent spreads, trade tape."""

    seed: int = 20261205
    n_issuers: int = 90
    bonds_per_issuer: tuple[int, int] = (2, 14)
    n_days: int = 320
    warmup_days: int = 20          # history-only days, never used as labelled rows
    train_end: int = 200           # [warmup, train_end)   -> model fit
    cal_end: int = 250             # [train_end, cal_end)  -> conformal calibration
    regime_shift_day: int = 285    # inside the test window [cal_end, n_days)
    shift_log_jump: tuple[float, float, float] = (0.15, 0.30, 0.45)  # per rating bucket
    shift_vol_mult: float = 1.6
    holdout_issuer_frac: float = 0.15
    fat_finger_prob: float = 0.004


@dataclass(frozen=True)
class MarketConfig:
    """Peer-evidence windows (in business days) and robust-statistics knobs."""

    issuer_window: int = 20
    sector_window: int = 5
    own_lookback: int = 90
    own_max_trades: int = 3
    fresh_own_days: int = 10
    min_factor_trades: int = 3
    mad_k: float = 4.0
    mad_floor: float = 0.05
    factor_shrink: float = 3.0      # pseudo-count shrinking a thin day's factor toward yesterday
    max_abs_z: float = 2.0          # hard plausibility gate: |log(print / anchor)| beyond => dropped


@dataclass(frozen=True)
class ModelConfig:
    max_iter: int = 120
    learning_rate: float = 0.08
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 50
    l2_regularization: float = 1.0
    quantile_lo: float = 0.10
    quantile_hi: float = 0.90
    min_half_width: float = 0.01     # log-spread units (~1% of spread)
    winsor_k: float = 6.0            # median-model target clipped at median +/- k * MAD
    random_state: int = 7


@dataclass(frozen=True)
class CalibrationConfig:
    levels: tuple[float, ...] = DEFAULT_LEVELS
    min_group_size: int = 150
    ood_inflation: float = 1.5
    aci_gamma: float = 0.005
    online_window_days: int = 50
    calibration_issuer_frac: float = 0.15   # issuers reserved for calibration only
    spread_floor_bps: float = 1.0
    spread_cap_bps: float = 5000.0


@dataclass(frozen=True)
class DatasetConfig:
    folds: int = 5                    # cross-fitting folds per day (leave-fold-out snapshots)
    missing_quote_frac: float = 0.20  # augmentation: own history suppressed
    stale_market_frac: float = 0.10   # augmentation: market data lagged
    max_market_lag: int = 10
    seed: int = 11


@dataclass(frozen=True)
class BenchConfig:
    single_requests: int = 1000
    batch_sizes: tuple[int, ...] = (1, 10, 100, 1000)
    batch_repeats: int = 5
    dynamic_requests: int = 150
    seed: int = 3


@dataclass(frozen=True)
class PipelineConfig:
    sim: SimulationConfig = field(default_factory=SimulationConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    calib: CalibrationConfig = field(default_factory=CalibrationConfig)
    data: DatasetConfig = field(default_factory=DatasetConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    time_budget_s: float = 180.0

    @classmethod
    def small(cls) -> PipelineConfig:
        """Fast configuration used by the test-suite (same code paths, smaller data)."""
        return cls(
            sim=SimulationConfig(
                n_issuers=40, n_days=170, warmup_days=15, train_end=100, cal_end=135,
                regime_shift_day=150,
            ),
            model=ModelConfig(max_iter=60),
            calib=CalibrationConfig(min_group_size=60),
            bench=BenchConfig(single_requests=50, batch_sizes=(1, 100), batch_repeats=2,
                              dynamic_requests=20),
        )
