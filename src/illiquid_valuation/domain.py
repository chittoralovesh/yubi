"""Domain vocabulary and the validated request/response contract.

Every value that crosses the service boundary is a frozen pydantic model with
``extra="forbid"`` and ``allow_inf_nan=False``: malformed, non-finite or
out-of-domain inputs are rejected *before* they reach any numerical code.
"""

from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import DEFAULT_LEVELS


class Rating(str, Enum):
    AAA = "AAA"
    AA_PLUS = "AA+"
    AA = "AA"
    AA_MINUS = "AA-"
    A_PLUS = "A+"
    A = "A"
    A_MINUS = "A-"
    BBB_PLUS = "BBB+"
    BBB = "BBB"
    BBB_MINUS = "BBB-"
    BB_PLUS = "BB+"
    BB = "BB"


class Sector(str, Enum):
    BANK = "BANK"
    NBFC = "NBFC"
    INFRA = "INFRA"
    MANUFACTURING = "MANUFACTURING"
    ENERGY = "ENERGY"
    REAL_ESTATE = "REAL_ESTATE"
    PSU = "PSU"


class Seniority(str, Enum):
    SECURED = "SENIOR_SECURED"
    UNSECURED = "SENIOR_UNSECURED"
    SUBORDINATED = "SUBORDINATED"


RATINGS: tuple[Rating, ...] = tuple(Rating)
SECTORS: tuple[Sector, ...] = tuple(Sector)
SENIORITIES: tuple[Seniority, ...] = tuple(Seniority)
RATING_ORD = {r: i for i, r in enumerate(RATINGS)}
SECTOR_CODE = {s: i for i, s in enumerate(SECTORS)}
SENIORITY_ORD = {s: i for i, s in enumerate(SENIORITIES)}
N_RATINGS = len(RATINGS)

BUCKET_NAMES: tuple[str, ...] = ("HG", "MG", "LG")      # AAA..AA- | A+..A- | BBB+..BB
BUCKET_OF_RATING = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int64)
N_BUCKETS = len(BUCKET_NAMES)

TIER_NAMES: tuple[str, ...] = ("FRESH_OWN", "PEER_EVIDENCE", "SPARSE_OR_STALE")
N_TIERS = len(TIER_NAMES)

MAX_TENOR_YEARS = 50.0
_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,31}$"
_STRICT = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


def rating_bucket(rating_ord: np.ndarray | int) -> np.ndarray:
    return BUCKET_OF_RATING[np.asarray(rating_ord, dtype=np.int64)]


class BondTerms(BaseModel):
    """Static term sheet of a fixed-coupon bullet bond (price quoted per 100 face)."""

    model_config = _STRICT

    isin: str = Field(pattern=_ID_PATTERN)
    issuer_id: str = Field(pattern=_ID_PATTERN)
    sector: Sector
    rating: Rating
    seniority: Seniority
    coupon_rate: float = Field(ge=0.0, le=0.30, description="Annual coupon, decimal")
    coupon_frequency: Literal[1, 2, 4, 12] = 1
    issue_date: dt.date
    maturity_date: dt.date
    issue_size_cr: float = Field(gt=0.0, le=1.0e6, description="Issue size, INR crore")

    @model_validator(mode="after")
    def _check_dates(self) -> BondTerms:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if (self.maturity_date - self.issue_date).days > int(366 * MAX_TENOR_YEARS):
            raise ValueError(f"original tenor exceeds {MAX_TENOR_YEARS:.0f} years")
        return self


class ValuationRequest(BaseModel):
    model_config = _STRICT

    bond: BondTerms
    valuation_date: dt.date
    confidence_levels: tuple[float, ...] = DEFAULT_LEVELS

    @field_validator("confidence_levels")
    @classmethod
    def _check_levels(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if not 1 <= len(v) <= 10:
            raise ValueError("between 1 and 10 confidence levels required")
        if any(not (0.0 < x < 1.0) for x in v):
            raise ValueError("confidence levels must lie strictly inside (0, 1)")
        return tuple(sorted(set(v)))

    @model_validator(mode="after")
    def _check_dates(self) -> ValuationRequest:
        if self.valuation_date < self.bond.issue_date:
            raise ValueError("valuation_date precedes issue_date")
        if self.valuation_date >= self.bond.maturity_date:
            raise ValueError("bond has matured on or before valuation_date")
        return self


class BatchValuationRequest(BaseModel):
    model_config = _STRICT

    requests: list[ValuationRequest] = Field(min_length=1, max_length=10_000)


class IntervalBand(BaseModel):
    model_config = ConfigDict(frozen=True)

    level: float
    spread_bps_lo: float
    spread_bps_hi: float
    yield_lo: float
    yield_hi: float
    clean_price_lo: float
    clean_price_hi: float


class Diagnostics(BaseModel):
    model_config = ConfigDict(frozen=True)

    info_tier: str
    calibration_group: str
    calibration_n: int
    n_own_trades: int
    days_since_own_trade: int | None
    n_issuer_peers: int
    n_sector_peers: int
    anchor_stale: bool
    ood_flags: list[str]
    interval_saturated: bool


class ValuationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    isin: str
    valuation_date: dt.date
    market_date: dt.date
    benchmark_yield: float
    spread_bps: float
    yield_to_maturity: float
    clean_price: float
    dirty_price: float
    accrued_interest: float
    modified_duration: float
    dv01: float
    intervals: list[IntervalBand]
    diagnostics: Diagnostics
