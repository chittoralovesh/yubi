"""Columnar (struct-of-arrays) instrument containers.

``Universe`` is the registry of instruments the market-data store knows about.
``BondBatch`` is what the engine values: it can come from the universe (backtests)
or from validated ``BondTerms`` (API) -- including instruments never seen before,
which simply carry ``bond_idx == -1`` / ``issuer_code == -1``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .domain import (
    RATING_ORD,
    RATINGS,
    SECTOR_CODE,
    SECTORS,
    SENIORITIES,
    SENIORITY_ORD,
    BondTerms,
    rating_bucket,
)


@dataclass(frozen=True)
class Universe:
    isin: np.ndarray            # (n,) str
    issuer_code: np.ndarray     # (n,) int
    issuer_ids: np.ndarray      # (n_issuers,) str
    sector: np.ndarray
    rating: np.ndarray
    seniority: np.ndarray
    coupon: np.ndarray
    freq: np.ndarray
    issue_date: np.ndarray      # datetime64[D]
    maturity: np.ndarray        # datetime64[D]
    issue_size: np.ndarray

    def __len__(self) -> int:
        return int(self.isin.shape[0])

    @property
    def bucket(self) -> np.ndarray:
        return rating_bucket(self.rating)

    def terms(self, i: int) -> BondTerms:
        return BondTerms(
            isin=str(self.isin[i]),
            issuer_id=str(self.issuer_ids[self.issuer_code[i]]),
            sector=SECTORS[int(self.sector[i])],
            rating=RATINGS[int(self.rating[i])],
            seniority=SENIORITIES[int(self.seniority[i])],
            coupon_rate=float(self.coupon[i]),
            coupon_frequency=int(self.freq[i]),
            issue_date=self.issue_date[i].astype(object),
            maturity_date=self.maturity[i].astype(object),
            issue_size_cr=float(self.issue_size[i]),
        )

    def batch(self, idx: np.ndarray) -> BondBatch:
        idx = np.asarray(idx, dtype=np.int64)
        return BondBatch(
            isin=self.isin[idx],
            bond_idx=idx,
            issuer_code=self.issuer_code[idx],
            sector=self.sector[idx],
            rating=self.rating[idx],
            seniority=self.seniority[idx],
            coupon=self.coupon[idx],
            freq=self.freq[idx],
            issue_date=self.issue_date[idx],
            maturity=self.maturity[idx],
            issue_size=self.issue_size[idx],
        )


@dataclass(frozen=True)
class BondBatch:
    isin: np.ndarray
    bond_idx: np.ndarray        # index into the store's universe, -1 if unknown
    issuer_code: np.ndarray     # -1 if issuer unknown to the market-data store
    sector: np.ndarray
    rating: np.ndarray
    seniority: np.ndarray
    coupon: np.ndarray
    freq: np.ndarray
    issue_date: np.ndarray
    maturity: np.ndarray
    issue_size: np.ndarray

    def __len__(self) -> int:
        return int(self.isin.shape[0])

    @property
    def bucket(self) -> np.ndarray:
        return rating_bucket(self.rating)

    @classmethod
    def from_terms(cls, terms: Sequence[BondTerms], isin_index: Mapping[str, int],
                   issuer_index: Mapping[str, int]) -> BondBatch:
        return cls(
            isin=np.array([t.isin for t in terms], dtype=object),
            bond_idx=np.array([isin_index.get(t.isin, -1) for t in terms], dtype=np.int64),
            issuer_code=np.array([issuer_index.get(t.issuer_id, -1) for t in terms], dtype=np.int64),
            sector=np.array([SECTOR_CODE[t.sector] for t in terms], dtype=np.int64),
            rating=np.array([RATING_ORD[t.rating] for t in terms], dtype=np.int64),
            seniority=np.array([SENIORITY_ORD[t.seniority] for t in terms], dtype=np.int64),
            coupon=np.array([t.coupon_rate for t in terms], dtype=np.float64),
            freq=np.array([t.coupon_frequency for t in terms], dtype=np.int64),
            issue_date=np.array([t.issue_date for t in terms], dtype="datetime64[D]"),
            maturity=np.array([t.maturity_date for t in terms], dtype="datetime64[D]"),
            issue_size=np.array([t.issue_size_cr for t in terms], dtype=np.float64),
        )

    def replace(self, **changes) -> BondBatch:
        fields = {k: getattr(self, k) for k in self.__dataclass_fields__}
        fields.update(changes)
        return BondBatch(**fields)
