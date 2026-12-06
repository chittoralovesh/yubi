"""Boundary validation: hostile or malformed requests never reach the numerical core."""

from __future__ import annotations

import datetime as dt

import pytest
from pydantic import ValidationError

from illiquid_valuation.domain import BondTerms, ValuationRequest

GOOD = {
    "isin": "INE001A07AB1", "issuer_id": "ISS0001", "sector": "NBFC", "rating": "AA",
    "seniority": "SENIOR_SECURED", "coupon_rate": 0.085, "coupon_frequency": 1,
    "issue_date": "2022-01-15", "maturity_date": "2029-01-15", "issue_size_cr": 500,
}


def req(bond=None, **kw):
    return {"bond": bond or GOOD, "valuation_date": "2025-06-02", **kw}


def test_valid_request_parses_and_normalises_levels():
    r = ValuationRequest.model_validate(req(confidence_levels=[0.95, 0.5, 0.95]))
    assert r.confidence_levels == (0.5, 0.95)
    assert r.bond.maturity_date == dt.date(2029, 1, 15)


@pytest.mark.parametrize("patch", [
    {"coupon_rate": float("nan")}, {"coupon_rate": float("inf")}, {"coupon_rate": -0.001},
    {"coupon_rate": 0.31}, {"issue_size_cr": 0}, {"issue_size_cr": -5}, {"issue_size_cr": float("inf")},
    {"rating": "D"}, {"sector": "CRYPTO"}, {"seniority": "EQUITY"}, {"coupon_frequency": 3},
    {"maturity_date": "2022-01-15"}, {"maturity_date": "2090-01-15"}, {"isin": ""},
    {"isin": "'; DROP TABLE bonds;--"}, {"issuer_id": "x" * 40}, {"unexpected": 1},
])
def test_hostile_term_sheets_rejected(patch):
    with pytest.raises(ValidationError):
        BondTerms.model_validate({**GOOD, **patch})


@pytest.mark.parametrize("extra", [
    {"valuation_date": "2021-01-01"},            # before issue
    {"valuation_date": "2029-01-15"},            # on maturity
    {"confidence_levels": [1.0]}, {"confidence_levels": [0.0]}, {"confidence_levels": []},
    {"confidence_levels": [float("nan")]}, {"confidence_levels": [0.1 * i for i in range(1, 10)] + [0.95, 0.99]},
    {"price_hint": 99.0},
])
def test_invalid_requests_rejected(extra):
    with pytest.raises(ValidationError):
        ValuationRequest.model_validate({**req(), **extra})


def test_models_are_immutable():
    b = BondTerms.model_validate(GOOD)
    with pytest.raises(ValidationError):
        b.coupon_rate = 0.5  # type: ignore[misc]
