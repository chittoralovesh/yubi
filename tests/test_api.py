from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from illiquid_valuation.api import create_app


@pytest.fixture(scope="module")
def client(system):
    return TestClient(create_app(system))


def _payload(system, **kw):
    return {"bond": system.market.universe.terms(3).model_dump(mode="json"),
            "valuation_date": str(system.store.dates[-1]), **kw}


def test_health_and_model_info(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/v1/model").json()
    assert info["levels"] == sorted(info["levels"]) and info["calibration_nodes"]


def test_single_valuation(client, system):
    r = client.post("/v1/valuations", json=_payload(system, confidence_levels=[0.9, 0.5]))
    assert r.status_code == 200
    body = r.json()
    assert [b["level"] for b in body["intervals"]] == [0.5, 0.9]
    b90 = body["intervals"][1]
    assert b90["clean_price_lo"] <= body["clean_price"] <= b90["clean_price_hi"]


def test_batch_valuation_preserves_order(client, system):
    reqs = [_payload(system), {**_payload(system), "bond": system.market.universe.terms(9).model_dump(mode="json")}]
    r = client.post("/v1/valuations/batch", json={"requests": reqs})
    assert r.status_code == 200
    assert [x["isin"] for x in r.json()] == [reqs[0]["bond"]["isin"], reqs[1]["bond"]["isin"]]


@pytest.mark.parametrize("mutate", [
    lambda p: p["bond"].update(coupon_rate=-1),
    lambda p: p["bond"].update(rating="ZZZ"),
    lambda p: p.update(valuation_date="not-a-date"),
    lambda p: p.update(extra_field=1),
])
def test_bad_payloads_are_422(client, system, mutate):
    p = _payload(system)
    mutate(p)
    assert client.post("/v1/valuations", json=p).status_code == 422


def test_no_market_data_is_422(client, system):
    p = _payload(system, valuation_date="2099-01-01")
    p["bond"]["maturity_date"] = "2099-06-01"
    p["bond"]["issue_date"] = "2060-01-01"
    assert client.post("/v1/valuations", json=p).status_code == 422
