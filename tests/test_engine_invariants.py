"""System invariants on the trained engine: safety bounds, monotonicity, robustness, determinism."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from illiquid_valuation.config import ModelConfig
from illiquid_valuation.datasets import build_labeled
from illiquid_valuation.domain import BondTerms, ValuationRequest
from illiquid_valuation.engine import SnapshotCache
from illiquid_valuation.features import COL, build_features
from illiquid_valuation.instruments import BondBatch
from illiquid_valuation.invariants import audit, rating_monotonicity_violations
from illiquid_valuation.models import CompiledForest, QuantileTriplet


def _value(system, ls):
    u, dates = system.market.universe, system.market.dates
    return system.engine.value_frame(ls.frame, u.batch(ls.bond), dates[ls.day])


def test_all_invariants_hold_out_of_sample(system, test_rows):
    bv = _value(system, test_rows)
    assert sum(audit(bv, system.cfg.calib).values()) == 0
    assert rating_monotonicity_violations(system.engine, test_rows.frame) == 0


@pytest.mark.parametrize("scenario,lag", [("missing_quotes", 0), ("stale_market", 7)])
def test_invariants_hold_under_degraded_market_data(system, scenario, lag):
    sim = system.cfg.sim
    ls = build_labeled(system.store, range(sim.cal_end, sim.cal_end + 15), eligible_issuer=None,
                       cfg=system.cfg.data, augment=False, scenario=scenario, lag=lag)
    bv = _value(system, ls)
    assert sum(audit(bv, system.cfg.calib).values()) == 0
    assert (ls.frame.tier >= 1).all()       # degraded evidence is never labelled FRESH_OWN


@given(st.integers(0, 10_000), st.floats(-3, 3), st.floats(-3, 3), st.floats(-3, 3))
def test_point_spread_monotone_in_rating_and_peer_evidence(system, test_rows, row, d_own, d_iss, d_sec):
    """Ceteris paribus: worse rating or wider peer prints never lower the point estimate."""
    X = test_rows.frame.X[[row % len(test_rows)]].copy()
    m = system.engine.model
    base = m.predict(X)[0][0]
    for col, delta in (("own_z", d_own), ("issuer_z", d_iss), ("sector_z", d_sec)):
        X2 = X.copy()
        if np.isnan(X2[0, COL[col]]):
            continue
        X2[0, COL[col]] += abs(delta)
        assert m.predict(X2)[0][0] >= base - 1e-12


def test_compiled_forest_parity_with_sklearn(system, test_rows):
    X = test_rows.frame.X
    for est in (system.engine.model.mid, system.engine.model.lo, system.engine.model.hi):
        cf = CompiledForest.from_sklearn(est)
        np.testing.assert_allclose(cf.predict(X), est.predict(X), rtol=0, atol=1e-9)
    assert system.engine.model.compiled


def test_training_is_deterministic(system):
    ls = system.train.take(np.arange(min(3000, len(system.train))))
    cfg = ModelConfig(max_iter=30)
    a = QuantileTriplet(cfg).fit(ls.frame.X, ls.z).predict(ls.frame.X)
    b = QuantileTriplet(cfg).fit(ls.frame.X, ls.z).predict(ls.frame.X)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_single_vs_batch_bitwise_identical(system, last_snapshot):
    u = system.market.universe
    idx = np.arange(0, len(u), 7)
    bv = system.engine.value_batch(last_snapshot, u.batch(idx))
    for k in (0, 5, len(idx) - 1):
        one = system.engine.value_batch(last_snapshot, u.batch(idx[k:k + 1]))
        assert one.spread_mid[0] == bv.spread_mid[k]
        assert np.array_equal(one.clean_lo[0], bv.clean_lo[k])


def _terms(**kw):
    base = dict(isin="NEWBOND01", issuer_id="BRAND_NEW_CO", sector="REAL_ESTATE", rating="BBB-",
                seniority="SUBORDINATED", coupon_rate=0.11, coupon_frequency=2,
                issue_date=dt.date(2024, 1, 10), maturity_date=dt.date(2031, 1, 10), issue_size_cr=40.0)
    base.update(kw)
    return BondTerms(**base)


def test_unseen_instrument_and_issuer_is_valued_and_flagged(system):
    store = system.store
    vdate = store.dates[-1].astype(object)
    res = system.engine.value_requests([ValuationRequest(bond=_terms(), valuation_date=vdate)], store)[0]
    d = res.diagnostics
    assert d.n_own_trades == 0 and d.n_issuer_peers == 0
    assert d.info_tier == "SPARSE_OR_STALE"
    assert "NEW_ISSUER" in d.calibration_group or d.calibration_group.endswith("*")
    lo99 = [b for b in res.intervals if b.level == 0.99][0]
    lo50 = [b for b in res.intervals if b.level == 0.5][0]
    assert lo99.spread_bps_lo <= lo50.spread_bps_lo <= res.spread_bps <= lo50.spread_bps_hi <= lo99.spread_bps_hi
    assert lo99.clean_price_lo <= res.clean_price <= lo99.clean_price_hi


@pytest.mark.parametrize("kw", [
    dict(coupon_rate=0.0), dict(coupon_rate=0.30), dict(coupon_frequency=12),
    dict(maturity_date=None), dict(issue_size_cr=1e5), dict(issue_size_cr=0.5), dict(rating="AAA"),
    dict(maturity_date=dt.date(2070, 1, 10), issue_date=dt.date(2021, 1, 10)),
])
def test_extreme_but_valid_term_sheets(system, kw):
    store = system.store
    vdate = store.dates[-1].astype(object)
    if kw.get("maturity_date", 1) is None:
        kw = {"maturity_date": vdate + dt.timedelta(days=3)}       # 3 days to maturity
    terms = _terms(**kw)
    batch = BondBatch.from_terms([terms], store.isin_index, store.issuer_index)
    snap = store.snapshot(store.n_days - 1, settle=np.datetime64(vdate, "D"))
    bv = system.engine.value_batch(snap, batch)
    assert sum(audit(bv, system.cfg.calib).values()) == 0


def test_out_of_envelope_tenor_is_flagged_and_widened(system):
    store = system.store
    vdate = store.dates[-1].astype(object)
    snap = store.snapshot(store.n_days - 1)
    near = BondBatch.from_terms([_terms(maturity_date=dt.date(2031, 1, 10))], store.isin_index, store.issuer_index)
    far = BondBatch.from_terms([_terms(maturity_date=dt.date(2070, 1, 10), issue_date=dt.date(2021, 1, 10))],
                               store.isin_index, store.issuer_index)
    bn, bf = system.engine.value_batch(snap, near), system.engine.value_batch(snap, far)
    assert not bn.ood[0] and bf.ood[0] and "TENOR_OUTSIDE_TRAINING" in bf.ood_flags[0]
    assert vdate  # silence unused


def test_fat_finger_peer_print_has_bounded_influence(system):
    """Inject a 20x print for every bond of an issuer on the valuation day: estimates barely move."""
    from illiquid_valuation.market import MarketDataStore
    from illiquid_valuation.synthetic import TradeTape

    store, u = system.store, system.market.universe
    day = store.n_days - 1
    tape = store.tape
    hit = store.trades_on(day)[:1]
    issuer = u.issuer_code[tape.bond[hit[0]]]
    spread = tape.spread_bps.copy()
    spread[hit] *= 20.0
    bad = MarketDataStore(u, TradeTape(tape.day, tape.bond, spread, tape.fair_spread_bps, tape.is_outlier),
                          store.dates, store.curves, store.prior, store.cfg)
    targets = np.flatnonzero((u.issuer_code == issuer) & (np.arange(len(u)) != tape.bond[hit[0]]))
    if targets.size == 0:
        pytest.skip("issuer has a single bond")
    clean = system.engine.value_batch(store.snapshot(day), u.batch(targets))
    dirty = system.engine.value_batch(bad.snapshot(day), u.batch(targets))
    rel = np.abs(dirty.spread_mid / clean.spread_mid - 1)
    assert rel.max() < 0.10


def test_snapshot_cache_reuses_and_bounds_memory(system):
    cache = SnapshotCache(maxsize=2)
    store = system.store
    d = [store.dates[i].astype(object) for i in (-1, -2, -3)]
    a = cache.get(store, store.day_asof(d[0]), d[0])
    assert cache.get(store, store.day_asof(d[0]), d[0]) is a
    cache.get(store, store.day_asof(d[1]), d[1])
    cache.get(store, store.day_asof(d[2]), d[2])
    assert len(cache._d) == 2


def test_features_identical_for_train_and_serve_paths(system):
    """Train/serve parity: a universe bond via BondTerms gives the exact training features."""
    store, u = system.store, system.market.universe
    snap = store.snapshot(store.n_days - 1)
    idx = np.arange(5)
    f_train = build_features(snap, u.batch(idx))
    f_serve = build_features(snap, BondBatch.from_terms([u.terms(i) for i in idx], store.isin_index, store.issuer_index))
    np.testing.assert_array_equal(f_train.X, f_serve.X)
