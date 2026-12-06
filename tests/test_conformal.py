"""Conformal calibration: exact quantile index, finite-sample coverage, nesting, Mondrian, ACI."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from illiquid_valuation.conformal import (
    AdaptiveAlpha,
    MondrianCalibrator,
    conformal_quantile,
    min_calibration_size,
    mondrian_keys,
    studentized_scores,
)


@given(st.lists(st.floats(0, 100), min_size=1, max_size=300), st.floats(0.001, 0.999))
def test_conformal_quantile_is_the_ceil_rank(scores, alpha):
    s = np.sort(np.array(scores))
    q = conformal_quantile(s, alpha)
    k = math.ceil((s.size + 1) * (1 - alpha))
    if k > s.size:
        assert q == math.inf
    else:
        assert q == s[k - 1]
        assert np.mean(s <= q) >= (1 - alpha) * (s.size + 1) / s.size - 1e-12


def test_min_calibration_size_makes_threshold_finite():
    for alpha in (0.5, 0.1, 0.05, 0.01):
        n = min_calibration_size(alpha)
        assert conformal_quantile(np.arange(n, dtype=float), alpha) < math.inf
        assert conformal_quantile(np.arange(n - 1, dtype=float), alpha) == math.inf


@given(st.floats(-5, 5), st.floats(-5, 5), st.floats(0.01, 3), st.floats(0.01, 3), st.floats(0, 4))
def test_score_threshold_equivalent_to_interval_membership(y, m, dlo, dhi, t):
    s = studentized_scores(np.array([y]), np.array([m]), np.array([dlo]), np.array([dhi]))[0]
    inside = (m - t * dlo) <= y <= (m + t * dhi)
    assert s >= 0
    assert (s <= t) == inside or math.isclose(s, t, rel_tol=1e-12)


def _keys(n, rng):
    return mondrian_keys(rng.integers(0, 3, n), rng.integers(0, 3, n), rng.random(n) < 0.3)


def test_finite_sample_marginal_coverage_under_exchangeability():
    """Mean coverage over many independent splits must be >= 1 - alpha (Vovk / Lei et al.)."""
    rng = np.random.default_rng(0)
    alphas = np.array([0.5, 0.2, 0.1, 0.05])
    n_cal, n_test, trials = 400, 400, 200
    cov = np.zeros((trials, alphas.size))
    for k in range(trials):
        scale = rng.gamma(2.0, 1.0, n_cal + n_test)                # heteroscedastic, heavy-ish tails
        s = np.abs(rng.standard_t(4, n_cal + n_test)) * scale
        cal = MondrianCalibrator(min_group_size=10_000).fit(s[:n_cal], _keys(n_cal, rng))  # global only
        t, _, _ = cal.thresholds(_keys(n_test, rng), alphas)
        cov[k] = (s[n_cal:, None] <= t).mean(axis=0)
    mean = cov.mean(axis=0)
    se = cov.std(axis=0, ddof=1) / np.sqrt(trials)
    upper = 1 - alphas + 1 / (n_cal + 1)
    assert np.all(mean >= 1 - alphas - 3 * se)
    assert np.all(mean <= upper + 3 * se)


def test_mondrian_gives_group_conditional_coverage():
    """Two groups with 5x different noise: global calibration fails per group, Mondrian does not."""
    rng = np.random.default_rng(1)
    n = 6000
    g = rng.integers(0, 2, n)
    s = np.abs(rng.normal(0, np.where(g == 1, 5.0, 1.0)))
    keys = mondrian_keys(g, np.zeros(n, int), np.zeros(n, bool))
    cal, test = slice(0, 3000), slice(3000, n)
    mond = MondrianCalibrator(min_group_size=100).fit(s[cal], keys[cal])
    glob = MondrianCalibrator(min_group_size=10**9).fit(s[cal], keys[cal])
    tm, names, _ = mond.thresholds(keys[test], np.array([0.1]))
    tg, _, _ = glob.thresholds(keys[test], np.array([0.1]))
    for grp in (0, 1):
        m = g[test] == grp
        assert abs((s[test][m] <= tm[m, 0]).mean() - 0.9) < 0.025
    assert (s[test][g[test] == 1] <= tg[g[test] == 1, 0]).mean() < 0.85   # global under-covers noisy group
    assert set(names) == {"HG/FRESH_OWN/KNOWN_ISSUER", "MG/FRESH_OWN/KNOWN_ISSUER"}


def test_thin_cells_fall_back_and_bands_stay_nested(rng):
    s = rng.exponential(size=500)
    keys = _keys(500, rng)
    keys[:5] = [2, 2, 1]                           # a 5-row cell: too thin for any level
    cal = MondrianCalibrator(min_group_size=50).fit(s, keys)
    alphas = np.array([0.5, 0.2, 0.1, 0.05, 0.01])
    t, names, sizes = cal.thresholds(np.array([[2, 2, 1], [0, 0, 0]]), alphas)
    assert names[0] != "LG/SPARSE_OR_STALE/NEW_ISSUER" and sizes[0] >= 50
    assert np.all(np.diff(t, axis=1) >= 0)          # nested: higher confidence => wider
    assert np.all(np.isfinite(t))


def test_rejects_non_finite_scores():
    with pytest.raises(ValueError):
        MondrianCalibrator().fit(np.array([1.0, np.nan]), np.zeros((2, 3), int))


def test_aci_widens_after_misses_and_tightens_after_hits():
    aci = AdaptiveAlpha(np.array([0.5, 0.1]), gamma=0.01)
    aci.update(np.ones((10, 2), bool))
    assert np.all(aci.current() < np.array([0.5, 0.1]))   # smaller alpha => wider band
    aci2 = AdaptiveAlpha(np.array([0.5, 0.1]), gamma=0.01)
    aci2.update(np.zeros((10, 2), bool))
    assert np.all(aci2.current() > np.array([0.5, 0.1]))


@given(st.lists(st.booleans(), min_size=2, max_size=400))
def test_aci_alphas_stay_valid_and_ordered(misses):
    aci = AdaptiveAlpha(np.array([0.5, 0.2, 0.1, 0.05, 0.01]), gamma=0.05)
    m = np.array(misses)[:, None] & np.array([True, False, True, False, True])[None, :]
    aci.update(m)
    a = aci.current()
    assert np.all((a >= aci.lo) & (a <= aci.hi))
    assert np.all(np.diff(a) <= 0)   # levels ascending => alphas non-increasing => nested bands
