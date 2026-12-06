import numpy as np
import pytest

from illiquid_valuation.curve import BenchmarkCurve


def test_interpolation_and_flat_extrapolation():
    c = BenchmarkCurve(np.array([1.0, 5.0, 10.0]), np.array([0.06, 0.07, 0.072]))
    assert c.yield_at(3.0) == pytest.approx(0.065)
    assert c.yield_at(0.1) == pytest.approx(0.06)
    assert c.yield_at(40.0) == pytest.approx(0.072)


@pytest.mark.parametrize("tenors,yields", [
    ([1.0, 1.0], [0.05, 0.06]),          # not strictly increasing
    ([0.0, 1.0], [0.05, 0.06]),          # non-positive tenor
    ([1.0, 2.0], [0.05, np.nan]),        # non-finite
    ([1.0, 2.0], [0.05, 0.9]),           # absurd level
    ([1.0], [0.05]),                     # too few nodes
])
def test_invalid_curves_rejected(tenors, yields):
    with pytest.raises(ValueError):
        BenchmarkCurve(np.array(tenors), np.array(yields))
