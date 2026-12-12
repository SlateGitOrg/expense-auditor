from itertools import product

import numpy as np
import pytest
from scipy import stats

from expense_auditor import poibin


def brute_force_pmf(p):
    out = np.zeros(len(p) + 1)
    for outcome in product([0, 1], repeat=len(p)):
        prob = 1.0
        for bit, pi in zip(outcome, p, strict=True):
            prob *= pi if bit else 1.0 - pi
        out[sum(outcome)] += prob
    return out


@pytest.mark.parametrize("n", [1, 2, 5, 8, 12])
def test_matches_brute_force_enumeration(n):
    rng = np.random.default_rng(n)
    p = rng.random(n)
    assert np.allclose(poibin.pmf(p), brute_force_pmf(p), rtol=0, atol=1e-12)


def test_equals_binomial_when_probabilities_are_equal():
    p = np.full(40, 0.07)
    for k in (0, 1, 3, 8, 15):
        assert poibin.sf(k, p) == pytest.approx(stats.binom.sf(k - 1, 40, 0.07), rel=1e-10)


def test_tail_boundaries():
    p = np.array([0.2, 0.5, 0.9])
    assert poibin.sf(0, p) == 1.0
    assert poibin.sf(-3, p) == 1.0
    assert poibin.sf(4, p) == 0.0
    assert poibin.sf(3, p) == pytest.approx(0.2 * 0.5 * 0.9, rel=1e-12)


def test_deep_tail_keeps_relative_precision():
    p = np.full(100, 0.01)
    assert poibin.sf(30, p) == pytest.approx(stats.binom.sf(29, 100, 0.01), rel=1e-9)
    assert poibin.sf(30, p) < 1e-30


def test_empty_and_degenerate_inputs():
    assert poibin.pmf(np.array([])).tolist() == [1.0]
    assert poibin.pmf(np.array([0.0, 1.0])).tolist() == [0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        poibin.pmf(np.array([0.5, 1.5]))
    with pytest.raises(ValueError):
        poibin.pmf(np.array([[0.5]]))
