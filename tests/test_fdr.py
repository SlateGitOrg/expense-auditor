import numpy as np
import pytest

from expense_auditor.fdr import benjamini_hochberg


def test_documented_example_rejects_only_the_first():
    reject, adjusted = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.20]), 0.05)
    assert reject.tolist() == [True, False, False, False]
    assert adjusted == pytest.approx([0.04, 4 * 0.04 / 3, 4 * 0.04 / 3, 0.20])


def test_adjusted_p_values_are_monotone_in_raw_p():
    rng = np.random.default_rng(3)
    p = rng.random(500) ** 3
    _, adjusted = benjamini_hochberg(p, 0.1)
    order = np.argsort(p, kind="stable")
    assert np.all(np.diff(adjusted[order]) >= -1e-15)
    assert adjusted.max() <= 1.0 and np.all(adjusted >= p)


def test_step_up_rejects_everything_below_the_largest_passing_rank():
    p = np.array([0.001, 0.026, 0.027, 0.028, 0.90])
    reject, _ = benjamini_hochberg(p, 0.05)
    assert reject.tolist() == [True, True, True, True, False]


def test_no_rejections_and_empty_input():
    reject, adjusted = benjamini_hochberg(np.array([0.5, 0.7, 0.9]), 0.05)
    assert not reject.any() and adjusted.max() <= 1.0
    reject, adjusted = benjamini_hochberg(np.array([]), 0.05)
    assert reject.size == 0 and adjusted.size == 0


def test_rejects_invalid_p_values():
    with pytest.raises(ValueError):
        benjamini_hochberg(np.array([0.2, 1.2]), 0.05)


def test_controls_false_discoveries_under_the_global_null():
    rng = np.random.default_rng(11)
    false_runs = sum(benjamini_hochberg(rng.random(1000), 0.05)[0].any() for _ in range(200))
    assert false_runs / 200 <= 0.12
