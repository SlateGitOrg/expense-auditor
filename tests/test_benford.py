import numpy as np
import pytest

from expense_auditor.benford import (
    chi_square,
    classify_mad,
    digit_proportions,
    first_digit_probs,
    first_digits,
    first_two_digits,
    first_two_probs,
    mad,
    second_digit_probs,
    second_digits,
)


def test_first_digit_one_is_log10_two():
    assert first_digit_probs()[0] == pytest.approx(0.30103, abs=1e-5)
    assert first_digit_probs()[0] == pytest.approx(np.log10(2), abs=1e-15)


def test_distributions_sum_to_one():
    assert first_digit_probs().sum() == pytest.approx(1.0, abs=1e-12)
    assert first_two_probs().shape == (90,)
    assert first_two_probs().sum() == pytest.approx(1.0, abs=1e-12)
    assert second_digit_probs().sum() == pytest.approx(1.0, abs=1e-12)


def test_second_digit_zero_probability():
    probs = second_digit_probs()
    assert probs[0] == pytest.approx(0.11968, abs=1e-5)
    assert probs[9] == pytest.approx(0.08500, abs=1e-5)


def test_mad_is_zero_on_exact_proportions():
    expected = first_digit_probs()
    assert mad(expected, expected) == 0.0


@pytest.mark.parametrize(
    ("value", "band"),
    [
        (0.005, "close"),
        (0.010, "acceptable"),
        (0.014, "marginal"),
        (0.020, "nonconformity"),
    ],
)
def test_first_digit_mad_bands(value, band):
    assert classify_mad(value, "first") == band


def test_other_band_tables():
    assert classify_mad(0.001, "first_two") == "close"
    assert classify_mad(0.0030, "first_two") == "nonconformity"
    assert classify_mad(0.009, "second") == "acceptable"


def test_digit_extraction_is_exact_at_powers_of_ten():
    cents = np.array([5, 99, 100, 999, 1000, 100000, 12345, 7499, 7500])
    assert first_digits(cents).tolist() == [5, 9, 1, 9, 1, 1, 1, 7, 7]


def test_second_and_first_two_digits():
    cents = np.array([5, 12345, 1999, 7500, 100])
    assert first_two_digits(cents).tolist() == [50, 12, 19, 75, 10]
    assert second_digits(cents).tolist() == [0, 2, 9, 5, 0]


def test_digit_extraction_rejects_non_positive_amounts():
    with pytest.raises(ValueError):
        first_digits(np.array([0, 5]))


def test_digit_proportions():
    props = digit_proportions(np.array([1, 1, 2, 9]), np.arange(1, 10))
    assert props[0] == 0.5 and props[1] == 0.25 and props[8] == 0.25 and props.sum() == 1.0
    with pytest.raises(ValueError):
        digit_proportions(np.array([]), np.arange(1, 10))


def test_chi_square_matches_scipy_without_pooling():
    from scipy import stats

    obs = np.array([300.0, 170.0, 125.0, 95.0, 80.0, 65.0, 60.0, 55.0, 50.0])
    probs = first_digit_probs()
    stat, df, p = chi_square(obs, probs)
    expected = probs * obs.sum()
    ref = stats.chisquare(obs, expected)
    assert df == 8
    assert stat == pytest.approx(ref.statistic, rel=1e-12)
    assert p == pytest.approx(ref.pvalue, rel=1e-9)


def test_chi_square_pools_sparse_cells():
    probs = first_digit_probs()
    obs = np.array([15.0, 9.0, 5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 0.0])
    stat, df, p = chi_square(obs, probs)
    assert df < 8
    assert 0.0 <= p <= 1.0
    exact = np.round(probs * 1000)
    assert chi_square(exact, probs)[0] == pytest.approx(0.0, abs=0.01)
