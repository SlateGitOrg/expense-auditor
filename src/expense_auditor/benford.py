"""Benford expected distributions, conformity measures and digit extraction."""

from __future__ import annotations

import numpy as np
from scipy import stats

# Nigrini's mean-absolute-deviation bands: upper bounds of close / acceptable / marginal.
MAD_BANDS: dict[str, tuple[float, float, float]] = {
    "first": (0.006, 0.012, 0.015),
    "first_two": (0.0012, 0.0018, 0.0022),
    "second": (0.008, 0.010, 0.012),
}
BAND_LABELS = ("close", "acceptable", "marginal", "nonconformity")

_POWERS = 10 ** np.arange(0, 19, dtype=np.int64)


def first_digit_probs() -> np.ndarray:
    """P(first digit = d) for d = 1..9: log10(1 + 1/d)."""
    d = np.arange(1, 10)
    return np.log10(1.0 + 1.0 / d)


def first_two_probs() -> np.ndarray:
    """P(first two digits = dd) for dd = 10..99: log10(1 + 1/dd)."""
    dd = np.arange(10, 100)
    return np.log10(1.0 + 1.0 / dd)


def second_digit_probs() -> np.ndarray:
    """P(second digit = d) for d = 0..9, summed over every first digit."""
    d1 = np.arange(1, 10)[:, None]
    d2 = np.arange(0, 10)[None, :]
    return np.log10(1.0 + 1.0 / (10 * d1 + d2)).sum(axis=0)


def _exponent(values: np.ndarray) -> np.ndarray:
    """Exact floor(log10(v)) for positive integers, with no float rounding at powers of 10."""
    v = np.asarray(values, dtype=np.int64)
    if np.any(v <= 0):
        raise ValueError("digit extraction needs strictly positive integer amounts")
    return np.searchsorted(_POWERS, v, side="right") - 1


def first_digits(amount_cents: np.ndarray) -> np.ndarray:
    """Leading significant digit (1..9) of each amount given in integer cents."""
    v = np.asarray(amount_cents, dtype=np.int64)
    return v // _POWERS[_exponent(v)]


def second_digits(amount_cents: np.ndarray) -> np.ndarray:
    """Second significant digit (0..9); a one-digit amount has a second digit of 0."""
    v = np.asarray(amount_cents, dtype=np.int64)
    e = _exponent(v)
    shifted = np.where(e >= 1, v // _POWERS[np.maximum(e - 1, 0)], v * 10)
    return shifted % 10


def first_two_digits(amount_cents: np.ndarray) -> np.ndarray:
    """First two significant digits (10..99); one-digit amounts are padded with a zero."""
    v = np.asarray(amount_cents, dtype=np.int64)
    e = _exponent(v)
    return np.where(e >= 1, v // _POWERS[np.maximum(e - 1, 0)], v * 10)


def digit_proportions(digits: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Observed proportion of each value in ``support`` among ``digits``."""
    digits = np.asarray(digits)
    if digits.size == 0:
        raise ValueError("no digits to summarise")
    counts = np.array([(digits == s).sum() for s in support], dtype=float)
    return counts / digits.size


def mad(observed: np.ndarray, expected: np.ndarray) -> float:
    """Mean absolute deviation between observed and expected proportions."""
    return float(np.mean(np.abs(np.asarray(observed) - np.asarray(expected))))


def classify_mad(value: float, kind: str = "first") -> str:
    """Nigrini conformity band for a MAD of the given kind (first, first_two, second)."""
    close, acceptable, marginal = MAD_BANDS[kind]
    if value <= close:
        return BAND_LABELS[0]
    if value <= acceptable:
        return BAND_LABELS[1]
    if value <= marginal:
        return BAND_LABELS[2]
    return BAND_LABELS[3]


def chi_square(
    observed_counts: np.ndarray, expected_probs: np.ndarray, min_expected: float = 5.0
) -> tuple[float, int, float]:
    """Pearson chi-square goodness of fit with sparse cells pooled.

    Cells are pooled from the last one backwards into their neighbour until every cell has an
    expected count of at least ``min_expected``. Returns (statistic, degrees of freedom, p).
    """
    obs = np.asarray(observed_counts, dtype=float)
    probs = np.asarray(expected_probs, dtype=float)
    total = obs.sum()
    exp = probs / probs.sum() * total
    cells = [[o, e] for o, e in zip(obs.tolist(), exp.tolist(), strict=True)]
    while len(cells) > 2 and min(c[1] for c in cells) < min_expected:
        i = min(range(len(cells)), key=lambda k: (cells[k][1], k))
        if i == 0:
            j = 1
        elif i == len(cells) - 1:
            j = i - 1
        else:
            j = i - 1 if cells[i - 1][1] <= cells[i + 1][1] else i + 1
        lo, hi = min(i, j), max(i, j)
        cells[lo] = [cells[lo][0] + cells[hi][0], cells[lo][1] + cells[hi][1]]
        del cells[hi]
    o = np.array([c[0] for c in cells])
    e = np.array([c[1] for c in cells])
    stat = float(np.sum((o - e) ** 2 / e))
    df = len(cells) - 1
    return stat, df, float(stats.chi2.sf(stat, df))
