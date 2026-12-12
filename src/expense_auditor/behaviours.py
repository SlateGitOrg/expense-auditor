"""Per-employee behaviour tests, each judged against what peers in the same categories do.

All four tests return one-sided p-values: threshold, round and repeat ask whether the employee
does the thing more than their category mix predicts; the digit test asks whether their
first-digit profile departs from the one that mix predicts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import poibin
from .applicability import category_applicability
from .benford import chi_square, digit_proportions, mad
from .peer import PeerModel, is_round, is_threshold

TEST_COLUMNS = [
    "employee_id",
    "behaviour",
    "n_tested",
    "observed",
    "expected",
    "p_value",
    "effect",
]


MIN_EXACT_REPEAT = 3  # a lone pair of identical amounts is never finished with the exact tail


@dataclass(frozen=True)
class Gates:
    """Minimum-n gates and Monte Carlo settings."""

    min_claims: int = 10  # threshold, round and repeat tests
    min_digit_claims: int = 50  # digit test, counted over testable (Benford-suitable) claims
    mc_draws: int = 199
    mc_screen: float = 0.05  # Monte Carlo p-values at or below this get the exact tail


def threshold_test(peers: PeerModel, rows: np.ndarray, limit: int) -> tuple[float, float, float]:
    """(observed, expected, p) for claims in [limit - $5, limit) among the given rows."""
    probs = peers.claim_probabilities(rows, "threshold")
    observed = int(is_threshold(peers.cents[rows], limit).sum())
    return float(observed), float(probs.sum()), poibin.sf(observed, probs)


def round_test(peers: PeerModel, rows: np.ndarray) -> tuple[float, float, float]:
    """(observed, expected, p) for whole multiples of $5 among the given rows."""
    probs = peers.claim_probabilities(rows, "round")
    observed = int(is_round(peers.cents[rows]).sum())
    return float(observed), float(probs.sum()), poibin.sf(observed, probs)


def _max_multiplicity(sorted_rows: np.ndarray) -> np.ndarray:
    """Largest run of equal values in each row of an array sorted along axis 1."""
    equal = sorted_rows[:, 1:] == sorted_rows[:, :-1]
    run = np.ones(sorted_rows.shape[0], dtype=np.int64)
    best = run.copy()
    for j in range(equal.shape[1]):
        run = np.where(equal[:, j], run + 1, 1)
        np.maximum(best, run, out=best)
    return best


def repeat_test(
    peers: PeerModel, rows: np.ndarray, rng: np.random.Generator, gates: Gates
) -> tuple[float, float, float]:
    """(observed, expected, p) for the most repeated identical amount.

    Stage one is a seeded Monte Carlo: each of ``mc_draws`` replicates redraws every claim's
    amount from peer claims in the same category and records the largest repeat. Its p-value
    cannot go below 1 / (draws + 1), which no multiple-testing correction over thousands of
    tests could ever reject, so a result at or under ``mc_screen`` is finished with the exact
    Poisson-binomial tail for each repeated amount, Bonferroni-adjusted over the employee's
    distinct amounts, and only for amounts repeated at least three times (a lone pair keeps
    the Monte Carlo p-value). An amount's peer frequency is floored at the category's collision
    probability (the average chance of any one amount), so an unseen or rare amount cannot be
    treated as nearly impossible and a single coincidental pair stays unremarkable.
    """
    cents = peers.cents[rows]
    cats = peers.cat[rows]
    n = rows.size
    values, counts = np.unique(cents, return_counts=True)
    observed = int(counts.max())

    sample = np.empty((gates.mc_draws, n), dtype=np.int64)
    for code in np.unique(cats):
        where = np.flatnonzero(cats == code)
        pool = peers.peer_pool(int(code), rows)
        sample[:, where] = rng.choice(pool, size=(gates.mc_draws, where.size))
    sample.sort(axis=1)
    sims = _max_multiplicity(sample)
    p_mc = (1.0 + float((sims >= observed).sum())) / (gates.mc_draws + 1.0)
    expected = float(sims.mean())
    if p_mc > gates.mc_screen:
        return float(observed), expected, p_mc

    tails = []
    for value, count in zip(values.tolist(), counts.tolist(), strict=True):
        if count < MIN_EXACT_REPEAT:
            continue
        by_category = {
            int(c): max(
                peers.peer_value_frequency(int(c), value, rows),
                peers.peer_collision_probability(int(c), rows),
            )
            for c in np.unique(cats)
        }
        probs = np.array([by_category[int(c)] for c in cats])
        tails.append(poibin.sf(count, probs))
    if not tails:  # a pair is within what chance produces; keep the Monte Carlo p-value
        return float(observed), expected, p_mc
    p_exact = min(1.0, values.size * min(tails))
    return float(observed), expected, p_exact


def digit_test(peers: PeerModel, rows: np.ndarray) -> tuple[float, float, float, float]:
    """(chi-square, degrees of freedom, p, MAD) of first digits against the peer-predicted mix."""
    expected = peers.expected_digit_probs(rows)
    digits = peers.digit[rows]
    counts = np.bincount(digits, minlength=10)[1:].astype(float)
    stat, df, p = chi_square(counts, expected)
    observed_props = digit_proportions(digits, np.arange(1, 10))
    return stat, float(df), p, mad(observed_props, expected)


def run_behaviour_tests(
    claims: pd.DataFrame, seed: int, gates: Gates | None = None, limit: int | None = None
) -> pd.DataFrame:
    """Run every applicable test for every employee; one row per (employee, behaviour)."""
    gates = gates or Gates()
    peers = PeerModel(claims) if limit is None else PeerModel(claims, limit)
    applic = category_applicability(claims)
    free = peers.category_codes(applic.index[~applic["fixed"]].tolist())
    suitable = peers.category_codes(applic.index[applic["benford_suitable"]].tolist())

    out: list[dict] = []
    for emp_code, employee_id in enumerate(peers.employee_ids):
        all_rows = peers.rows(employee_id)
        free_rows = all_rows[np.isin(peers.cat[all_rows], free)]
        if free_rows.size >= gates.min_claims:
            obs, exp, p = threshold_test(peers, free_rows, peers.limit)
            out.append(
                _row(
                    employee_id,
                    "threshold",
                    free_rows.size,
                    obs,
                    exp,
                    p,
                    (obs - exp) / free_rows.size,
                )
            )
            obs, exp, p = round_test(peers, free_rows)
            out.append(
                _row(
                    employee_id, "round", free_rows.size, obs, exp, p, (obs - exp) / free_rows.size
                )
            )
            rng = np.random.default_rng([seed, emp_code])
            obs, exp, p = repeat_test(peers, free_rows, rng, gates)
            out.append(
                _row(employee_id, "repeat", free_rows.size, obs, exp, p, obs / free_rows.size)
            )
        digit_rows = all_rows[np.isin(peers.cat[all_rows], suitable)]
        if digit_rows.size >= gates.min_digit_claims:
            stat, df, p, deviation = digit_test(peers, digit_rows)
            out.append(_row(employee_id, "digit", digit_rows.size, stat, df, p, deviation))
    return pd.DataFrame(out, columns=TEST_COLUMNS)


def _row(employee_id, behaviour, n, observed, expected, p, effect):
    return {
        "employee_id": employee_id,
        "behaviour": behaviour,
        "n_tested": int(n),
        "observed": float(observed),
        "expected": float(expected),
        "p_value": float(p),
        "effect": float(effect),
    }
