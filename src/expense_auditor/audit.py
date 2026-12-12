"""One BH correction over every employee x behaviour test, then a ranked audit list."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .applicability import category_applicability
from .behaviours import Gates, run_behaviour_tests
from .fdr import benjamini_hochberg
from .peer import PeerModel, is_round, is_threshold
from .simulate import Ledger, simulate_ledger

BEHAVIOUR_ORDER = ("threshold", "round", "repeat", "digit")


@dataclass(frozen=True)
class AuditResult:
    """Everything one audit run produces."""

    seed: int
    fdr: float
    applicability: pd.DataFrame
    tests: pd.DataFrame  # every test with p_adjusted and rejected
    flagged: pd.DataFrame  # ranked employees with at least one rejected test


def _implicated_weights(
    peers: PeerModel, free_rows: np.ndarray, digit_rows: np.ndarray, test: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Rows and weights of the claims a rejected test points at.

    A claim counts in proportion to the share of such claims peer behaviour cannot explain, so
    a round-number flag on an employee whose peers are also round 9% of the time does not put
    every round claim at risk.
    """
    behaviour = test["behaviour"]
    if behaviour in ("threshold", "round"):
        marks = (
            is_threshold(peers.cents[free_rows], peers.limit)
            if behaviour == "threshold"
            else is_round(peers.cents[free_rows])
        )
        observed, expected = test["observed"], test["expected"]
        share = max(0.0, observed - expected) / observed if observed else 0.0
        return free_rows[marks], np.full(int(marks.sum()), share)
    if behaviour == "repeat":
        values, counts = np.unique(peers.cents[free_rows], return_counts=True)
        top = values[np.flatnonzero(counts == counts.max())[0]]
        rows = free_rows[peers.cents[free_rows] == top]
        return rows, np.full(rows.size, 1.0 - 1.0 / rows.size)
    expected_probs = peers.expected_digit_probs(digit_rows)
    digits = peers.digit[digit_rows]
    observed_probs = np.bincount(digits, minlength=10)[1:] / digit_rows.size
    with np.errstate(divide="ignore", invalid="ignore"):
        excess = np.where(
            observed_probs > expected_probs, 1.0 - expected_probs / observed_probs, 0.0
        )
    weights = excess[digits - 1]
    return digit_rows[weights > 0], weights[weights > 0]


def _rank_employees(tests: pd.DataFrame, claims: pd.DataFrame, peers: PeerModel, applic):
    free = peers.category_codes(applic.index[~applic["fixed"]].tolist())
    suitable = peers.category_codes(applic.index[applic["benford_suitable"]].tolist())
    hits = tests[tests["rejected"]]
    rows_out = []
    for employee_id, group in hits.groupby("employee_id", sort=True):
        all_rows = peers.rows(employee_id)
        free_rows = all_rows[np.isin(peers.cat[all_rows], free)]
        digit_rows = all_rows[np.isin(peers.cat[all_rows], suitable)]
        best: dict[int, float] = {}
        for _, test in group.iterrows():
            rows, weights = _implicated_weights(peers, free_rows, digit_rows, test)
            for r, w in zip(rows.tolist(), weights.tolist(), strict=True):
                best[r] = max(best.get(r, 0.0), w)
        exposure = sum(peers.cents[r] * w for r, w in best.items()) / 100.0
        behaviours = tuple(b for b in BEHAVIOUR_ORDER if b in set(group["behaviour"]))
        rows_out.append(
            {
                "employee_id": employee_id,
                "n_claims": int(all_rows.size),
                "n_flags": len(behaviours),
                "behaviours": behaviours,
                # each test's effect is in its own units, so this only orders ties on n_flags
                "effect": float(group["effect"].max()),
                "min_p_adjusted": float(group["p_adjusted"].min()),
                "exposure": round(float(exposure), 2),
            }
        )
    columns = [
        "employee_id",
        "n_claims",
        "n_flags",
        "behaviours",
        "effect",
        "min_p_adjusted",
        "exposure",
    ]
    flagged = pd.DataFrame(rows_out, columns=columns)
    flagged = flagged.sort_values(
        ["n_flags", "effect", "exposure", "employee_id"],
        ascending=[False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    flagged.insert(0, "rank", np.arange(1, len(flagged) + 1))
    return flagged


def run_audit(
    ledger: Ledger | pd.DataFrame, seed: int = 17, fdr: float = 0.05, gates: Gates | None = None
) -> AuditResult:
    """Test every employee against category peers and control one FDR across all tests."""
    claims = ledger.claims if isinstance(ledger, Ledger) else ledger
    tests = run_behaviour_tests(claims, seed, gates)
    rejected, adjusted = benjamini_hochberg(tests["p_value"].to_numpy(), fdr)
    tests = tests.assign(p_adjusted=adjusted, rejected=rejected)
    applic = category_applicability(claims)
    peers = PeerModel(claims)
    flagged = _rank_employees(tests, claims, peers, applic)
    return AuditResult(seed=seed, fdr=fdr, applicability=applic, tests=tests, flagged=flagged)


def audit_seed(seed: int = 17, fdr: float = 0.05) -> tuple[Ledger, AuditResult]:
    """Simulate the ledger for ``seed`` and audit it with the same seed."""
    ledger = simulate_ledger(seed)
    return ledger, run_audit(ledger, seed=seed, fdr=fdr)
