"""Scoring an audit against the planted ground truth, and the naive per-employee Benford rule."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .audit import AuditResult
from .benford import (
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

NAIVE_MAD_LIMIT = 0.015  # first-digit nonconformity band


def recovery(result: AuditResult, truth: pd.DataFrame, n_employees: int) -> dict:
    """How many planted employees were flagged with their planted behaviour, and clean flags."""
    rejected = result.tests[result.tests["rejected"]]
    hit = {(r.employee_id, r.behaviour) for r in rejected.itertuples()}
    planted = {r.employee_id: r.behaviour for r in truth.itertuples()}
    flagged_ids = set(result.flagged["employee_id"])
    correct = sorted(e for e, b in planted.items() if (e, b) in hit)
    clean_flagged = sorted(flagged_ids - set(planted))
    return {
        "planted": len(planted),
        "recovered": len(correct),
        "recovered_ids": correct,
        "missed_ids": sorted(set(planted) - set(correct)),
        "clean_total": n_employees - len(planted),
        "clean_flagged": len(clean_flagged),
        "clean_flagged_ids": clean_flagged,
    }


def naive_first_digit_mad(claims: pd.DataFrame) -> pd.DataFrame:
    """First-digit MAD against the textbook Benford curve, per employee, over every claim line."""
    digits = first_digits(claims["amount_cents"].to_numpy())
    expected = first_digit_probs()
    support = np.arange(1, 10)
    rows = []
    for employee_id, idx in claims.groupby("employee_id", sort=True).indices.items():
        props = digit_proportions(digits[idx], support)
        rows.append({"employee_id": employee_id, "n_claims": len(idx), "mad": mad(props, expected)})
    return pd.DataFrame(rows)


def naive_rule(claims: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Flag every employee whose first-digit MAD is in the nonconformity band; count clean ones."""
    table = naive_first_digit_mad(claims)
    table["flagged"] = table["mad"] > NAIVE_MAD_LIMIT
    planted = set(truth["employee_id"])
    clean = table[~table["employee_id"].isin(planted)]
    low = clean[clean["n_claims"] < 30]
    return {
        "clean_employees": int(len(clean)),
        "clean_flagged": int(clean["flagged"].sum()),
        "clean_low_volume": int(len(low)),
        "clean_low_volume_flagged": int(low["flagged"].sum()),
        "planted_flagged": int(table[table["employee_id"].isin(planted)]["flagged"].sum()),
    }


def ideal_benford_flag_rate(n_claims: int, trials: int = 2000, seed: int = 0) -> float:
    """Share of employees flagged by the naive rule when every claim is an exact Benford draw.

    This is the rule's false-positive rate on a perfectly Benford population, and it depends
    only on how many claims each employee has.
    """
    rng = np.random.default_rng([seed, n_claims])
    probs = first_digit_probs()
    counts = rng.multinomial(n_claims, probs, size=trials)
    deviations = np.abs(counts / n_claims - probs).mean(axis=1)
    return float((deviations > NAIVE_MAD_LIMIT).mean())


def _pooled_conformity(cents: np.ndarray) -> dict:
    """First, first-two and second digit MADs with their Nigrini bands for one set of amounts."""
    specs = {
        "first": (first_digits(cents), np.arange(1, 10), first_digit_probs()),
        "first_two": (first_two_digits(cents), np.arange(10, 100), first_two_probs()),
        "second": (second_digits(cents), np.arange(0, 10), second_digit_probs()),
    }
    out = {}
    for kind, (digits, support, expected) in specs.items():
        value = mad(digit_proportions(digits, support), expected)
        out[kind] = {"mad": round(value, 5), "band": classify_mad(value, kind)}
    return out


def ledger_conformity(claims: pd.DataFrame, applicability: pd.DataFrame) -> dict:
    """Benford conformity per category, for the whole ledger and for suitable categories only."""
    categories = {}
    for category, group in claims.groupby("category", sort=True):
        props = digit_proportions(first_digits(group["amount_cents"].to_numpy()), np.arange(1, 10))
        value = mad(props, first_digit_probs())
        categories[category] = {
            "mad_first": round(value, 4),
            "band": classify_mad(value, "first"),
            "benford_suitable": bool(applicability.loc[category, "benford_suitable"]),
        }
    suitable = applicability.index[applicability["benford_suitable"]]
    return {
        "categories": categories,
        "all_lines": _pooled_conformity(claims["amount_cents"].to_numpy()),
        "suitable_only": _pooled_conformity(
            claims.loc[claims["category"].isin(suitable), "amount_cents"].to_numpy()
        ),
    }
