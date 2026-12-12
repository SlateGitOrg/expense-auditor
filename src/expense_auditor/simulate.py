"""Synthetic expense ledger with planted behaviours and a kept ground-truth table.

The ledger is one fiscal year of claim lines for 1,200 employees. Amounts come from
per-category generators (lognormal fares and meals, nightly rate times nights, miles times a
mileage rate, fixed per diems and parking tariffs). Every employee draws from the same
generators, so clean employees differ only in volume and category mix. Eleven regular or heavy
claimants are then given one behaviour each; the ground truth is returned with the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CATEGORIES = ("airfare", "hotel", "meals", "taxi", "mileage", "per_diem", "parking")
RECEIPT_LIMIT_CENTS = 7500
MILEAGE_RATE_CENTS = 70
BEHAVIOURS = ("threshold", "round", "repeat", "digit")

_BASE_MIX = {
    "airfare": 0.10,
    "hotel": 0.14,
    "meals": 0.28,
    "taxi": 0.20,
    "mileage": 0.08,
    "per_diem": 0.12,
    "parking": 0.08,
}
_MIX_CONCENTRATION = 12.0
_N_HEAVY, _N_REGULAR, _N_LOW = 300, 600, 300


@dataclass(frozen=True)
class Ledger:
    """Simulated ledger: employees, claim lines and the planted ground truth."""

    employees: pd.DataFrame  # employee_id, tier, n_claims
    claims: pd.DataFrame  # claim_id, employee_id, category, amount_cents
    truth: pd.DataFrame  # employee_id, behaviour (the planted employees only)


def _employee_table(rng: np.random.Generator) -> pd.DataFrame:
    tiers = np.array(["heavy"] * _N_HEAVY + ["regular"] * _N_REGULAR + ["low"] * _N_LOW)
    tiers = rng.permutation(tiers)
    lows = {"heavy": (80, 200), "regular": (30, 80), "low": (3, 25)}
    shape = rng.beta(1.5, 2.5, size=tiers.size)
    n = np.array(
        [
            lows[t][0] + int(s * (lows[t][1] - lows[t][0] + 1))
            for t, s in zip(tiers, shape, strict=True)
        ]
    )
    n = np.minimum(n, [lows[t][1] for t in tiers])
    ids = [f"E{i + 1:04d}" for i in range(tiers.size)]
    return pd.DataFrame({"employee_id": ids, "tier": tiers, "n_claims": n})


def _plan_roles(rng: np.random.Generator, employees: pd.DataFrame) -> dict[int, str]:
    """Pick the 11 planted employees: 6 heavy and 5 regular claimants, one behaviour each."""
    heavy = rng.permutation(np.flatnonzero(employees["tier"] == "heavy"))
    regular = rng.permutation(np.flatnonzero(employees["tier"] == "regular"))
    roles: dict[int, str] = {}
    for i in heavy[:2]:
        roles[int(i)] = "threshold"
    for i in regular[:2]:
        roles[int(i)] = "threshold"
    roles[int(heavy[2])] = "round"
    for i in regular[2:4]:
        roles[int(i)] = "round"
    roles[int(heavy[3])] = "repeat"
    roles[int(regular[4])] = "repeat"
    for i in heavy[4:6]:
        roles[int(i)] = "digit"
    return roles


def _mix_for(rng: np.random.Generator, role: str | None) -> np.ndarray:
    base = dict(_BASE_MIX)
    if role == "threshold":
        base.update(meals=0.34, taxi=0.26)
    elif role == "repeat":
        base.update(meals=0.42)
    weights = np.array([base[c] for c in CATEGORIES])
    weights = weights / weights.sum()
    return rng.dirichlet(weights * _MIX_CONCENTRATION)


def _cash_round(rng: np.random.Generator, dollars: np.ndarray, share: float, floor: float):
    """Round a share of amounts to a whole multiple of $5, as cash and flat fares are."""
    hit = rng.random(dollars.size) < share
    rounded = np.maximum(5.0 * np.round(dollars / 5.0), floor)
    return np.where(hit, rounded, dollars)


def _cents(dollars: np.ndarray) -> np.ndarray:
    return np.round(dollars * 100.0).astype(np.int64)


def _amounts(rng: np.random.Generator, category: str, k: int) -> np.ndarray:
    """Draw ``k`` amounts in integer cents for one category."""
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    if category == "airfare":
        x = np.clip(rng.lognormal(np.log(380.0), 0.45, k), 150.0, 900.0)
        return _cents(_cash_round(rng, x, 0.05, 150.0))
    if category == "hotel":
        rate = np.clip(rng.lognormal(np.log(160.0), 0.35, k), 70.0, 450.0)
        rate = _cash_round(rng, rate, 0.04, 70.0)
        nights = rng.choice([1, 2, 3, 4, 5], size=k, p=[0.35, 0.30, 0.18, 0.10, 0.07])
        return _cents(rate) * nights
    if category == "meals":
        dinner = rng.random(k) < 0.55
        dinners = rng.lognormal(np.log(70.0), 0.36, k)
        snacks = rng.lognormal(np.log(24.0), 0.45, k)
        x = np.where(dinner, dinners, snacks)
        x = np.clip(x, 8.0, 120.0)
        return _cents(np.clip(_cash_round(rng, x, 0.10, 10.0), 8.0, 120.0))
    if category == "taxi":
        x = np.clip(rng.lognormal(np.log(26.0), 0.62, k), 9.0, 80.0)
        return _cents(np.clip(_cash_round(rng, x, 0.09, 10.0), 9.0, 80.0))
    if category == "mileage":
        tenths = np.round(np.clip(rng.lognormal(np.log(60.0), 0.9, k), 3.0, 500.0) * 10.0)
        return tenths.astype(np.int64) * MILEAGE_RATE_CENTS // 10
    if category == "per_diem":
        return np.where(rng.random(k) < 0.65, 5900, 7400).astype(np.int64)
    if category == "parking":
        return rng.choice([1200, 1800, 2500], size=k, p=[0.4, 0.4, 0.2]).astype(np.int64)
    raise ValueError(f"unknown category {category}")


# plausible (floor, cap) in cents for an invented amount, by category
_FABRICATION_RANGE_CENTS = {
    "airfare": (10_000, 100_000),
    "hotel": (7_000, 250_000),
    "meals": (800, 15_000),
    "taxi": (800, 10_000),
    "mileage": (210, 50_000),
}


def _fabricate_uniform_first_digit(
    rng: np.random.Generator, cents: np.ndarray, floor: np.ndarray, cap: np.ndarray
) -> np.ndarray:
    """Invent amounts near the originals' magnitude with a uniform first digit."""
    exponent = np.floor(np.log10(np.maximum(cents, 1))).astype(np.int64)
    digit = rng.integers(1, 10, size=cents.size)
    frac = rng.random(cents.size)
    fabricated = np.maximum(np.round((digit + frac) * 10.0**exponent).astype(np.int64), 1)
    # keep the invented amounts plausible without touching their leading digit
    for _ in range(2):
        fabricated = np.where(fabricated < floor, fabricated * 10, fabricated)
        fabricated = np.where(fabricated > cap, fabricated // 10, fabricated)
    return fabricated


def simulate_ledger(seed: int = 17) -> Ledger:
    """Build the ledger and ground truth for ``seed``; identical seeds give identical ledgers."""
    rng = np.random.default_rng(seed)
    employees = _employee_table(rng)
    roles = _plan_roles(rng, employees)

    n_claims = employees["n_claims"].to_numpy().copy()
    for i, role in roles.items():
        if role == "digit":
            n_claims[i] = rng.integers(150, 201)
        elif employees.at[i, "tier"] == "regular":
            n_claims[i] = rng.integers(60, 81)
        else:
            n_claims[i] = max(n_claims[i], 100)
    employees["n_claims"] = n_claims

    emp_idx = np.repeat(np.arange(len(employees)), n_claims)
    cat_codes = np.empty(emp_idx.size, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(n_claims)])
    for i in range(len(employees)):
        mix = _mix_for(rng, roles.get(i))
        cat_codes[starts[i] : starts[i + 1]] = rng.choice(len(CATEGORIES), size=n_claims[i], p=mix)

    meal_code = CATEGORIES.index("meals")
    for i, role in roles.items():
        if role != "repeat":
            continue
        span = slice(starts[i], starts[i + 1])
        block = cat_codes[span]
        short = 20 - int((block == meal_code).sum())
        if short > 0:
            others = np.flatnonzero(block != meal_code)
            block[rng.choice(others, size=short, replace=False)] = meal_code

    cents = np.zeros(emp_idx.size, dtype=np.int64)
    for code, category in enumerate(CATEGORIES):
        where = np.flatnonzero(cat_codes == code)
        cents[where] = _amounts(rng, category, where.size)

    fixed_codes = [CATEGORIES.index("per_diem"), CATEGORIES.index("parking")]
    for i, role in roles.items():
        span = np.arange(starts[i], starts[i + 1])
        codes = cat_codes[span]
        if role == "threshold":
            gamed = span[np.isin(codes, [meal_code, CATEGORIES.index("taxi")])]
            gamed = gamed[rng.random(gamed.size) < 0.30]
            cents[gamed] = rng.integers(RECEIPT_LIMIT_CENTS - 500, RECEIPT_LIMIT_CENTS, gamed.size)
        elif role == "round":
            free = span[~np.isin(codes, fixed_codes)]
            free = free[rng.random(free.size) < 0.55]
            cents[free] = np.maximum(500, 500 * np.round(cents[free] / 500.0).astype(np.int64))
        elif role == "repeat":
            meals = span[codes == meal_code]
            picked = rng.choice(meals, size=int(rng.integers(12, 19)), replace=False)
            amount = int(rng.integers(2500, 6500))
            cents[picked] = amount + 37 if amount % 500 == 0 else amount
        elif role == "digit":
            free = span[~np.isin(codes, fixed_codes)]
            limits = np.array([_FABRICATION_RANGE_CENTS[CATEGORIES[c]] for c in cat_codes[free]])
            cents[free] = _fabricate_uniform_first_digit(
                rng, cents[free], limits[:, 0], limits[:, 1]
            )

    ids = employees["employee_id"].to_numpy()
    claims = pd.DataFrame(
        {
            "claim_id": np.arange(1, emp_idx.size + 1, dtype=np.int64),
            "employee_id": ids[emp_idx],
            "category": np.array(CATEGORIES)[cat_codes],
            "amount_cents": cents,
        }
    )
    truth = pd.DataFrame(
        sorted((ids[i], role) for i, role in roles.items()), columns=["employee_id", "behaviour"]
    )
    return Ledger(employees=employees, claims=claims, truth=truth)
