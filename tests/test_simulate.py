import numpy as np
import pandas as pd
import pytest

from expense_auditor.benford import first_digits
from expense_auditor.peer import is_round, is_threshold
from expense_auditor.simulate import MILEAGE_RATE_CENTS, simulate_ledger


def test_population_shape(seed17):
    ledger, _ = seed17
    tiers = ledger.employees["tier"].value_counts().to_dict()
    assert tiers == {"regular": 600, "heavy": 300, "low": 300}
    sizes = ledger.employees.groupby("tier")["n_claims"].agg(["min", "max"])
    assert sizes.loc["low", "min"] >= 3 and sizes.loc["low", "max"] <= 25
    assert sizes.loc["regular", "min"] >= 30 and sizes.loc["regular", "max"] <= 80
    assert sizes.loc["heavy", "min"] >= 80 and sizes.loc["heavy", "max"] <= 200
    assert 65_000 <= len(ledger.claims) <= 75_000
    assert len(ledger.claims) == ledger.employees["n_claims"].sum()


def test_same_seed_same_ledger_and_different_seed_differs():
    a, b, c = simulate_ledger(5), simulate_ledger(5), simulate_ledger(6)
    pd.testing.assert_frame_equal(a.claims, b.claims)
    pd.testing.assert_frame_equal(a.truth, b.truth)
    assert not a.claims["amount_cents"].equals(c.claims["amount_cents"])


def test_category_generators_respect_their_ranges(seed17):
    claims = seed17[0].claims
    by = {c: g["amount_cents"] for c, g in claims.groupby("category")}
    assert set(by["per_diem"]) == {5900, 7400}
    assert set(by["parking"]) == {1200, 1800, 2500}
    assert by["taxi"].min() >= 800 and by["taxi"].max() <= 9900
    assert by["meals"].min() >= 800 and by["meals"].max() <= 12000
    clean = ~claims["employee_id"].isin(seed17[0].truth["employee_id"])
    miles = claims[clean & (claims["category"] == "mileage")]["amount_cents"]
    assert (miles % (MILEAGE_RATE_CENTS // 10) == 0).all()  # tenths of a mile at 70 cents
    airfare = claims[clean & (claims["category"] == "airfare")]["amount_cents"]
    assert airfare.min() >= 15000 and airfare.max() <= 90000


def test_planted_ground_truth_counts_and_tiers(seed17):
    ledger, _ = seed17
    assert ledger.truth["behaviour"].value_counts().to_dict() == {
        "threshold": 4,
        "round": 3,
        "repeat": 2,
        "digit": 2,
    }
    tiers = ledger.employees.set_index("employee_id")["tier"]
    assert set(tiers[ledger.truth["employee_id"]]) <= {"regular", "heavy"}
    assert ledger.truth["employee_id"].is_unique


def test_planted_behaviours_are_present_in_the_data(seed17):
    ledger, _ = seed17
    claims = ledger.claims
    for row in ledger.truth.itertuples():
        mine = claims[claims["employee_id"] == row.employee_id]
        mine_free = mine[~mine["category"].isin(["per_diem", "parking"])]
        if row.behaviour == "threshold":
            sub = mine[mine["category"].isin(["meals", "taxi"])]
            assert is_threshold(sub["amount_cents"].to_numpy()).mean() > 0.2
        elif row.behaviour == "round":
            assert is_round(mine_free["amount_cents"].to_numpy()).mean() > 0.45
        elif row.behaviour == "repeat":
            top = mine_free["amount_cents"].value_counts().iloc[0]
            assert 12 <= top <= 20
        else:
            assert len(mine) >= 150
            digits = first_digits(mine_free["amount_cents"].to_numpy())
            shares = np.bincount(digits, minlength=10)[1:] / len(digits)
            assert shares.max() < 0.2 and shares.min() > 0.05


def test_clean_peer_rates_are_in_the_documented_range(seed17):
    ledger, _ = seed17
    claims = ledger.claims[~ledger.claims["employee_id"].isin(ledger.truth["employee_id"])]
    window = claims[claims["category"].isin(["meals", "taxi"])]
    assert 0.025 < is_threshold(window["amount_cents"].to_numpy()).mean() < 0.045
    free = claims[~claims["category"].isin(["per_diem", "parking"])]
    assert 0.08 < is_round(free["amount_cents"].to_numpy()).mean() < 0.11


def test_per_diem_amount_lies_inside_the_receipt_window(seed17):
    claims = seed17[0].claims
    per_diem = claims[claims["category"] == "per_diem"]["amount_cents"].to_numpy()
    assert is_threshold(per_diem).mean() == pytest.approx(0.35, abs=0.03)
