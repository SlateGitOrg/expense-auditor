import numpy as np
import pandas as pd
import pytest

from expense_auditor.peer import PeerModel, is_round, is_threshold


def small_ledger():
    rows = []
    cid = 0

    def add(emp, cat, amounts):
        nonlocal cid
        for a in amounts:
            cid += 1
            rows.append((cid, emp, cat, a))

    add("A", "meals", [7200, 2500, 3100, 4000])  # 1 window, 2 round (25.00, 40.00)
    add("B", "meals", [3300, 3400, 3500, 7100])  # 1 window, 0 round
    add("C", "meals", [1111, 2222, 7400, 3000])  # 1 window, 1 round
    add("C", "taxi", [1500, 2300])
    add("A", "taxi", [1700])
    return pd.DataFrame(rows, columns=["claim_id", "employee_id", "category", "amount_cents"])


def test_predicates():
    cents = np.array([7000, 7499, 7500, 6999, 500, 505, 0])
    assert is_threshold(cents).tolist() == [True, True, False, False, False, False, False]
    assert is_round(cents).tolist() == [True, False, True, False, True, False, True]


def test_leave_one_out_rates_exclude_the_employees_own_claims():
    model = PeerModel(small_ledger())
    rows_a = model.rows("A")
    meals = model.categories.index("meals")
    # peers of A in meals: B and C -> 8 claims, 2 in the window
    assert model.loo_rates(rows_a, "threshold")[meals] == pytest.approx(2 / 8)
    # B and C have round amounts 3000 and 3500 -> 2 of 8
    assert model.loo_rates(rows_a, "round")[meals] == pytest.approx(2 / 8)
    # taxi peers of A: only C's two taxi claims, none in the window, 1 of 2 round (1500)
    taxi = model.categories.index("taxi")
    assert model.loo_rates(rows_a, "threshold")[taxi] == 0.0
    assert model.loo_rates(rows_a, "round")[taxi] == pytest.approx(0.5)


def test_expected_count_follows_the_employees_category_mix():
    model = PeerModel(small_ledger())
    rows_c = model.rows("C")
    probs = model.claim_probabilities(rows_c, "round")
    meals = model.categories.index("meals")
    taxi = model.categories.index("taxi")
    peer_meal = model.loo_rates(rows_c, "round")[meals]
    peer_taxi = model.loo_rates(rows_c, "round")[taxi]
    assert peer_meal == pytest.approx(3 / 8)  # A: 2500, 4000; B: 3500
    assert peer_taxi == 0.0
    assert probs.sum() == pytest.approx(4 * peer_meal + 2 * peer_taxi)


def test_digit_profile_is_a_peer_distribution_without_own_claims():
    model = PeerModel(small_ledger())
    rows_a = model.rows("A")
    profile = model.loo_digit_profiles(rows_a)[model.categories.index("meals")]
    # B and C meals first digits: 3,3,3,7 and 1,2,7,3
    assert profile[2] == pytest.approx(4 / 8)
    assert profile[6] == pytest.approx(2 / 8)
    assert profile.sum() == pytest.approx(1.0)


def test_peer_pool_and_value_frequency_leave_the_employee_out():
    model = PeerModel(small_ledger())
    meals = model.categories.index("meals")
    rows_a = model.rows("A")
    pool = model.peer_pool(meals, rows_a)
    assert sorted(pool.tolist()) == sorted([3300, 3400, 3500, 7100, 1111, 2222, 7400, 3000])
    # 2500 appears once in the ledger, and that copy is A's own -> floored at half a claim
    assert model.peer_value_frequency(meals, 2500, rows_a) == pytest.approx(0.5 / 8)
    assert model.peer_value_frequency(meals, 3300, rows_a) == pytest.approx(1 / 8)
