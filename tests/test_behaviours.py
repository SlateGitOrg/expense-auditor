import numpy as np
import pandas as pd
import pytest

from expense_auditor import poibin
from expense_auditor.behaviours import Gates, repeat_test, run_behaviour_tests, threshold_test
from expense_auditor.peer import PeerModel


def synthetic_claims(n_employees=40, per_employee=30, seed=0):
    """Meals only, amounts spread widely, no behaviours: a clean ledger for unit tests."""
    rng = np.random.default_rng(seed)
    rows = []
    cid = 0
    for e in range(n_employees):
        for amount in np.round(rng.lognormal(3.4, 0.5, per_employee) * 100).astype(int):
            cid += 1
            rows.append((cid, f"E{e:02d}", "meals", int(amount)))
    return pd.DataFrame(rows, columns=["claim_id", "employee_id", "category", "amount_cents"])


def test_threshold_test_matches_a_hand_computed_tail():
    claims = synthetic_claims()
    claims.loc[claims["employee_id"] == "E00", "amount_cents"] = [7100, 7200, 7300, 7400, 7499] + [
        2000 + 37 * i for i in range(25)
    ]
    model = PeerModel(claims)
    rows = model.rows("E00")
    observed, expected, p = threshold_test(model, rows, 7500)
    peers = claims[claims["employee_id"] != "E00"]["amount_cents"]
    rate = ((peers >= 7000) & (peers < 7500)).mean()
    assert observed == 5.0
    assert expected == pytest.approx(30 * rate)
    assert p == pytest.approx(poibin.sf(5, np.full(30, rate)), rel=1e-12)
    assert p < 0.01


def test_minimum_n_gates_for_threshold_round_repeat_and_digit():
    claims = synthetic_claims(per_employee=60)
    short = claims[claims["employee_id"] == "E01"].head(9)
    mid = claims[claims["employee_id"] == "E02"].head(49)
    keep = claims[~claims["employee_id"].isin(["E01", "E02"])]
    frame = pd.concat([keep, short, mid], ignore_index=True)
    tests = run_behaviour_tests(frame, seed=1)
    seen = tests.groupby("employee_id")["behaviour"].apply(set)
    assert "E01" not in seen.index  # 9 claims: nothing is tested
    assert seen["E02"] == {"threshold", "round", "repeat"}  # 49 claims: no digit test
    assert seen["E03"] == {"threshold", "round", "repeat", "digit"}
    assert tests[tests["behaviour"] == "digit"]["n_tested"].min() >= 50
    assert tests[tests["behaviour"] != "digit"]["n_tested"].min() >= 10


def test_gates_are_configurable():
    claims = synthetic_claims(per_employee=20)
    assert run_behaviour_tests(claims, 1)["behaviour"].isin(["digit"]).sum() == 0
    loose = run_behaviour_tests(claims, 1, Gates(min_digit_claims=20))
    assert (loose["behaviour"] == "digit").sum() == 40


def test_repeat_test_is_deterministic_and_independent_of_row_order():
    claims = synthetic_claims()
    a = run_behaviour_tests(claims, seed=9)
    b = run_behaviour_tests(claims, seed=9)
    shuffled = claims.sample(frac=1.0, random_state=4).reset_index(drop=True)
    c = run_behaviour_tests(shuffled, seed=9)
    key = ["employee_id", "behaviour"]
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(
        a.sort_values(key).reset_index(drop=True), c.sort_values(key).reset_index(drop=True)
    )
    d = run_behaviour_tests(claims, seed=10)
    assert not a.loc[a["behaviour"] == "repeat", "p_value"].equals(
        d.loc[d["behaviour"] == "repeat", "p_value"]
    )


def test_repeat_test_finishes_extreme_cases_with_the_exact_tail():
    claims = synthetic_claims()
    idx = claims.index[claims["employee_id"] == "E00"][:15]
    claims.loc[idx, "amount_cents"] = 4321
    model = PeerModel(claims)
    gates = Gates()
    observed, expected, p = repeat_test(model, model.rows("E00"), np.random.default_rng(0), gates)
    assert observed >= 15
    assert expected < 4
    assert p < 1.0 / (gates.mc_draws + 1) / 1e6  # far below the Monte Carlo floor


def test_repeat_monte_carlo_floor_for_unremarkable_employee():
    claims = synthetic_claims()
    model = PeerModel(claims)
    gates = Gates()
    p_values = [
        repeat_test(model, model.rows(f"E{e:02d}"), np.random.default_rng(e), gates)[2]
        for e in range(10)
    ]
    assert all(p >= 1.0 / (gates.mc_draws + 1) for p in p_values)
    assert max(p_values) > 0.3


def test_clean_ledger_yields_roughly_uniform_p_values():
    claims = synthetic_claims(n_employees=200, per_employee=60, seed=3)
    tests = run_behaviour_tests(claims, seed=2)
    for behaviour in ("threshold", "round", "digit"):
        p = tests.loc[tests["behaviour"] == behaviour, "p_value"]
        assert (p < 0.01).mean() < 0.03, behaviour
        assert p.median() > 0.3, behaviour


def test_repeat_exact_stage_is_calibrated_on_clean_ledgers():
    for seed in (1, 2, 3, 4):
        claims = synthetic_claims(n_employees=150, per_employee=12, seed=seed)
        tests = run_behaviour_tests(claims, seed=seed)
        p = tests.loc[tests["behaviour"] == "repeat", "p_value"]
        assert (p < 0.01).mean() < 0.03, seed
        assert p.min() > 1e-3, seed  # a lone coincidental pair is never extreme


def test_a_single_coincidental_pair_is_not_extreme():
    claims = synthetic_claims()
    idx = claims.index[claims["employee_id"] == "E00"][:2]
    claims.loc[idx, "amount_cents"] = 98765  # unseen among peers
    model = PeerModel(claims)
    observed, _, p = repeat_test(model, model.rows("E00"), np.random.default_rng(0), Gates())
    assert observed >= 2
    assert p > 0.01
