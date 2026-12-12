import numpy as np
import pandas as pd
import pytest

from expense_auditor.applicability import category_applicability
from expense_auditor.audit import _rank_employees, audit_seed, run_audit
from expense_auditor.evaluate import ideal_benford_flag_rate, naive_rule, recovery
from expense_auditor.peer import PeerModel


def test_seed17_recovers_the_planted_employees_with_their_behaviour(seed17):
    ledger, result = seed17
    score = recovery(result, ledger.truth, len(ledger.employees))
    assert score["planted"] == 11
    assert score["recovered"] >= 10
    assert score["clean_flagged"] <= 3
    assert score["clean_total"] == 1189


@pytest.mark.parametrize("seed", [2, 23])
def test_recovery_holds_on_other_seeds(seed):
    ledger, result = audit_seed(seed, 0.05)
    score = recovery(result, ledger.truth, len(ledger.employees))
    assert score["recovered"] >= 10
    assert score["clean_flagged"] <= 3


def test_planted_behaviours_carry_the_matching_flag(seed17):
    ledger, result = seed17
    flagged = result.flagged.set_index("employee_id")
    for row in ledger.truth.itertuples():
        assert row.behaviour in flagged.loc[row.employee_id, "behaviours"]


def test_one_correction_covers_every_test(seed17):
    _, result = seed17
    tests = result.tests
    assert tests["behaviour"].nunique() == 4
    assert len(tests) > 3000
    assert (tests["p_adjusted"] >= tests["p_value"]).all()
    assert tests.loc[tests["rejected"], "p_adjusted"].max() <= 0.05
    assert tests.loc[~tests["rejected"], "p_adjusted"].min() > 0.05
    order = np.argsort(tests["p_value"].to_numpy(), kind="stable")
    assert (np.diff(tests["p_adjusted"].to_numpy()[order]) >= -1e-15).all()


def test_no_digit_flag_below_fifty_testable_claims(seed17):
    _, result = seed17
    digit = result.tests[result.tests["behaviour"] == "digit"]
    assert digit["n_tested"].min() >= 50
    rejected = result.tests[result.tests["rejected"]]
    others = rejected[rejected["behaviour"] != "digit"]
    assert others["n_tested"].min() >= 10


def test_ranking_is_sorted_by_flags_effect_exposure_and_complete(seed17):
    _, result = seed17
    flagged = result.flagged
    assert flagged["rank"].tolist() == list(range(1, len(flagged) + 1))
    keys = list(zip(-flagged["n_flags"], -flagged["effect"], -flagged["exposure"], strict=True))
    assert keys == sorted(keys)
    assert set(flagged["employee_id"]) == set(
        result.tests.loc[result.tests["rejected"], "employee_id"]
    )
    assert (flagged["exposure"] > 0).all()
    assert flagged.iloc[0]["n_flags"] == flagged["n_flags"].max()


def test_exposure_of_a_threshold_flag_is_the_unexplained_share_of_the_window_dollars():
    # E1 has five claims in the $70-$75 window ($360.00 in all); E2 has none and E3 one, so the
    # peer rate for E1 is 1/40 and 20 claims expect 0.5 in the window. Unexplained share is
    # (5 - 0.5) / 5 = 0.9, so the exposure is 0.9 * $360.00 = $324.00.
    window = [7000, 7100, 7200, 7300, 7400]
    claims = {
        "E1": window + [1500 + 137 * i for i in range(15)],
        "E2": [1100 + 151 * i for i in range(20)],
        "E3": [7250] + [1300 + 149 * i for i in range(19)],
    }
    rows = [(e, "meals", c) for e, cents in claims.items() for c in cents]
    frame = pd.DataFrame(rows, columns=["employee_id", "category", "amount_cents"])
    frame["claim_id"] = np.arange(len(frame))
    tests = pd.DataFrame(
        [
            {
                "employee_id": "E1",
                "behaviour": "threshold",
                "observed": 5.0,
                "expected": 0.5,
                "p_adjusted": 0.001,
                "rejected": True,
                "effect": 4.5,
            }
        ]
    )
    applic = category_applicability(frame)
    assert not applic.loc["meals", "fixed"]
    ranked = _rank_employees(tests, frame, PeerModel(frame), applic)
    assert ranked["exposure"].tolist() == [324.0]


def test_stricter_fdr_never_flags_more(seed17):
    ledger, result = seed17
    strict = run_audit(ledger, seed=17, fdr=0.01)
    assert set(strict.flagged["employee_id"]) <= set(result.flagged["employee_id"])
    assert strict.tests["rejected"].sum() <= result.tests["rejected"].sum()


def test_naive_rule_flags_hundreds_of_clean_employees(seed17):
    ledger, _ = seed17
    score = naive_rule(ledger.claims, ledger.truth)
    assert score["clean_employees"] == 1189
    assert score["clean_flagged"] >= 300
    assert score["clean_low_volume"] > 0
    assert score["clean_low_volume_flagged"] >= 0.8 * score["clean_low_volume"]


def test_naive_rule_flags_exact_benford_draws_at_small_n():
    assert ideal_benford_flag_rate(10, trials=500, seed=1) > 0.95
    assert ideal_benford_flag_rate(200, trials=500, seed=1) < ideal_benford_flag_rate(
        25, trials=500, seed=1
    )
    assert ideal_benford_flag_rate(5000, trials=500, seed=1) < 0.01
