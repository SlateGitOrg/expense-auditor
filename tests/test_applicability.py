import numpy as np
import pandas as pd

from expense_auditor.applicability import category_applicability


def test_seed17_categories(seed17):
    ledger, _ = seed17
    table = category_applicability(ledger.claims)
    included = set(table.index[table["benford_suitable"]])
    assert included == {"airfare", "hotel", "meals", "taxi", "mileage"}
    assert set(table.index[table["fixed"]]) == {"per_diem", "parking"}
    assert table.loc["per_diem", "top_value_share"] > 0.6
    assert table.loc["mileage", "magnitude_span"] > 1.5


def test_narrow_range_without_a_dominant_value_is_excluded():
    rng = np.random.default_rng(0)
    claims = pd.DataFrame(
        {
            "category": ["narrow"] * 2000 + ["wide"] * 2000,
            "amount_cents": np.concatenate(
                [rng.integers(10000, 12000, 2000), rng.integers(500, 90000, 2000)]
            ),
        }
    )
    table = category_applicability(claims)
    assert not table.loc["narrow", "fixed"]
    assert not table.loc["narrow", "benford_suitable"]
    assert table.loc["wide", "benford_suitable"]


def test_single_dominant_value_marks_a_category_fixed():
    claims = pd.DataFrame(
        {"category": ["tariff"] * 10, "amount_cents": [1200] * 6 + [1800] * 2 + [2500] * 2}
    )
    table = category_applicability(claims)
    assert table.loc["tariff", "fixed"]
    assert table.loc["tariff", "top_value_share"] == 0.6
