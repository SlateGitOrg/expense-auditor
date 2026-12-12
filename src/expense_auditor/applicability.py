"""Which expense categories can be tested for digit behaviour and amount habits at all."""

from __future__ import annotations

import numpy as np
import pandas as pd

# A category needs amounts that spread over a range, not a handful of tariffs.
MIN_MAGNITUDE_SPAN = 0.5  # log10(p99 / p1) of the amounts
MAX_SINGLE_VALUE_SHARE = 0.25  # share of lines taken by the most common amount


def category_applicability(claims: pd.DataFrame) -> pd.DataFrame:
    """Per-category suitability table indexed by category.

    ``fixed`` categories are tariff-like (one amount takes a large share of the lines), so
    threshold, round-number and repeat habits are meaningless in them. ``benford_suitable``
    categories are non-fixed and span enough orders of magnitude for digit tests.
    """
    rows = []
    for category, group in claims.groupby("category", sort=True):
        cents = group["amount_cents"].to_numpy(dtype=float)
        low, high = np.percentile(cents, [1, 99])
        span = float(np.log10(high / low))
        top_share = float(group["amount_cents"].value_counts(normalize=True).iloc[0])
        fixed = top_share > MAX_SINGLE_VALUE_SHARE
        rows.append(
            {
                "category": category,
                "n_claims": len(group),
                "magnitude_span": span,
                "top_value_share": top_share,
                "fixed": fixed,
                "benford_suitable": (not fixed) and span >= MIN_MAGNITUDE_SPAN,
            }
        )
    return pd.DataFrame(rows).set_index("category")
