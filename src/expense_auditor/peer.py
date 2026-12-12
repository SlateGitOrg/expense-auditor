"""Leave-one-out category peer rates and the expected counts an employee's mix implies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .benford import first_digits
from .simulate import RECEIPT_LIMIT_CENTS

THRESHOLD_WINDOW_CENTS = 500  # claims in [limit - $5, limit)
ROUND_UNIT_CENTS = 500  # whole multiples of $5


def is_threshold(cents: np.ndarray, limit: int = RECEIPT_LIMIT_CENTS) -> np.ndarray:
    """True for amounts in [limit - $5, limit)."""
    cents = np.asarray(cents)
    return (cents >= limit - THRESHOLD_WINDOW_CENTS) & (cents < limit)


def is_round(cents: np.ndarray) -> np.ndarray:
    """True for amounts that are whole multiples of $5."""
    return np.asarray(cents) % ROUND_UNIT_CENTS == 0


class PeerModel:
    """Category-level peer statistics with each employee's own claims left out.

    An employee is never compared with a peer rate that contains their own claims, so a heavy
    gamer cannot raise the bar they are judged against.
    """

    def __init__(self, claims: pd.DataFrame, limit: int = RECEIPT_LIMIT_CENTS):
        self.limit = limit
        self.categories = tuple(sorted(claims["category"].unique()))
        self._cat_index = {c: i for i, c in enumerate(self.categories)}
        self.employee_ids = tuple(sorted(claims["employee_id"].unique()))
        self._emp_index = {e: i for i, e in enumerate(self.employee_ids)}

        self.cat = claims["category"].map(self._cat_index).to_numpy(dtype=np.int64)
        self.emp = claims["employee_id"].map(self._emp_index).to_numpy(dtype=np.int64)
        self.cents = claims["amount_cents"].to_numpy(dtype=np.int64)
        self.claim_id = claims["claim_id"].to_numpy(dtype=np.int64)

        n_cat = len(self.categories)
        self.digit = first_digits(self.cents)
        self._thr = is_threshold(self.cents, limit)
        self._rnd = is_round(self.cents)
        self.total_n = np.bincount(self.cat, minlength=n_cat).astype(float)
        self.total_thr = np.bincount(self.cat, weights=self._thr, minlength=n_cat)
        self.total_rnd = np.bincount(self.cat, weights=self._rnd, minlength=n_cat)
        self.total_dig = np.zeros((n_cat, 9))
        np.add.at(self.total_dig, (self.cat, self.digit - 1), 1.0)

        order = np.argsort(self.emp, kind="stable")
        bounds = np.searchsorted(self.emp[order], np.arange(len(self.employee_ids) + 1))
        self._rows = [order[bounds[i] : bounds[i + 1]] for i in range(len(self.employee_ids))]

        self._values: list[np.ndarray] = []
        self._value_counts: list[np.ndarray] = []
        for code in range(n_cat):
            vals, counts = np.unique(self.cents[self.cat == code], return_counts=True)
            self._values.append(vals)
            self._value_counts.append(counts)

    def rows(self, employee_id: str) -> np.ndarray:
        """Row positions of an employee's claims in the ledger the model was built from."""
        return self._rows[self._emp_index[employee_id]]

    def category_codes(self, names: list[str] | tuple[str, ...]) -> np.ndarray:
        return np.array([self._cat_index[n] for n in names], dtype=np.int64)

    def _own_counts(self, rows: np.ndarray, flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_cat = len(self.categories)
        own_n = np.bincount(self.cat[rows], minlength=n_cat).astype(float)
        own_k = np.bincount(self.cat[rows], weights=flags[rows], minlength=n_cat)
        return own_n, own_k

    def loo_rates(self, rows: np.ndarray, behaviour: str) -> np.ndarray:
        """Per-category peer rate of ``behaviour`` (threshold or round), employee excluded."""
        flags, totals = (
            (self._thr, self.total_thr) if behaviour == "threshold" else (self._rnd, self.total_rnd)
        )
        own_n, own_k = self._own_counts(rows, flags)
        peers_n = self.total_n - own_n
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(peers_n > 0, (totals - own_k) / peers_n, 0.0)
        return np.clip(rate, 0.0, 1.0)

    def claim_probabilities(self, rows: np.ndarray, behaviour: str) -> np.ndarray:
        """Per-claim chance of the behaviour given the claim's category and the peer rates."""
        return self.loo_rates(rows, behaviour)[self.cat[rows]]

    def loo_digit_profiles(self, rows: np.ndarray) -> np.ndarray:
        """Per-category first-digit distribution of peers (n_categories x 9), employee excluded."""
        own = np.zeros_like(self.total_dig)
        np.add.at(own, (self.cat[rows], self.digit[rows] - 1), 1.0)
        peers = self.total_dig - own
        sums = peers.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sums > 0, peers / sums, 1.0 / 9.0)

    def expected_digit_probs(self, rows: np.ndarray) -> np.ndarray:
        """First-digit distribution the employee's own category mix predicts from peers."""
        profiles = self.loo_digit_profiles(rows)
        return profiles[self.cat[rows]].mean(axis=0)

    def peer_pool(self, category_code: int, exclude_rows: np.ndarray) -> np.ndarray:
        """Amounts (cents) of every peer claim in a category, the employee's own removed."""
        mask = self.cat == category_code
        mask[exclude_rows] = False
        return np.sort(self.cents[mask])  # sorted so draws do not depend on ledger row order

    def peer_value_frequency(self, category_code: int, value: int, own_rows: np.ndarray) -> float:
        """Share of peer claims in a category that carry exactly ``value`` cents (floored).

        The floor of half a claim keeps a never-seen amount from getting probability zero,
        which would make any repeat look impossible.
        """
        vals, counts = self._values[category_code], self._value_counts[category_code]
        pos = np.searchsorted(vals, value)
        seen = float(counts[pos]) if pos < vals.size and vals[pos] == value else 0.0
        own = own_rows[self.cat[own_rows] == category_code]
        seen -= float((self.cents[own] == value).sum())
        peers_n = self.total_n[category_code] - own.size
        return max(seen, 0.5) / max(peers_n, 1.0)

    def peer_collision_probability(self, category_code: int, own_rows: np.ndarray) -> float:
        """Chance that two distinct peer claims in a category carry the same cents value.

        This is the average per-amount probability of a peer draw, so it is the honest floor
        for the chance of any one amount: an unseen or rare amount is not nearly as unlikely
        as its sample count suggests, because the ledger holds only a sample of the amounts a
        category can produce. The employee's own claims are left out.
        """
        vals, counts = self._values[category_code], self._value_counts[category_code]
        peer = counts.astype(float)
        own = own_rows[self.cat[own_rows] == category_code]
        if own.size:
            own_vals, own_counts = np.unique(self.cents[own], return_counts=True)
            peer[np.searchsorted(vals, own_vals)] -= own_counts
        peers_n = float(peer.sum())
        if peers_n < 2:
            return 1.0
        return float((peer * (peer - 1.0)).sum() / (peers_n * (peers_n - 1.0)))
