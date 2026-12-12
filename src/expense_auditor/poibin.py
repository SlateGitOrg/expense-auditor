"""Exact Poisson-binomial distribution by dynamic programming."""

from __future__ import annotations

import numpy as np


def pmf(probabilities: np.ndarray) -> np.ndarray:
    """P(X = k) for k = 0..n where X is a sum of independent Bernoulli(p_i).

    Only additions and multiplications of non-negative numbers are used, so the small tail
    probabilities keep full relative precision.
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if p.size and (p.min() < 0.0 or p.max() > 1.0):
        raise ValueError("probabilities must lie in [0, 1]")
    dist = np.zeros(p.size + 1)
    dist[0] = 1.0
    for i, pi in enumerate(p):
        dist[1 : i + 2] = dist[1 : i + 2] * (1.0 - pi) + dist[0 : i + 1] * pi
        dist[0] *= 1.0 - pi
    return dist


def sf(k: int, probabilities: np.ndarray) -> float:
    """Upper tail P(X >= k)."""
    dist = pmf(probabilities)
    if k <= 0:
        return 1.0
    if k >= dist.size:
        return 0.0
    return float(min(1.0, dist[k:].sum()))
