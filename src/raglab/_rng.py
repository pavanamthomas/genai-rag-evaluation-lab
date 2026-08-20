"""Shared random-number construction.

Problem
    Retrieval laboratories need a single, inspectable source of randomness
    for hashing seeds and any Monte Carlo splits.
Assumptions
    Callers either pass an integer seed, an existing Generator, or None.
Why this method
    ``numpy.random.Generator`` is the current NumPy RNG; a thin wrapper
    keeps every module on the same default seed (2026).
Alternative
    A global ``np.random.seed`` call. That mutates process state and
    couples unrelated tests.
What can go wrong
    Sharing one Generator across two experiments that were meant to be
    independent correlates their draws.
Independent check
    Tests that need independence pass a second seed explicitly.
Can conclude
    A given seed reconstructs the same Generator family.
Cannot conclude
    Cryptographic quality, or that a hash embedder is a random projection
    in the Johnson–Lindenstrauss sense.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SEED = 2026


def get_rng(seed: int | np.random.Generator | None = DEFAULT_SEED) -> np.random.Generator:
    """Return a NumPy Generator.

    Parameters
    ----------
    seed
        Integer seed, an existing Generator, or ``None`` for
        non-reproducible draws from the OS entropy pool.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(int(seed))
