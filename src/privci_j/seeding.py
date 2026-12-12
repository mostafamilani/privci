"""Deterministic seeding across Python random, NumPy, JAX, and DataSynthesizer."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

import jax
import numpy as np


@dataclass
class SeedState:
    """Container holding deterministic PRNG state across libraries."""

    seed: int
    np_rng: np.random.Generator
    py_rng: random.Random
    jax_key: Any

    def split_jax_key(self, n: int = 1) -> Any:
        """Split and advance jax_key, returning 1 key or a list of n subkeys."""
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be an integer >= 1, got {n!r}.")
        keys = jax.random.split(self.jax_key, n + 1)
        self.jax_key = keys[0]
        if n == 1:
            return keys[1]
        return [keys[i] for i in range(1, n + 1)]


def set_global_seed(seed: int) -> SeedState:
    """Seed random, numpy (global + Generator), JAX, and DataSynthesizer deterministically."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}.")
    seed_int = int(seed)
    seed_u32 = seed_int & 0xFFFFFFFF

    try:
        from DataSynthesizer.lib import PrivBayes as ds_privbayes

        ds_privbayes.set_random_seed(seed_u32)
    except ImportError:
        pass

    random.seed(seed_int)
    np.random.seed(seed_u32)

    seed_u64 = seed_int & 0xFFFFFFFFFFFFFFFF
    seed_i63 = seed_int if -(1 << 63) <= seed_int < (1 << 63) else (seed_int & 0x7FFFFFFFFFFFFFFF)

    return SeedState(
        seed=seed_int,
        np_rng=np.random.default_rng(seed_u64 if seed_int < 0 else seed_int),
        py_rng=random.Random(seed_int),
        jax_key=jax.random.key(seed_i63),
    )
