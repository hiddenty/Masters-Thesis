"""
Objective 1 — seeding and determinism.

Every stochastic routine in the project draws from an RNG obtained here.
Nothing else calls random.seed(), np.random.seed(), or constructs its own
generator.

Two distinct sources of non-determinism are handled:

  1. The RNG stream, fixed by SEED below.

  2. Iteration order of sets and dicts keyed by strings. CPython randomises
     string hashing per process, so `list(some_set_of_node_names)` differs
     between runs even with the RNG seeded. Node labels here are city codes,
     so this bites. Use stable() wherever a collection is iterated or
     converted to a sequence.

Reproducibility is guaranteed within the environment pinned at Step 1
(Python 3.14.4, numpy 2.5.2). NumPy does not guarantee Generator stream
stability across releases, so the pin is what makes the seed sufficient.
Re-pinning numpy means re-recording any sampled result.
"""

from __future__ import annotations

import hashlib
from typing import Hashable, Iterable, Sequence, TypeVar

import numpy as np

# Project seed. Arbitrary but fixed; changing it invalidates every sampled
# result already recorded. Date the project was frozen.
SEED = 20260819

T = TypeVar("T", bound=Hashable)


def stable(items: Iterable[T]) -> tuple[T, ...]:
    """Canonical iteration order for any collection.

    Returns a sorted tuple, so the result is identical across processes
    regardless of PYTHONHASHSEED. Use this every time a set is iterated,
    indexed, or passed to an RNG.

        for v in stable(frontier): ...
        rng.choice(stable(frontier))

    Never `list(frontier)`. That is hash-ordered and silently irreproducible.
    """
    return tuple(sorted(items))


def rng_for(label: str) -> np.random.Generator:
    """An independent, reproducible generator for one named workstream.

    Each failure location gets its own stream, so results do not depend on
    the order in which locations are processed, and a location can be re-run
    in isolation and reproduce exactly.

    The child seed is derived with SHA-256 rather than the builtin hash(),
    which is itself randomised per process and would defeat the purpose.

        rng = rng_for("SNVA-DNVR")
    """
    digest = hashlib.sha256(f"{SEED}:{label}".encode("utf-8")).digest()
    entropy = int.from_bytes(digest[:16], "big")
    return np.random.default_rng(np.random.SeedSequence(entropy))


def draw_uniform(rng: np.random.Generator, options: Iterable[T]) -> T:
    """Draw one element uniformly. This is the frontier draw of Step 46.

    Sorting is applied internally, so callers cannot reintroduce the
    hash-order bug by passing a raw set.
    """
    seq: Sequence[T] = stable(options)
    if not seq:
        raise ValueError("empty option set — see the no-dead-end lemma, Step 22")
    return seq[int(rng.integers(len(seq)))]
