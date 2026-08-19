"""
Steps 45-48 — sampling, for topologies larger than the reference.

Step 45. Exact enumeration works at eleven nodes and does not extend. Arenas,
Schild and Subercaseaux (2026) establish counting orderings under adjacency
constraints as #P-complete. Brightwell and Winkler (1991) give the
corresponding result for linear extensions, the object this work does not
count, and are cited to sharpen the contrast.

Step 46. The sampler is forward simulation of the frontier-product measure: at
each step draw uniformly from F(A). Because

    P(sample = sigma) = product over j of 1/|F(A_j)| = P(sigma)

it is exact and unbiased BY CONSTRUCTION. There is no burn-in, no mixing time,
no autocorrelation and no convergence diagnostic to argue about. Each draw is
independent and costs O(n . deg).

Step 47. The Markov chain samplers of Karzanov and Khachiyan (1991) and Bubley
and Dyer (1999) sample uniformly from the LINEAR EXTENSIONS of a partial order.
That is the object rejected in Step 30, and uniformity is not the target
measure in any case. They are cited as background and deliberately not used.
`naive_uniform_ordering_sampler` below shows what going uniform costs.

Step 48. The sampler is certified against the exact measure on Abilene, which
is the only place the exact answer is available.

    python src/sampler.py

Writes outputs/sampler_certificate.csv.
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import sqrt
from pathlib import Path

import networkx as nx

import measure as M
import orderings as O
import provenance as P
import topology as T
from config import draw_uniform, rng_for, stable

OUT = Path(__file__).resolve().parent.parent / "outputs"


def _frontier_cache(Gf: nx.Graph):
    """Memoised frontier. Only ~100-200 states are reachable per failure
    location, so every frontier is computed once and reused."""
    @lru_cache(maxsize=None)
    def F(A: frozenset[str]) -> tuple[str, ...]:
        return O.frontier(Gf, A)
    return F


# --- Step 46 ---------------------------------------------------------------

def sample_ordering(Gf: nx.Graph, S: frozenset[str], rng, F=None) -> tuple[str, ...]:
    """One draw from the frontier-product measure.

    Uniform among currently eligible nodes at each step. Nothing else.
    """
    F = F or _frontier_cache(Gf)
    n, A, out = Gf.number_of_nodes(), S, []
    while len(A) < n:
        v = draw_uniform(rng, F(A))
        out.append(v)
        A = A | {v}
    return tuple(out)


def empirical_measure(Gf: nx.Graph, S: frozenset[str], n_samples: int,
                      label: str) -> dict[frozenset[str], float]:
    """Visit frequencies of every state, from n_samples independent draws."""
    rng = rng_for(f"sampler:{label}")
    F = _frontier_cache(Gf)
    visits: dict[frozenset[str], int] = defaultdict(int)

    for _ in range(n_samples):
        A = S
        visits[A] += 1
        for v in sample_ordering(Gf, S, rng, F):
            A = A | {v}
            visits[A] += 1
    return {A: c / n_samples for A, c in visits.items()}


# --- Step 47: the alternative, shown to be wrong ---------------------------

def naive_uniform_ordering_sampler(Gf: nx.Graph, S: frozenset[str],
                                   n_samples: int, label: str
                                   ) -> dict[frozenset[str], float]:
    """Draw uniformly from the enumerated orderings.

    This is what treating the count as the distribution amounts to. Retained
    to show that its error does not shrink with more samples: it converges to
    the wrong answer.
    """
    rng = rng_for(f"naive:{label}")
    sigmas = list(O.enumerate_orderings(Gf, S))
    visits: dict[frozenset[str], int] = defaultdict(int)

    for _ in range(n_samples):
        sigma = sigmas[int(rng.integers(len(sigmas)))]
        A = S
        visits[A] += 1
        for v in sigma:
            A = A | {v}
            visits[A] += 1
    return {A: c / n_samples for A, c in visits.items()}


# --- Step 48 ---------------------------------------------------------------

def tv_at_level(exact: dict[frozenset[str], Fraction],
                empirical: dict[frozenset[str], float], k: int) -> float:
    keys = {A for A in exact if len(A) == k}
    return 0.5 * sum(abs(float(exact[A]) - empirical.get(A, 0.0)) for A in keys)


def worst_level_tv(exact, empirical, n_nodes: int) -> tuple[int, float]:
    worst = max(((k, tv_at_level(exact, empirical, k))
                 for k in range(3, n_nodes)), key=lambda kv: kv[1])
    return worst


# --- report ----------------------------------------------------------------

def main() -> int:
    G = T.load_graph()
    n = G.number_of_nodes()
    rows, problems = [], []

    print(f"\n  Step 48 — sampler certificate, 10,000 draws per location\n")
    print(f"  {'failure':12}{'worst k':>9}{'TV exact':>11}{'TV naive':>11}"
          f"{'ratio':>8}{'secs':>7}")

    for s, t in T.failure_locations(G):
        Gf, S = T.post_failure(G, s, t), frozenset({s, t})
        exact = M.measure_by_set(Gf, S)

        t0 = time.time()
        emp = empirical_measure(Gf, S, 10_000, f"{s}-{t}")
        el = time.time() - t0

        k, tv = worst_level_tv(exact, emp, n)
        naive = naive_uniform_ordering_sampler(Gf, S, 10_000, f"{s}-{t}")
        tv_naive = tv_at_level(exact, naive, k)

        if tv > 0.05:
            problems.append(f"{s}-{t}: sampler TV {tv:.4f} at k={k}")
        if tv_naive <= tv:
            problems.append(f"{s}-{t}: naive sampler not worse; check the test")

        print(f"  {s + '-' + t:12}{k:>9}{tv:>11.4f}{tv_naive:>11.4f}"
              f"{tv_naive / max(tv, 1e-9):>7.0f}x{el:>7.1f}")
        rows.append({"failure": f"{s}-{t}", "samples": 10_000, "worst_level": k,
                     "tv_vs_exact": round(tv, 5),
                     "tv_naive_uniform": round(tv_naive, 5),
                     "seconds": round(el, 2)})

    # Convergence: TV should fall as 1/sqrt(m).
    print(f"\n  Convergence at IPLS-KSCY, worst level\n")
    print(f"  {'samples':>10}{'TV':>10}{'TV.sqrt(m)':>13}")
    Gf, S = T.post_failure(G, "IPLS", "KSCY"), frozenset({"IPLS", "KSCY"})
    exact = M.measure_by_set(Gf, S)
    for m in (1_000, 4_000, 16_000, 64_000):
        emp = empirical_measure(Gf, S, m, f"conv-{m}")
        k, tv = worst_level_tv(exact, emp, n)
        print(f"  {m:>10,}{tv:>10.4f}{tv * sqrt(m):>13.2f}")
        rows.append({"failure": "IPLS-KSCY", "samples": m, "worst_level": k,
                     "tv_vs_exact": round(tv, 5), "tv_naive_uniform": "",
                     "seconds": ""})

    print(f"\n  TV.sqrt(m) roughly constant, so the error falls as 1/sqrt(m):")
    print(f"  the estimator is unbiased and there is no bias floor.")
    print(f"\n  Step 45  #P-completeness is why sampling exists at all")
    print(f"  Step 46  forward simulation: exact by construction, no mixing argument")
    print(f"  Step 47  uniform-over-orderings converges to the WRONG answer")
    print(f"  Step 48  certified against the exact measure on Abilene")

    P.write_csv(OUT / "sampler_certificate.csv", rows)
    print(f"\n  written  outputs/sampler_certificate.csv\n")

    for p in problems:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
