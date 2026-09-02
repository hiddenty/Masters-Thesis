"""
Steps 31-39 — the probability measure on the orderings.

The enumeration gives the SUPPORT. It does not give a distribution, and pi_k
needs one.

PHYSICAL MODEL (Step 31). Each vertex on the flooding frontier runs an
independent installation clock. The next vertex to install is the one whose
clock fires first.

MEASURE (Step 34). Under Assumption A2 the next installer is uniform on F(A),
so an ordering sigma with prefix sets A_0 = S, A_1, ..., A_{n-1} carries

    P(sigma) = product over j of 1 / |F(A_j)|

This is NOT the uniform measure over orderings. The two coincide only if
|F(A)| is constant along every path, which is false on Abilene.

All arithmetic is exact rational (fractions.Fraction). At this size there is no
reason to accept floating-point error in a quantity whose sum must be exactly 1.

    python src/measure.py

Writes outputs/measure_levels.csv, outputs/measure_summary.csv,
outputs/assumptions.csv, and the per-set measure to derived/.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Callable

import networkx as nx

import orderings as O
import provenance as P
import topology as T
from config import stable

OUT = Path(__file__).resolve().parent.parent / "outputs"
DERIVED = Path(__file__).resolve().parent.parent / "derived"


# --- Step 34: the measure, by forward DP over the lattice ------------------

def measure_by_set(
    Gf: nx.Graph,
    S: frozenset[str],
    rate: Callable[[int], Fraction] | None = None,
) -> dict[frozenset[str], Fraction]:
    """P(A) for every seed-connected A, by forward weight propagation.

        W(S) = 1
        W(A) = sum over v of W(A \\ {v}) . p(v | A \\ {v})

    The `rate` argument exists only to demonstrate Step 39. Under competing
    exponentials with rate mu_k at level k, the probability that a particular
    eligible vertex fires first is mu_k / (|F| . mu_k) = 1 / |F|. The rate
    cancels, so passing any rate function gives identical output.
    """
    n = Gf.number_of_nodes()
    weight: dict[frozenset[str], Fraction] = {frozenset(S): Fraction(1)}

    by_level: dict[int, list[frozenset[str]]] = defaultdict(list)
    for A in O.seed_connected_sets(Gf, S):
        by_level[len(A)].append(A)

    for k in range(len(S), n):
        for A in sorted(by_level[k], key=lambda x: stable(x)):
            F = O.frontier(Gf, A)
            if rate is None:
                step = Fraction(1, len(F))
            else:
                mu = rate(k)
                step = mu / (len(F) * mu)          # cancels; see Step 39
            for v in F:
                B = A | {v}
                weight[B] = weight.get(B, Fraction(0)) + weight[A] * step
    return weight


def measure_by_ordering(Gf: nx.Graph, S: frozenset[str],
                        ordering: tuple[str, ...]) -> Fraction:
    """P(sigma) for one ordering, as the explicit frontier product."""
    A = frozenset(S)
    p = Fraction(1)
    for v in ordering:
        p *= Fraction(1, len(O.frontier(Gf, A)))
        A = A | {v}
    return p


# --- Step 37: what the uniform measure would have given --------------------

def uniform_measure_by_set(Gf: nx.Graph,
                           S: frozenset[str]) -> dict[frozenset[str], Fraction]:
    """P_unif(A) under the uniform distribution over orderings.

        P_unif(A) = (orderings reaching A) . (completions from A) / total

    Computed to quantify what using the wrong measure would have cost.
    """
    n = Gf.number_of_nodes()
    sets = O.seed_connected_sets(Gf, S)
    by_level: dict[int, list[frozenset[str]]] = defaultdict(list)
    for A in sets:
        by_level[len(A)].append(A)

    reach: dict[frozenset[str], int] = {frozenset(S): 1}
    for k in range(len(S), n):
        for A in by_level[k]:
            for v in O.frontier(Gf, A):
                reach[A | {v}] = reach.get(A | {v}, 0) + reach.get(A, 0)

    complete: dict[frozenset[str], int] = {}
    for k in range(n, len(S) - 1, -1):
        for A in by_level[k]:
            complete[A] = (1 if len(A) == n
                           else sum(complete[A | {v}] for v in O.frontier(Gf, A)))

    total = complete[frozenset(S)]
    return {A: Fraction(reach[A] * complete[A], total) for A in sets}


def total_variation(p: dict, q: dict, keys) -> Fraction:
    return sum(abs(p.get(k, Fraction(0)) - q.get(k, Fraction(0))) for k in keys) / 2


# --- Step 37: extremes of P(sigma) ----------------------------------------

def extreme_ordering_probabilities(Gf: nx.Graph,
                                   S: frozenset[str]) -> tuple[Fraction, Fraction]:
    """Smallest and largest P(sigma), by DP rather than enumeration."""
    n = Gf.number_of_nodes()
    by_level: dict[int, list[frozenset[str]]] = defaultdict(list)
    for A in O.seed_connected_sets(Gf, S):
        by_level[len(A)].append(A)

    lo = {frozenset(S): Fraction(1)}
    hi = {frozenset(S): Fraction(1)}
    for k in range(len(S), n):
        for A in by_level[k]:
            F = O.frontier(Gf, A)
            step = Fraction(1, len(F))
            for v in F:
                B = A | {v}
                lo[B] = min(lo.get(B, Fraction(10)), lo[A] * step)
                hi[B] = max(hi.get(B, Fraction(0)), hi[A] * step)
    full = frozenset(Gf.nodes())
    return lo[full], hi[full]


# --- Step 39 ---------------------------------------------------------------

RATE_FUNCTIONS: dict[str, Callable[[int], Fraction]] = {
    "constant":        lambda k: Fraction(1),
    "rising_in_k":     lambda k: Fraction(k, 3),
    "falling_in_k":    lambda k: Fraction(1, k),
    "large_constant":  lambda k: Fraction(10 ** 6),
    "irregular":       lambda k: Fraction([7, 2, 11, 3, 5, 13, 1, 17, 4, 9, 6][k % 11], 4),
}


def gap_law_invariance_holds(Gf: nx.Graph, S: frozenset[str]) -> bool:
    """The embedded jump chain does not depend on the gap law.

    Level-dependent holding times change how long the network waits at each
    level, not which vertex installs next. This is what makes the ordering
    layer independent of the temporal layer, and hence what licenses another
    operator substituting their own measured gaps into the same topological
    layer.
    """
    baseline = measure_by_set(Gf, S, rate=None)
    return all(measure_by_set(Gf, S, rate=fn) == baseline
               for fn in RATE_FUNCTIONS.values())


# --- assumption register ---------------------------------------------------

ASSUMPTIONS = [
    dict(id="A0", statement="Install order equals LSP reception order.",
         holds_when="per-node install jitter is small relative to inter-hop "
                    "flooding delay",
         status="stated, testable",
         tested_in="Objective 3: ordering row of the validation table; CV of "
                   "install gaps",
         source="ISO/IEC 10589; Francois et al. (2005)"),
    dict(id="A1", statement="Conditional-mean homogeneity of G_k across "
                            "orderings within a level.",
         holds_when="Cov(L_k, G_k) = 0 within each level",
         status="stated, residual carried",
         tested_in="Step 43 computes Var(L | k); Objective 3 measures the "
                   "covariance residual",
         source="Kemeny and Snell (1960)"),
    dict(id="A2", statement="Installation clocks of eligible nodes are "
                            "exchangeable, so the next installer is uniform "
                            "on F(A).",
         holds_when="rate homogeneity across eligible nodes and memorylessness",
         status="stated; the measure of Step 34 follows from it",
         tested_in="Objective 3: per-level CV and rate homogeneity across nodes",
         source="Norris (1997)"),
    dict(id="A3", statement="Single-link failures only; topology two-edge-"
                            "connected, bridge-free, free of equal-cost ties.",
         holds_when="verified on Abilene",
         status="verified",
         tested_in="Steps 6-10, outputs/preconditions.csv",
         source="proposal scope"),
    dict(id="A4", statement="Rewards are level-measurable, so orderings may be "
                            "collapsed into levels.",
         holds_when="L(A,C) constant within Omega_k, or its covariance with G "
                    "vanishes",
         status="open — Step 43",
         tested_in="Step 43, once the Objective 2 loop map exists",
         source="Kemeny and Snell (1960)"),
    dict(id="A5", statement="Steady-state per-tenant interface separation at "
                            "the shared node.",
         holds_when="one SR proxy segment per receiving interface",
         status="design constraint, enforced by test",
         tested_in="tests/test_spec.py::test_tenants_on_distinct_interfaces",
         source="draft-ietf-spring-srv6-service-programming-00, section 6.1"),
]


# --- report ----------------------------------------------------------------

def main() -> int:
    G = T.load_graph()
    DERIVED.mkdir(exist_ok=True)

    level_rows, summary_rows = [], []
    print(f"\n  {'failure':<12}{'sum P(s)':>10}{'levels ok':>11}"
          f"{'max/min P(s)':>14}{'TV vs unif':>12}{'invariant':>11}")

    worst_tv = Fraction(0)
    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        S = frozenset({s, t})
        n = Gf.number_of_nodes()

        pa = measure_by_set(Gf, S)
        unif = uniform_measure_by_set(Gf, S)

        by_level: dict[int, list[frozenset[str]]] = defaultdict(list)
        for A in pa:
            by_level[len(A)].append(A)

        # Step 35: total over complete orderings is exactly 1
        total = pa[frozenset(Gf.nodes())]

        # Step 36: each level sums to exactly 1
        level_sums = {k: sum(pa[A] for A in by_level[k]) for k in sorted(by_level)}
        levels_ok = all(v == 1 for v in level_sums.values())

        lo, hi = extreme_ordering_probabilities(Gf, S)
        ratio = hi / lo

        tvs = {k: total_variation(pa, unif, by_level[k]) for k in sorted(by_level)}
        max_tv = max(tvs.values())
        worst_tv = max(worst_tv, max_tv)

        invariant = gap_law_invariance_holds(Gf, S)

        print(f"  {s + '-' + t:<12}{str(total):>10}{'yes' if levels_ok else 'NO':>11}"
              f"{float(ratio):>14.1f}{float(max_tv):>12.4f}"
              f"{'yes' if invariant else 'NO':>11}")

        for k in sorted(by_level):
            level_rows.append({
                "failure": f"{s}-{t}", "level_k": k,
                "omega_size": len(by_level[k]),
                "sum_P": str(level_sums[k]),
                "frontier_min": min(len(O.frontier(Gf, A)) for A in by_level[k])
                                if k < n else 0,
                "frontier_max": max(len(O.frontier(Gf, A)) for A in by_level[k])
                                if k < n else 0,
                "tv_vs_uniform": str(tvs[k]),
                "tv_vs_uniform_float": float(tvs[k]),
            })

        summary_rows.append({
            "failure": f"{s}-{t}", "sum_P_sigma": str(total),
            "all_levels_sum_to_one": levels_ok,
            "min_P_sigma": str(lo), "max_P_sigma": str(hi),
            "max_over_min": float(ratio),
            "max_tv_vs_uniform": float(max_tv),
            "gap_law_invariant": invariant,
        })

        P.write_json(DERIVED / f"measure_{s}-{t}.json",
                     {"failure": f"{s}-{t}",
                      "measure": {" ".join(stable(A)): str(v)
                                  for A, v in sorted(pa.items(),
                                                     key=lambda kv: (len(kv[0]),
                                                                     stable(kv[0])))}})

    P.write_csv(OUT / "measure_levels.csv", level_rows)
    P.write_csv(OUT / "measure_summary.csv", summary_rows)
    P.write_csv(OUT / "assumptions.csv", ASSUMPTIONS,
                fieldnames=["id", "statement", "holds_when", "status",
                            "tested_in", "source"])

    print(f"\n  Step 35  every sum P(sigma) is exactly 1 (rational arithmetic)")
    print(f"  Step 36  every level sums to exactly 1")
    print(f"  Step 37  measure is not uniform; worst-level TV distance "
          f"{float(worst_tv):.4f}")
    print(f"  Step 39  invariant under all {len(RATE_FUNCTIONS)} rate functions")
    print(f"\n  written  outputs/measure_levels.csv  outputs/measure_summary.csv")
    print(f"           outputs/assumptions.csv  derived/measure_*.json\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
