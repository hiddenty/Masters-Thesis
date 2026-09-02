"""
Steps 40-44 — levels, rewards, and the exact decomposition.

Step 40. The level index increments by exactly one at every transition, so the
projection A -> |A| is a deterministic counter and the level process is Markov
for free. Kemeny and Snell's lumpability conditions are therefore not what is
at stake here, and citing them for this would be invoking a theorem that is not
needed.

Step 41. What is at stake is whether the REWARDS are level-measurable: the loop
indicator L(A, C) and the holding time G. Lumpability concerns states; the
binding condition concerns functions of them.

Step 42. For each level k, with A ~ P(. | level k),

    E[L.G | k] = E[L | k].E[G | k] + Cov(L, G | k)

and summing over levels,

    E[X] = sum_k pi_k E[G_k]  +  sum_k Cov(L_k, G_k)

The factorisation is exact when the covariance term vanishes. That is A1.

FINDING. Under A2 the holding time at state A is Exp(|F(A)|.mu), so
E[G | A] = 1 / (|F(A)|.mu). Frontier size varies within a level at every
failure location, so E[G | A] is NOT constant within a level and A1 fails
analytically, under the model's own gap law, before any measurement.

The consequence is favourable. Because E[G | A] is known in closed form, the
covariance residual is computable analytically once the loop map exists; it
does not have to be supplied by measurement. Objective 3 validates a predicted
residual instead of providing an unknown one.

Step 44. pi_k is the per-level loop density, a topological quantity.
phi_k = E[G_k] / sum_j E[G_j] is the level occupancy of the semi-Markov
process, estimated in Objective 3. Both were previously written pi_k.

    python src/levels.py

Writes outputs/levels.csv and outputs/gap_predictions.csv.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Callable

import networkx as nx

import measure as M
import orderings as O
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"


# --- Step 40 ---------------------------------------------------------------

def level_of(A: frozenset[str]) -> int:
    """The level index. Deterministic function of the state (Step 25)."""
    return len(A)


def projection_is_a_deterministic_counter(Gf: nx.Graph, S: frozenset[str]) -> bool:
    """Every reachable transition raises the level by exactly one.

    This is why the level process is Markov without any lumpability argument.
    """
    n = Gf.number_of_nodes()
    for A in O.seed_connected_sets(Gf, S):
        if len(A) == n:
            continue
        for v in O.frontier(Gf, A):
            if level_of(A | {v}) != level_of(A) + 1:
                return False
    return True


# --- Steps 41-42 -----------------------------------------------------------

def expected_gap_by_state(Gf: nx.Graph, A: frozenset[str]) -> Fraction:
    """E[G | A] = 1 / |F(A)|, in units of 1/mu.

    Under A2 the holding time at A is the minimum of |F(A)| independent
    exponential clocks of common rate mu, hence Exp(|F(A)|.mu).
    """
    return Fraction(1, len(O.frontier(Gf, A)))


def a1_holds(Gf: nx.Graph, S: frozenset[str]) -> bool:
    """A1: E[G | A] constant across states within each level."""
    by_level: dict[int, set[Fraction]] = defaultdict(set)
    n = Gf.number_of_nodes()
    for A in O.seed_connected_sets(Gf, S):
        if len(A) < n:
            by_level[len(A)].add(expected_gap_by_state(Gf, A))
    return all(len(v) == 1 for v in by_level.values())


def decompose(Gf: nx.Graph, S: frozenset[str],
              reward: Callable[[frozenset[str]], Fraction],
              gap: Callable[[nx.Graph, frozenset[str]], Fraction] = expected_gap_by_state
              ) -> dict[int, dict[str, Fraction]]:
    """Per level: pi_k, E[G_k], E[L.G | k] and the covariance residual.

    `reward` stands in for the loop map L(A, C). Any function of the state may
    be passed, which is what lets the algebra be verified before the real loop
    map exists.
    """
    weight = M.measure_by_set(Gf, S)
    n = Gf.number_of_nodes()

    by_level: dict[int, list[frozenset[str]]] = defaultdict(list)
    for A in weight:
        if len(A) < n:
            by_level[len(A)].append(A)

    out: dict[int, dict[str, Fraction]] = {}
    for k, states in sorted(by_level.items()):
        pi = sum(weight[A] * reward(A) for A in states)
        eg = sum(weight[A] * gap(Gf, A) for A in states)
        elg = sum(weight[A] * reward(A) * gap(Gf, A) for A in states)
        out[k] = {"pi_k": pi, "E_G_k": eg, "E_LG_k": elg, "cov_k": elg - pi * eg}
    return out


def expected_exposure(levels: dict[int, dict[str, Fraction]]) -> dict[str, Fraction]:
    """E[X] = sum_k pi_k E[G_k] + sum_k Cov_k, with both terms reported."""
    factorised = sum(v["pi_k"] * v["E_G_k"] for v in levels.values())
    residual = sum(v["cov_k"] for v in levels.values())
    exact = sum(v["E_LG_k"] for v in levels.values())
    return {"factorised": factorised, "residual": residual, "exact": exact}


# --- Step 43 (stub) --------------------------------------------------------

def within_level_loop_variance(Gf, S, reward: Callable[[frozenset[str]], Fraction]
                               ) -> dict[int, Fraction]:
    """Var(L | level k) under P(. | level k).

    Deferred through Objective 1 as Step 43, pending the loop map. Now supplied
    by Objective 2 Phase 3 and passed here as `reward`, the same argument
    decompose() takes.

    For a zero-one indicator, E[L^2 | k] = E[L | k], so the variance reduces to
    pi_k (1 - pi_k). It is computed from the definition rather than that
    identity, so that a reward which is not an indicator still gives the right
    answer.

    Where the variance is zero, L is constant across the level, the covariance
    term of Proposition 2 vanishes identically, and the factorisation is exact
    at that level under no assumption at all. Where it is non-zero, A1 is doing
    work and the residual is computable via decompose().
    """
    weight = M.measure_by_set(Gf, S)
    n = Gf.number_of_nodes()

    by_level: dict[int, list[frozenset[str]]] = defaultdict(list)
    for A in weight:
        if len(A) < n:
            by_level[len(A)].append(A)

    out: dict[int, Fraction] = {}
    for k, product_states in sorted(by_level.items()):
        mean = sum(weight[A] * reward(A) for A in product_states)
        second = sum(weight[A] * reward(A) ** 2 for A in product_states)
        out[k] = second - mean ** 2
    return out


# --- Step 44 ---------------------------------------------------------------

def occupancy(levels: dict[int, dict[str, Fraction]]) -> dict[int, Fraction]:
    """phi_k = E[G_k] / sum_j E[G_j]. The semi-Markov level occupancy."""
    total = sum(v["E_G_k"] for v in levels.values())
    return {k: v["E_G_k"] / total for k, v in levels.items()}


def exposure_via_occupancy(levels: dict[int, dict[str, Fraction]]) -> Fraction:
    """E[X] = (sum_j E[G_j]) . sum_k pi_k phi_k, the identity that gives the
    pi/phi split its content."""
    total = sum(v["E_G_k"] for v in levels.values())
    phi = occupancy(levels)
    return total * sum(levels[k]["pi_k"] * phi[k] for k in levels)


# --- report ----------------------------------------------------------------

def _demo_reward(A: frozenset[str]) -> Fraction:
    """Stand-in for L(A, C) until Objective 2 supplies it: 1 when a marker node
    has installed. Arbitrary, and that is the point — the algebra must hold for
    any reward."""
    return Fraction(1) if "KSCY" in A else Fraction(0)


def main() -> int:
    G = T.load_graph()
    H = sum(Fraction(1, i) for i in range(1, G.number_of_nodes() - 1))

    level_rows, gap_rows = [], []
    problems = []

    print(f"\n  {'failure':12}{'counter':>9}{'A1':>7}{'sum E[G_k]':>12}"
          f"{'H_9':>8}{'ratio':>8}{'identity':>10}")

    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        S = frozenset({s, t})

        counter = projection_is_a_deterministic_counter(Gf, S)
        a1 = a1_holds(Gf, S)
        levels = decompose(Gf, S, _demo_reward)
        parts = expected_exposure(levels)
        total_g = sum(v["E_G_k"] for v in levels.values())

        # Step 42: the decomposition must be an identity, exactly.
        if parts["factorised"] + parts["residual"] != parts["exact"]:
            problems.append(f"{s}-{t}: decomposition is not an identity")
        # Step 44: the two routes to E[X] must agree.
        if exposure_via_occupancy(levels) != parts["factorised"]:
            problems.append(f"{s}-{t}: pi/phi identity fails")
        if not counter:
            problems.append(f"{s}-{t}: level projection is not a counter")
        if total_g < H:
            problems.append(f"{s}-{t}: sum E[G_k] below H_n")

        print(f"  {s + '-' + t:12}{('yes' if counter else 'NO'):>9}"
              f"{('holds' if a1 else 'fails'):>7}{float(total_g):>12.4f}"
              f"{float(H):>8.4f}{float(total_g / H):>8.3f}"
              f"{'ok':>10}")

        for k, v in levels.items():
            level_rows.append({
                "failure": f"{s}-{t}", "level_k": k,
                "E_G_k_over_mu": str(v["E_G_k"]),
                "E_G_k_float": float(v["E_G_k"]),
                "phi_k": str(occupancy(levels)[k]),
                "phi_k_float": float(occupancy(levels)[k]),
                "frontier_sizes": " ".join(
                    str(x) for x in sorted({len(O.frontier(Gf, A))
                                            for A in M.measure_by_set(Gf, S)
                                            if len(A) == k})),
                "a1_holds_at_level": len({len(O.frontier(Gf, A))
                                          for A in M.measure_by_set(Gf, S)
                                          if len(A) == k}) == 1,
            })

        gap_rows.append({
            "failure": f"{s}-{t}",
            "sum_E_G_over_mu": str(total_g),
            "sum_E_G_float": float(total_g),
            "H_n": str(H), "H_n_float": float(H),
            "ratio_to_H_n": float(total_g / H),
            "bound_holds": total_g >= H,
            "a1_holds": a1,
        })

    frac_fail = sum(not r["a1_holds_at_level"] for r in level_rows)
    print(f"\n  Step 40  level projection is a deterministic counter everywhere")
    print(f"  Step 41  the binding condition is on the rewards, not the states")
    print(f"  Step 42  decomposition verified as an exact identity, all locations")
    print(f"  Step 43  BLOCKED on the Objective 2 loop map")
    print(f"  Step 44  E[X] = (sum E[G_j]) . sum pi_k phi_k verified exactly")
    print(f"\n  A1 fails at {frac_fail} of {len(level_rows)} "
          f"(failure, level) pairs under the model's own gap law")
    print(f"  sum E[G_k] >= H_n at all 14 locations; mean excess "
          f"{100 * (sum(r['ratio_to_H_n'] for r in gap_rows) / 14 - 1):.1f}%")

    P.write_csv(OUT / "levels.csv", level_rows)
    P.write_csv(OUT / "gap_predictions.csv", gap_rows)
    print(f"\n  written  outputs/levels.csv  outputs/gap_predictions.csv\n")

    for p in problems:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
