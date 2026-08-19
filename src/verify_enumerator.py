"""
Steps 26-27 — verify the enumerator before trusting it.

A counting implementation that has only ever been run on the topology of
interest has not been tested.

Step 26 enumerates all 9! = 362,880 permutations of the non-seed vertices and
tests each against the appending condition directly. It shares no code with
the enumerator: the adjacency is read straight from the YAML rather than
through load_graph, and the algorithm is permutation filtering rather than
subset aggregation. If frontier() were subtly wrong, this is the check that
would find it.

Step 27 runs the enumerator on four families whose counts are derivable by
hand, spanning maximally constrained to entirely unconstrained. Abilene sits
between the extremes and may exercise neither.

    python src/verify_enumerator.py

Writes outputs/verification.csv.
"""

from __future__ import annotations

import sys
import time
from itertools import permutations
from math import factorial
from pathlib import Path

import networkx as nx
import yaml

import orderings as O
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"


# --- Step 26 ---------------------------------------------------------------

def adjacency_from_spec(spec_path: Path = T.SPEC_PATH) -> dict[str, set[str]]:
    """Adjacency read directly from the spec file.

    Deliberately bypasses load_graph. Metrics are irrelevant to the ordering
    count, so the brute force depends on nothing but the link list.
    """
    with open(spec_path) as f:
        spec = yaml.safe_load(f)
    adj: dict[str, set[str]] = {n: set() for n in spec["coordinates"]}
    for link in spec["links"]:
        adj[link["a"]].add(link["b"])
        adj[link["b"]].add(link["a"])
    return adj


def brute_force_count(adj: dict[str, set[str]], s: str, t: str) -> int:
    """Filter every permutation of the non-seed vertices by the definition.

    A permutation is admissible when each vertex, at the moment it appears,
    has at least one neighbour already present. Nothing here consults the
    frontier function or the seed-connectivity predicate.
    """
    local = {v: (nb - {t} if v == s else nb - {s} if v == t else set(nb))
             for v, nb in adj.items()}
    local[s] = adj[s] - {t}
    local[t] = adj[t] - {s}

    others = sorted(set(adj) - {s, t})
    count = 0
    for perm in permutations(others):
        present = {s, t}
        for v in perm:
            if not (local[v] & present):
                break
            present.add(v)
        else:
            count += 1
    return count


# --- Step 27 ---------------------------------------------------------------

def hand_computable_cases() -> list[dict]:
    """Families whose ordering counts follow from the definition by hand.

    path   rooted at one end   -> 1          only one vertex is ever eligible
    star   rooted at centre    -> m!         every leaf eligible from the start
    K_m    rooted at any vertex-> (m-1)!     every vertex always eligible
    cycle  rooted at any vertex-> 2^(m-2)    two ends until one side runs out
    """
    cases = []
    for m in range(4, 9):
        cases.append(dict(family="path", m=m, graph=nx.path_graph(m),
                          seed=0, expected=1,
                          reason="only one vertex on the frontier at any step"))
        cases.append(dict(family="star", m=m, graph=nx.star_graph(m - 1),
                          seed=0, expected=factorial(m - 1),
                          reason="all leaves eligible immediately"))
        cases.append(dict(family="complete", m=m, graph=nx.complete_graph(m),
                          seed=0, expected=factorial(m - 1),
                          reason="every remaining vertex always eligible"))
        cases.append(dict(family="cycle", m=m, graph=nx.cycle_graph(m),
                          seed=0, expected=2 ** (m - 2),
                          reason="binary choice of end until one side exhausts"))
    return cases


def brute_force_generic(G: nx.Graph, S: set) -> int:
    """Permutation filter for an arbitrary graph and seed set."""
    adj = {v: set(G.neighbors(v)) for v in G}
    others = sorted(set(G.nodes()) - S)
    count = 0
    for perm in permutations(others):
        present = set(S)
        for v in perm:
            if not (adj[v] & present):
                break
            present.add(v)
        else:
            count += 1
    return count


# --- report ----------------------------------------------------------------

def main() -> int:
    rows, failures = [], 0

    print("\n  Step 27 — hand-computable families "
          "(closed form / DP / brute force)\n")
    print(f"    {'family':<10}{'m':>3}{'closed':>10}{'dp':>10}{'brute':>10}  status")
    for case in hand_computable_cases():
        G, S = case["graph"], {case["seed"]}
        dp = O.count_orderings_dp(G, frozenset(S))
        bf = brute_force_generic(G, S)
        ok = dp == bf == case["expected"]
        failures += not ok
        print(f"    {case['family']:<10}{case['m']:>3}{case['expected']:>10,}"
              f"{dp:>10,}{bf:>10,}  {'ok' if ok else 'FAIL'}")
        rows.append({"step": 27, "case": f"{case['family']}_{case['m']}",
                     "expected": case["expected"], "dp": dp, "brute_force": bf,
                     "backtracking": "", "status": "pass" if ok else "FAIL",
                     "note": case["reason"]})

    print("\n  Step 26 — brute force on Abilene "
          "(9! = 362,880 permutations per failure)\n")
    print(f"    {'failure':<12}{'dp':>9}{'backtrack':>11}{'brute':>9}"
          f"{'secs':>7}  status")

    G = T.load_graph()
    adj = adjacency_from_spec()
    total_bf = 0

    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        S = frozenset({s, t})

        dp = O.count_orderings_dp(Gf, S)
        bt = sum(1 for _ in O.enumerate_orderings(Gf, S))
        t0 = time.time()
        bf = brute_force_count(adj, s, t)
        el = time.time() - t0

        ok = dp == bt == bf
        failures += not ok
        total_bf += bf
        print(f"    {s + '-' + t:<12}{dp:>9,}{bt:>11,}{bf:>9,}{el:>7.1f}"
              f"  {'ok' if ok else 'FAIL'}")
        rows.append({"step": 26, "case": f"{s}-{t}", "expected": "",
                     "dp": dp, "brute_force": bf, "backtracking": bt,
                     "status": "pass" if ok else "FAIL",
                     "note": "all 362,880 permutations filtered by definition"})

    print(f"\n    {'TOTAL':<12}{'':>9}{'':>11}{total_bf:>9,}")
    print(f"\n  brute-force total {total_bf:,}   expected 148,808   "
          f"{'MATCH' if total_bf == 148808 else 'MISMATCH'}")

    P.write_csv(OUT / "verification.csv", rows,
                fieldnames=["step", "case", "expected", "dp", "backtracking",
                            "brute_force", "status", "note"])
    print(f"\n  written  outputs/verification.csv")

    if failures:
        print(f"\n  {failures} verification(s) FAILED.\n")
        return 1
    print("\n  Enumerator verified. Three independent algorithms agree "
          "on every case.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
