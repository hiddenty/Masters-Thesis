"""
Steps 18-25 — the flooding-consistent update orderings.

DEFINITION (Step 18). A successive vertex ordering rooted at the seed set S is
a sequence sigma = (v_1, ..., v_n) of the vertices of V \\ S such that for every
j, v_j has at least one neighbour in the post-failure graph inside

    A_{j-1} = S union {v_1, ..., v_{j-1}}.

The appending condition is that AT LEAST ONE neighbour has already installed,
not that all predecessors have. IS-IS floods an LSP on receipt, before its own
route computation completes (ISO/IEC 10589), so one predecessor suffices. The
all-predecessors condition gives the linear extensions of a breadth-first level
poset, which is the abandoned model retained here for comparison only.

Levels are indexed by |A|, including both seeds, so k runs from 2 to 11.

    python src/orderings.py

Writes outputs/ordering_counts.csv, outputs/omega_levels.csv, and the full
enumerations to derived/ (excluded from version control, tracked by manifest).
"""

from __future__ import annotations

import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterator

import networkx as nx

import provenance as P
import topology as T
from config import stable

OUT = Path(__file__).resolve().parent.parent / "outputs"
DERIVED = Path(__file__).resolve().parent.parent / "derived"


# --- Step 19 ---------------------------------------------------------------

def frontier(Gf: nx.Graph, A: frozenset[str]) -> tuple[str, ...]:
    """F(A) = vertices not in A having at least one neighbour in A.

    Returned in canonical sorted order (Step 3), so enumeration output is
    byte-reproducible across processes.
    """
    return stable({v for a in A for v in Gf.neighbors(a) if v not in A})


# --- Step 20 ---------------------------------------------------------------

def is_seed_connected(Gf: nx.Graph, A: frozenset[str], S: frozenset[str]) -> bool:
    """S subset of A, and every connected component of Gf[A] contains a seed."""
    if not S <= A:
        return False
    return all(comp & S for comp in nx.connected_components(Gf.subgraph(A)))


def seed_connected_sets(Gf: nx.Graph, S: frozenset[str]) -> set[frozenset[str]]:
    """Every seed-connected subset, built by growth from S.

    Equivalently the reachable prefix sets — that equivalence is Step 21 and is
    tested rather than assumed.
    """
    seen = {frozenset(S)}
    queue = deque(seen)
    while queue:
        A = queue.popleft()
        for v in frontier(Gf, A):
            B = A | {v}
            if B not in seen:
                seen.add(B)
                queue.append(B)
    return seen


# --- Step 22 ---------------------------------------------------------------

def frontier_is_never_empty(Gf: nx.Graph, S: frozenset[str]) -> bool:
    """On a connected post-failure graph, F(A) is non-empty for every proper A,
    so no partial ordering dead-ends and the search needs no pruning."""
    n = Gf.number_of_nodes()
    return all(len(frontier(Gf, A)) > 0
               for A in seed_connected_sets(Gf, S) if len(A) < n)


# --- Step 23: backtracking -------------------------------------------------

def enumerate_orderings(Gf: nx.Graph, S: frozenset[str]) -> Iterator[tuple[str, ...]]:
    """Yield every successive vertex ordering, in deterministic order."""
    n = Gf.number_of_nodes()
    order: list[str] = []

    def walk(A: frozenset[str]):
        if len(A) == n:
            yield tuple(order)
            return
        F = frontier(Gf, A)
        assert F, "empty frontier — see the no-dead-end lemma, Step 22"
        for v in F:
            order.append(v)
            yield from walk(A | {v})
            order.pop()

    yield from walk(frozenset(S))


# --- Step 24: subset dynamic programming -----------------------------------

def count_orderings_dp(Gf: nx.Graph, S: frozenset[str]) -> int:
    """Count by dynamic programming over the seed-connected subsets.

    N(S) = 1;  N(A) = sum over v in A \\ S with a neighbour in A \\ {v},
                      where A \\ {v} is seed-connected, of N(A \\ {v}).

    Karp's subset schema. O(2^N . N).
    """
    nodes = stable(Gf.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    nbr = {v: frozenset(Gf.neighbors(v)) for v in nodes}
    full = (1 << len(nodes)) - 1

    mask = 0
    for s in S:
        mask |= 1 << idx[s]

    layer = {mask: 1}
    for _ in range(len(nodes) - len(S)):
        nxt: dict[int, int] = defaultdict(int)
        for A, count in layer.items():
            present = {nodes[i] for i in range(len(nodes)) if A >> i & 1}
            for v in stable(w for w in nodes
                            if not (A >> idx[w] & 1) and nbr[w] & present):
                nxt[A | (1 << idx[v])] += count
        layer = dict(nxt)
    return layer.get(full, 0)


def count_poset_linear_extensions(Gf: nx.Graph, S: frozenset[str]) -> int:
    """The abandoned model: a vertex waits for ALL its level-(L-1) neighbours.
    Retained for the comparison reported in Step 30."""
    lvl = {s: 0 for s in S}
    q = deque(stable(S))
    while q:
        u = q.popleft()
        for w in stable(Gf.neighbors(u)):
            if w not in lvl:
                lvl[w] = lvl[u] + 1
                q.append(w)
    preds = {v: frozenset(w for w in Gf.neighbors(v) if lvl[w] == lvl[v] - 1)
             for v in Gf if lvl[v] > 0}
    nodes = stable(v for v in Gf if lvl[v] > 0)
    idx = {v: i for i, v in enumerate(nodes)}
    full = (1 << len(nodes)) - 1

    layer = {0: 1}
    for _ in range(len(nodes)):
        nxt: dict[int, int] = defaultdict(int)
        for A, count in layer.items():
            done = {nodes[i] for i in range(len(nodes)) if A >> i & 1} | set(S)
            for v in nodes:
                if not (A >> idx[v] & 1) and preds[v] <= done:
                    nxt[A | (1 << idx[v])] += count
        layer = dict(nxt)
    return layer.get(full, 0)


# --- Step 25 ---------------------------------------------------------------

def omega_by_level(Gf: nx.Graph, S: frozenset[str]) -> dict[int, list[frozenset[str]]]:
    """Omega_k, the seed-connected subsets of size k, for k = |S| .. N."""
    levels: dict[int, list[frozenset[str]]] = defaultdict(list)
    for A in seed_connected_sets(Gf, S):
        levels[len(A)].append(A)
    return {k: sorted(levels[k], key=lambda A: stable(A)) for k in sorted(levels)}


# --- report ----------------------------------------------------------------

def main() -> int:
    G = T.load_graph()
    DERIVED.mkdir(exist_ok=True)

    count_rows, level_rows = [], []
    total_flood = total_poset = 0
    level_totals: dict[int, int] = defaultdict(int)

    print(f"\n  {'failure':13}{'flooding':>10}{'poset':>9}{'ratio':>8}"
          f"{'|Omega|':>9}{'check':>7}")

    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        S = frozenset({s, t})

        dp = count_orderings_dp(Gf, S)
        orderings = list(enumerate_orderings(Gf, S))
        assert len(orderings) == dp, f"{s}-{t}: DP {dp} vs backtracking {len(orderings)}"

        poset = count_poset_linear_extensions(Gf, S)
        omega = omega_by_level(Gf, S)
        n_omega = sum(len(v) for v in omega.values())

        print(f"  {s + '-' + t:13}{dp:10,}{poset:9,}{dp / poset:7.2f}x"
              f"{n_omega:9,}{'ok':>7}")

        count_rows.append({
            "failure": f"{s}-{t}", "seed_s": s, "seed_t": t,
            "flooding_consistent": dp, "backtracking": len(orderings),
            "poset_model": poset, "ratio": round(dp / poset, 4),
            "omega_total": n_omega,
        })
        for k, sets in omega.items():
            level_rows.append({"failure": f"{s}-{t}", "level_k": k,
                               "omega_size": len(sets)})
            level_totals[k] += len(sets)

        P.write_json(DERIVED / f"orderings_{s}-{t}.json",
                     {"failure": f"{s}-{t}", "seeds": sorted(S),
                      "count": dp, "orderings": [list(o) for o in orderings]})

        total_flood += dp
        total_poset += poset

    print(f"\n  {'TOTAL':13}{total_flood:10,}{total_poset:9,}"
          f"{total_flood / total_poset:7.2f}x")

    print(f"\n  Omega_k sizes summed over the fourteen failures")
    for k in sorted(level_totals):
        bar = "#" * max(1, round(40 * level_totals[k] / max(level_totals.values())))
        print(f"    k={k:<3}{level_totals[k]:6,}  {bar}")

    P.write_csv(OUT / "ordering_counts.csv", count_rows)
    P.write_csv(OUT / "omega_levels.csv", level_rows)
    print(f"\n  written  outputs/ordering_counts.csv  outputs/omega_levels.csv")
    print(f"           derived/orderings_*.json  (14 files)\n")

    assert total_flood == 148808 and total_poset == 36159
    return 0


if __name__ == "__main__":
    sys.exit(main())
