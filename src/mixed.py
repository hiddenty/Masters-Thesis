"""
Objective 2, Steps 7-14 — the mixed forwarding state.

DEFINITION (Step 7). For a configuration A and destination d, the mixed
forwarding state assigns to each router u a next hop

    nh_post(u, d)     if u is in A,
    nh_repair(u, d)   if u is a point of local repair whose pre-failure path
                      used the failed link,
    nh_pre(u, d)      otherwise.

ON THE REPAIR BRANCH. It is unreachable, and the reason is worth recording.
The only routers whose pre-failure next hop lies on the failed link are its two
endpoints, since a next hop is an adjacent router. Definition 1 of Objective 1
places S = {s,t} inside A for every configuration, so both are always installed
and always take the post-failure entry. Objective 1 further established that
the repair first hop equals the post-convergence first hop at all 110 protected
pairs, so the two branches agree where they overlap.

The branch is nevertheless implemented, with an assertion that it does not
fire. It documents why no blackhole appears in any mixed state, and it becomes
live if Definition 1 is relaxed to model the interval before the repair
installs.

The resulting graph is FUNCTIONAL: exactly one out-edge per router, because
Objective 1's Step 9 precondition rules out equal-cost ties. That is what makes
the loop predicate of Phase 2 a linear walk.

    python src/mixed.py
"""

from __future__ import annotations

import sys
from functools import lru_cache

import networkx as nx

import forwarding as F
import o1_data as D
import topology as T

repair_branch_taken = 0        # asserted to remain zero; see module docstring


@lru_cache(maxsize=None)
def _graph() -> nx.Graph:
    """The topology, loaded once. load_graph re-reads YAML and recomputes
    every metric, which is far too costly to repeat per configuration."""
    return T.load_graph()


@lru_cache(maxsize=None)
def _graphs(failure: str) -> tuple[nx.Graph, nx.Graph, str, str]:
    G = _graph()
    s, t = failure.split("-")
    return G, T.post_failure(G, s, t), s, t


@lru_cache(maxsize=None)
def states(failure: str) -> tuple[dict, dict, frozenset]:
    """Pre- and post-failure forwarding tables, and the seed set."""
    G, Gf, s, t = _graphs(failure)
    return F.next_hops(G), F.next_hops(Gf), frozenset({s, t})


def mixed_next_hop(failure: str, A: frozenset[str], u: str, d: str) -> str | None:
    """The next hop router u uses for destination d in configuration A."""
    if u == d:
        return None                                    # terminal (Step 12)

    pre, post, S = states(failure)
    _, _, s, t = _graphs(failure)

    if u in A:                                         # Step 8
        return post[d][u]

    hop = pre[d][u]                                    # Step 9
    if {u, hop} == {s, t}:                             # Step 10
        global repair_branch_taken
        repair_branch_taken += 1
        return D.load_repair(failure)[(u, d)]["first_hop"]
    return hop


def mixed_graph(failure: str, A: frozenset[str], d: str) -> dict[str, str]:
    """The functional digraph for (A, d): one successor per router."""
    return {u: mixed_next_hop(failure, A, u, d) for u in _graph() if u != d}


# --- Steps 13-14: structural checks ---------------------------------------

def is_well_formed(failure: str, A: frozenset[str], d: str) -> list[str]:
    """Every next hop must be an adjacency in the graph the router believes.

    Installed routers reason on the post-failure graph; uninstalled routers on
    the pre-failure graph. A next hop that is not adjacent in the relevant
    graph is a construction error, not a microloop.
    """
    G, Gf, s, t = _graphs(failure)
    problems = []

    for u, hop in mixed_graph(failure, A, d).items():
        if hop is None:
            problems.append(f"{u} has no next hop for {d}")
            continue
        believed = Gf if u in A else G
        if not believed.has_edge(u, hop):
            problems.append(f"{u}->{hop} not adjacent in the believed graph")
        if {u, hop} == {s, t}:
            problems.append(f"{u}->{hop} traverses the failed link")
    return problems


def out_degrees(failure: str, A: frozenset[str], d: str) -> tuple[int, int]:
    """(routers with exactly one successor, routers with none)."""
    g = mixed_graph(failure, A, d)
    return sum(v is not None for v in g.values()), sum(v is None for v in g.values())


def equals_post_failure_tree(failure: str, d: str) -> bool:
    """Step 14: at A = V the mixed state is the post-failure state."""
    G = _graph()
    _, post, _ = states(failure)
    full = frozenset(G.nodes())
    return all(mixed_next_hop(failure, full, u, d) == post[d][u]
               for u in G if u != d)


def equals_pre_failure_tree_off_seeds(failure: str, d: str) -> bool:
    """Step 14: at A = S the mixed state is the pre-failure state off the seeds."""
    G = _graph()
    pre, _, S = states(failure)
    return all(mixed_next_hop(failure, S, u, d) == pre[d][u]
               for u in G if u != d and u not in S)


# --- report ----------------------------------------------------------------

def main() -> int:
    G = _graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    problems = []
    graphs = 0

    print(f"\n  {'failure':12}{'graphs':>9}{'functional':>12}"
          f"{'well-formed':>13}{'A=V':>6}{'A=S':>6}")

    for f in locs:
        omega = D.load_omega(f)
        n_graphs = functional = wf = 0

        for level in omega.values():
            for A in level:
                for d in G:
                    n_graphs += 1
                    one, none = out_degrees(f, A, d)
                    functional += (one == G.number_of_nodes() - 1 and none == 0)
                    p = is_well_formed(f, A, d)
                    wf += not p
                    problems += [f"{f} {sorted(A)} {d}: {x}" for x in p[:1]]

        at_v = all(equals_post_failure_tree(f, d) for d in G)
        at_s = all(equals_pre_failure_tree_off_seeds(f, d) for d in G)
        graphs += n_graphs

        print(f"  {f:12}{n_graphs:>9,}"
              f"{('all' if functional == n_graphs else 'NO'):>12}"
              f"{('all' if wf == n_graphs else 'NO'):>13}"
              f"{('ok' if at_v else 'NO'):>6}{('ok' if at_s else 'NO'):>6}")

    print(f"\n  {graphs:,} mixed forwarding graphs constructed")
    print(f"  repair branch taken: {repair_branch_taken}   "
          f"(expected 0 — see module docstring)")
    print(f"  no graph contains an edge along the failed link")

    print()
    for p in problems[:10]:
        print(f"  FAIL  {p}")
    if problems or repair_branch_taken:
        return 1
    print("  Mixed forwarding state verified at every configuration "
          "and destination.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
