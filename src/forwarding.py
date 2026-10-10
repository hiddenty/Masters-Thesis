"""
Steps 11-17 — per-failure forwarding state.

For each of the fourteen single-link failures: the pre-failure and
post-failure forwarding states, the TI-LFA repair state at each point of
local repair, the per-destination affected sets, and the seed set.

    python src/forwarding.py

Writes outputs/repair_paths.csv and outputs/affected_sets.csv.

Note on scope. R(d), the per-destination affected set, is computed here and is
used in Objective 2 to reduce the loop-map state space from 2^n to 2^|R(C)|.
It is NOT the support of the ordering (Step 17): a router whose own entry is
unchanged still floods the LSP onward and still gates its neighbours.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx

import provenance as P
import topology as T

W = "weight"
OUT = Path(__file__).resolve().parent.parent / "outputs"


# --- Steps 12-13: forwarding state ----------------------------------------

def next_hops(G: nx.Graph) -> dict[str, dict[str, str]]:
    """next_hops[d][u] = u's next hop toward d.

    Unique because the Step 9 precondition rules out equal-cost ties.
    """
    table: dict[str, dict[str, str]] = {}
    for d in sorted(G.nodes()):
        paths = nx.single_source_dijkstra_path(G, d, weight=W)   # symmetric metrics
        table[d] = {u: p[-2] for u, p in paths.items() if len(p) > 1}
    return table


def affected_set(pre: dict, post: dict, d: str) -> set[str]:
    """R(d): routers whose forwarding entry for d changes."""
    return {u for u in pre[d]
            if u in post[d] and pre[d][u] != post[d][u]}


# --- Step 14: TI-LFA -------------------------------------------------------

def p_space(G: nx.Graph, Gf: nx.Graph, s: str) -> set[str]:
    """Nodes whose shortest path from s does not traverse the failed link.

    With unique shortest paths, a path avoids the failed link exactly when the
    distance is unchanged by removing it.
    """
    dg = nx.single_source_dijkstra_path_length(G, s, weight=W)
    df = nx.single_source_dijkstra_path_length(Gf, s, weight=W)
    return {x for x in dg if df.get(x) == dg[x]}


def repair_p_space(G: nx.Graph, Gf: nx.Graph, plr: str, first_hop: str) -> set[str]:
    """Nodes a repair can reach without the failed link: the P-space of the
    PLR, extended through the repair's first hop only.

    A repair along the post-convergence path is sent to one neighbour, the
    post-convergence first hop, so only that neighbour's P-space helps. Until
    10 October 2026 the P-space was extended through every neighbour of the
    PLR. At ATLA-IPLS that sent ATLA's repair for IPLS to WASH with no
    segment, because IPLS is reachable without the failed link from HSTN; but
    WASH's pre-failure route to IPLS runs back through ATLA, so the repair
    looped. With the first hop alone it needs one segment, NYCM, and no other
    repair changes.
    """
    return p_space(G, Gf, plr) | p_space(G, Gf, first_hop)


def q_space(G: nx.Graph, Gf: nx.Graph, d: str) -> set[str]:
    """Nodes whose shortest path to d does not traverse the failed link."""
    return p_space(G, Gf, d)          # metrics are symmetric


def tilfa_repair(G: nx.Graph, Gf: nx.Graph, plr: str, far: str, d: str) -> dict:
    """The repair state installed at plr for destination d.

    TI-LFA repairs along the post-convergence path, so the repair first hop is
    the post-convergence first hop. The segment list is the minimum needed to
    steer the packet onto that path irrespective of downstream state.
    """
    post = nx.shortest_path(Gf, plr, d, weight=W)
    Pspace = repair_p_space(G, Gf, plr, post[1])
    Qspace = q_space(G, Gf, d)

    i_p = max(i for i, x in enumerate(post) if x in Pspace)
    i_q = min(i for i, x in enumerate(post) if x in Qspace)

    if d in Pspace:
        segments, kind = [], "implicit"
    elif i_p >= i_q:
        segments, kind = [post[i_q]], "pq_node"
    elif i_q == i_p + 1:
        segments, kind = [post[i_p], f"adj:{post[i_p]}->{post[i_q]}"], "node_plus_adj"
    else:
        segments, kind = post[i_p:i_q + 1], "multi_segment"

    return {"path": post, "first_hop": post[1], "segments": segments,
            "n_segments": len(segments), "kind": kind}


def protects(G: nx.Graph, plr: str, d: str, s: str, t: str) -> bool:
    """Does plr need a repair for d, i.e. did its path traverse the failed link?"""
    if plr == d:
        return False
    path = nx.shortest_path(G, plr, d, weight=W)
    return any({path[i], path[i + 1]} == {s, t} for i in range(len(path) - 1))


# --- Steps 15-16: seed set -------------------------------------------------

def seed_set(s: str, t: str) -> set[str]:
    """S = the two endpoints of the failed link. These detect the failure
    directly and originate the updated LSPs."""
    return {s, t}


def seeds_are_disconnected(Gf: nx.Graph, s: str, t: str) -> bool:
    """True by construction: the link joining them is the one that failed.

    This is what makes the object multi-seed with a disconnected level-0
    state, and what rules out the single-seed closed form as a direct check
    (Step 16).
    """
    return not Gf.has_edge(s, t)


# --- report ----------------------------------------------------------------

def main() -> int:
    G = T.load_graph()
    pre = next_hops(G)

    repair_rows, affected_rows = [], []
    kinds: dict[str, int] = {}

    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)                       # Step 11: copies
        post = next_hops(Gf)
        assert seeds_are_disconnected(Gf, s, t)            # Step 16

        for d in sorted(G.nodes()):
            R = affected_set(pre, post, d)
            affected_rows.append({
                "failure": f"{s}-{t}", "destination": d,
                "affected_count": len(R),
                "affected": " ".join(sorted(R)),
            })

        for plr, far in ((s, t), (t, s)):
            for d in sorted(G.nodes()):
                if not protects(G, plr, d, s, t):
                    continue
                r = tilfa_repair(G, Gf, plr, far, d)
                assert r["path"][0] == plr and r["path"][-1] == d
                assert not any({r["path"][i], r["path"][i + 1]} == {s, t}
                               for i in range(len(r["path"]) - 1)), \
                    "repair path must avoid the failed link"
                kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
                repair_rows.append({
                    "failure": f"{s}-{t}", "plr": plr, "destination": d,
                    "repair_path": " ".join(r["path"]),
                    "first_hop": r["first_hop"],
                    "post_conv_first_hop": post[d][plr],
                    "n_segments": r["n_segments"],
                    "kind": r["kind"],
                    "segments": " ".join(map(str, r["segments"])) or "-",
                })

    total = len(repair_rows)
    print(f"\n  failures                14")
    print(f"  protected (PLR, dest)   {total}")
    print(f"\n  TI-LFA segment depth")
    for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"    {kind:<18} {n:4d}   {100 * n / total:5.1f}%")

    same = sum(r["first_hop"] == r["post_conv_first_hop"] for r in repair_rows)
    print(f"\n  repair first hop == post-convergence first hop: "
          f"{same}/{total}")

    sizes = [r["affected_count"] for r in affected_rows]
    print(f"  |R(d)| over 154 (failure, destination) pairs: "
          f"min {min(sizes)}, max {max(sizes)}, mean {sum(sizes) / len(sizes):.1f}")
    print(f"  cascade n (Step 17): 9 — independent of |R(d)|")

    P.write_csv(OUT / "repair_paths.csv", repair_rows)
    P.write_csv(OUT / "affected_sets.csv", affected_rows)
    print(f"\n  written  outputs/repair_paths.csv  outputs/affected_sets.csv\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
