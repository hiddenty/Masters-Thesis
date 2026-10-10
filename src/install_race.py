"""
Two-set model, groundwork step 2 — U_f, the install race for the chain.

The two-set model records which routers have been informed of a failure (I)
and which have installed their new routes (J). Only routers whose route
towards a chain-relevant active SID changes take part in the install race:

    U_f = R_f(SNVA) | R_f(KSCY) | R_f(CHIN)

where R_f(d) is the set of routers whose next hop towards d's SRv6 locator
changes when link f fails. A router outside U_f still floods, so it stays in
the receipt layer, but none of its installs changes a chain route.

ROUTES TO LOCATORS. U_f is defined on routes to the locator prefixes, which
are read from the generated FRR configurations rather than assumed. Each
locator is advertised by its own router alone, so every path to the prefix
ends at that router and carries the same prefix cost. The next hop towards
the locator is therefore the next hop towards the router.

TWO IMPLEMENTATIONS. Next hops are computed twice, as SETS, so that an
equal-cost tie would appear as a set of two rather than be broken silently:

    own       Dijkstra written here, on the stated metrics read straight
              from the YAML
    networkx  all_shortest_paths on topology.load_graph(), which recomputes
              the metrics from the coordinates

Both are compared with each other and with outputs/affected_sets.csv, which
forwarding.py produced by a third route (shortest-path trees).

THE CHAIN-REACHABLE SUBSET. U^C_f is the set of u in U_f whose entry for some
chain destination d can be consulted by chain traffic on the segment ending
at d, in some installed set J. Every J is reachable, because I grows to the
whole network and installs then occur in any order. The walk follows the
base model:

    installed router       post-failure next hop
    uninstalled router     pre-failure next hop, except that
    uninstalled PLR        traffic leaves ordinary forwarding: dropped in
                           the h = 0 drop model, carried by ideal TI-LFA
                           repair in the proposal's model. A sink either way.

Proposition. With unique shortest paths, U^C_f is non-empty exactly when f
lies on the pre-failure path of some chain segment, and it then contains the
PLR of that segment. (If f is on the path, J = {} walks the path to the PLR.
If not, every router on the path keeps its next hop, since a unique shortest
path that avoids f stays the unique shortest path in G - f, so no J changes
the walk.)

Every reward that is a function of the chain's forwarding walks, including
the loop indicator, loss at an uninstalled PLR and delivery, depends on
(I, J) only through (I, J & U^C_f). Flooding rates depend on I alone and
installs outside U^C_f leave that projection unchanged, so the projection is
strongly lumpable and the exact solver can run on the smaller chain.

LOOPS. Enumerating every J also gives the cycles chain traffic can enter, a
preview of the Objective 2 loop map under the two-set base model. A cycle is
local when it contains the segment's PLR, so a repair hold at the PLR breaks
it, and remote otherwise.

STATE COUNTS. The informed sets are the seed-connected sets of Objective 1.
Every (I, J) with J a subset of I & U_f is reachable, giving

    sum over informed sets I of 2^|I & U_f|

states. main() checks the formula against an explicit search of the flood
and install transitions from (S, {}).

    python src/install_race.py

Writes outputs/install_race.csv and outputs/install_race.tex.
"""

from __future__ import annotations

import heapq
import re
import sys
from collections import deque
from itertools import combinations
from pathlib import Path

import networkx as nx

import chains as CH
import orderings as O
import provenance as P
import testbed as TB
import topology as T
from config import stable
from o3_freeze import SIX as SELECTION_B

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
AFFECTED = OUT / "affected_sets.csv"
CONFIGS = ROOT / "testbed" / "configs"
CLAB = ROOT / "testbed" / "abilene-srv6.clab.yml"

CHAIN_TENANT = "A"      # LOSA -> SNVA -> KSCY -> CHIN, the chain the proposal names

DELIVERED, AT_PLR, LOOP = "delivered", "at_plr", "loop"


# --- 2.1: the hash guard ----------------------------------------------------

_STAMP_RE = re.compile(r"spec_sha256[:=]\s*([0-9a-f]{64})")


def testbed_stamps() -> dict[str, str]:
    """The spec hash stamped on each generated testbed file."""
    out = {}
    for p in [CLAB, *sorted(CONFIGS.glob("*/frr.conf"))]:
        m = _STAMP_RE.search(p.read_text())
        out[str(p.relative_to(ROOT))] = m.group(1) if m else ""
    return out


def spec_guard(spec_path: Path = T.SPEC_PATH) -> str:
    """Stop unless the spec on disk is the one the testbed and the R(d) table
    were generated from. Returns the hash."""
    h = T.spec_hash(spec_path)
    problems = [f"{name} stamped {got[:12] or 'nothing'}"
                for name, got in testbed_stamps().items() if got != h]
    meta, _ = P.read_csv(AFFECTED)
    if meta.get("spec_sha256") != h:
        problems.append(f"outputs/affected_sets.csv stamped "
                        f"{meta.get('spec_sha256', '')[:12] or 'nothing'}")
    if problems:
        raise RuntimeError(f"spec {h[:12]} is not the spec the testbed was built "
                           f"from: " + "; ".join(problems))
    return h


# --- 2.2: the chain and its locators ----------------------------------------

def chain_segments(tenant: str = CHAIN_TENANT) -> tuple[tuple[str, str, str], ...]:
    """(from, to, label) per forwarding segment, as chains.py forms them."""
    return CH.segments(tenant)


def chain_destinations(tenant: str = CHAIN_TENANT) -> tuple[str, ...]:
    """The routers owning the chain-relevant active SIDs, in chain order."""
    return tuple(dict.fromkeys(b for _, b, _ in chain_segments(tenant)))


_LOCATOR_RE = re.compile(r"^\s*prefix\s+(\S+)\s+block-len", re.M)


def config_locator(node: str) -> str:
    """The SRv6 locator prefix in a router's generated FRR configuration."""
    found = _LOCATOR_RE.findall((CONFIGS / node.lower() / "frr.conf").read_text())
    if len(found) != 1:
        raise ValueError(f"{node}: expected one locator prefix, found {found}")
    return found[0]


def chain_locators(G: nx.Graph) -> dict[str, str]:
    """Locator per chain destination, checked against the addressing plan and
    for uniqueness across all routers."""
    every = {v: config_locator(v) for v in stable(G.nodes())}
    if len(set(every.values())) != len(every):
        raise ValueError(f"locators are not unique per router: {every}")
    idx = TB.node_index(G)
    for v, prefix in every.items():
        if prefix != TB.locator(idx[v]):
            raise ValueError(f"{v}: config has {prefix}, plan gives {TB.locator(idx[v])}")
    return {d: every[d] for d in chain_destinations()}


# --- 2.4: next-hop sets, two ways -------------------------------------------

Links = tuple[tuple[str, str, int], ...]
Tables = dict[str, dict[str, frozenset[str]]]       # tables[d][u] = next hops


def spec_links(spec: dict) -> Links:
    """The links with their STATED metrics, straight from the YAML."""
    return tuple((link["a"], link["b"], int(link["metric"])) for link in spec["links"])


def adjacency(links: Links, failed: tuple[str, str] | None = None) -> dict[str, dict[str, int]]:
    adj: dict[str, dict[str, int]] = {}
    for a, b, w in links:
        adj.setdefault(a, {})
        adj.setdefault(b, {})
        if failed is not None and {a, b} == set(failed):
            continue
        adj[a][b] = w
        adj[b][a] = w
    return adj


def distances_to(adj: dict[str, dict[str, int]], d: str) -> dict[str, int]:
    """Shortest distance from every router to d. Metrics are symmetric, so a
    single-source run from d gives them."""
    dist = {d: 0}
    heap = [(0, d)]
    settled: set[str] = set()
    while heap:
        du, u = heapq.heappop(heap)
        if u in settled:
            continue
        settled.add(u)
        for v in stable(adj[u]):
            nd = du + adj[u][v]
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def next_hop_sets(adj: dict[str, dict[str, int]], d: str) -> dict[str, frozenset[str]]:
    """Every neighbour on some shortest path to d. Exact in integer metrics."""
    dist = distances_to(adj, d)
    if len(dist) != len(adj):
        raise ValueError(f"no path to {d} from {sorted(set(adj) - set(dist))}")
    return {u: frozenset(v for v, w in adj[u].items() if w + dist[v] == dist[u])
            for u in stable(adj) if u != d}


def own_tables(links: Links, failed: tuple[str, str] | None = None) -> Tables:
    adj = adjacency(links, failed)
    return {d: next_hop_sets(adj, d) for d in stable(adj)}


def next_hop_sets_nx(H: nx.Graph, d: str) -> dict[str, frozenset[str]]:
    return {u: frozenset(p[1] for p in nx.all_shortest_paths(H, u, d, weight="weight"))
            for u in stable(H.nodes()) if u != d}


def nx_tables(G: nx.Graph, failed: tuple[str, str] | None = None) -> Tables:
    H = G if failed is None else T.post_failure(G, *failed)
    return {d: next_hop_sets_nx(H, d) for d in stable(H.nodes())}


def ties(tables: Tables) -> list[tuple[str, str, tuple[str, ...]]]:
    """(router, destination, next hops) wherever there is more than one."""
    return [(u, d, stable(s)) for d in stable(tables) for u, s in tables[d].items()
            if len(s) > 1]


# --- 2.5: U_f ---------------------------------------------------------------

def affected(pre: Tables, post: Tables, d: str) -> frozenset[str]:
    """R_f(d): routers whose next hops towards d change."""
    return frozenset(u for u in pre[d] if pre[d][u] != post[d][u])


def install_race(pre: Tables, post: Tables, dests) -> frozenset[str]:
    """U_f: the union of R_f(d) over the chain destinations."""
    return frozenset().union(*(affected(pre, post, d) for d in dests))


def cost_only(links: Links, failed: tuple[str, str], pre: Tables, post: Tables,
              dests) -> list[tuple[str, str]]:
    """(router, destination) pairs whose route cost changes but whose next hop
    does not. Not in U_f; listed because a route-monitor event for one of
    these is not a forwarding change."""
    before, after = adjacency(links), adjacency(links, failed)
    out = []
    for d in dests:
        d0, d1 = distances_to(before, d), distances_to(after, d)
        out += [(u, d) for u in stable(pre[d])
                if pre[d][u] == post[d][u] and d0[u] != d1[u]]
    return out


# --- the chain-reachable subset and its cycles ------------------------------

def single(hops: frozenset[str]) -> str:
    if len(hops) != 1:
        raise ValueError(f"walk needs a unique next hop, got {sorted(hops)}")
    return next(iter(hops))


def walk(a: str, d: str, J: frozenset[str], pre_d: dict[str, str],
         post_d: dict[str, str], failed: tuple[str, str]
         ) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Chain traffic from a towards d with installed set J.

    Returns (outcome, routers whose entry for d was consulted in order, the
    cycle entered if any).
    """
    consulted: list[str] = []
    u = a
    while u != d:
        if u in consulted:
            return LOOP, tuple(consulted), tuple(consulted[consulted.index(u):])
        consulted.append(u)
        if u in J:
            u = post_d[u]
            continue
        hop = pre_d[u]
        if {u, hop} == set(failed):
            return AT_PLR, tuple(consulted), ()
        u = hop
    return DELIVERED, tuple(consulted), ()


def canonical_cycle(cycle: tuple[str, ...]) -> tuple[str, ...]:
    """Rotate so the alphabetically first router leads; traversal order kept."""
    i = cycle.index(min(cycle))
    return cycle[i:] + cycle[:i]


def chain_reach(pre: Tables, post: Tables, failed: tuple[str, str],
                tenant: str = CHAIN_TENANT) -> dict:
    """Enumerate every J for every segment. Returns the consulted (router,
    destination) routes, the chain-reachable subset, the PLRs met, the cycles
    with their segment and kind, and outcome counts per segment."""
    routes: set[tuple[str, str]] = set()
    plrs_met: set[str] = set()
    cycles: dict[tuple[str, tuple[str, ...]], str] = {}
    outcomes: dict[str, dict[str, int]] = {}

    for a, d, label in chain_segments(tenant):
        R = affected(pre, post, d)
        pre_d = {u: single(s) for u, s in pre[d].items()}
        post_d = {u: single(s) for u, s in post[d].items()}
        plrs = {u for u, hop in pre_d.items() if {u, hop} == set(failed)}
        counts = {DELIVERED: 0, AT_PLR: 0, LOOP: 0}

        members = stable(R)
        for r in range(len(members) + 1):
            for J in combinations(members, r):
                out, consulted, cyc = walk(a, d, frozenset(J), pre_d, post_d, failed)
                counts[out] += 1
                routes |= {(u, d) for u in consulted if u in R}
                plrs_met |= plrs & set(consulted)
                if out == LOOP:
                    kind = "local" if plrs & set(cyc) else "remote"
                    cycles[(label, canonical_cycle(cyc))] = kind
        outcomes[label] = counts

    return {"routes": routes,
            "reachable": frozenset(u for u, _ in routes),
            "plrs": frozenset(plrs_met),
            "cycles": cycles,
            "outcomes": outcomes}


def on_pre_failure_path(pre: Tables, failed: tuple[str, str],
                        tenant: str = CHAIN_TENANT) -> bool:
    """Does the failed link lie on the pre-failure path of any chain segment?"""
    for a, d, _ in chain_segments(tenant):
        u = a
        while u != d:
            hop = single(pre[d][u])
            if {u, hop} == set(failed):
                return True
            u = hop
    return False


# --- 2.7: state counts ------------------------------------------------------

def two_set_count(omega, U: frozenset[str]) -> int:
    """sum over informed sets I of 2^|I & U|."""
    return sum(2 ** len(I & U) for I in omega)


def two_set_states(Gf: nx.Graph, S: frozenset[str], U: frozenset[str]
                   ) -> set[tuple[frozenset[str], frozenset[str]]]:
    """Every (I, J) reachable from (S, {}) by flooding to a frontier router or
    installing an informed member of U. An explicit search, so the counting
    formula is checked rather than assumed."""
    start = (frozenset(S), frozenset())
    seen = {start}
    queue = deque([start])
    while queue:
        I, J = queue.popleft()
        moves = [(I | {y}, J) for y in O.frontier(Gf, I)]
        moves += [(I, J | {v}) for v in stable((I & U) - J)]
        for state in moves:
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return seen


# --- 2.8: the table ---------------------------------------------------------

def analyse(G: nx.Graph, links: Links, failed: tuple[str, str], pre_own: Tables) -> dict:
    """Everything step 2 records for one failure. pre_own must already have
    been checked against the networkx tables."""
    s, t = failed
    Gf = T.post_failure(G, s, t)
    S = frozenset(failed)
    dests = chain_destinations()

    post_own, post_nx = own_tables(links, failed), nx_tables(G, failed)
    if post_own != post_nx:
        raise AssertionError(f"{s}-{t}: the two implementations disagree")
    if not nx.is_connected(Gf):
        raise AssertionError(f"{s}-{t}: G - f is disconnected")

    U = install_race(pre_own, post_own, dests)
    reach = chain_reach(pre_own, post_own, failed)
    UC = reach["reachable"]
    omega = O.seed_connected_sets(Gf, S)
    n_full, n_chain = two_set_count(omega, U), two_set_count(omega, UC)

    # The explicit search is exact but quadratic in nothing that matters here:
    # at most a few thousand states per failure.
    verified = (len(two_set_states(Gf, S, U)) == n_full
                and len(two_set_states(Gf, S, UC)) == n_chain)

    return {
        "failure": f"{s}-{t}",
        "seeds": " ".join(stable(S)),
        "U_f": " ".join(stable(U)),
        "n_U_f": len(U),
        "seeds_in_U_f": " ".join(stable(S & U)),
        "chain_routes": " ".join(f"{u}:{d}" for u, d in sorted(reach["routes"])),
        "U_f_chain": " ".join(stable(UC)),
        "n_U_f_chain": len(UC),
        "plr_in_U_f_chain": " ".join(stable(reach["plrs"])),
        "on_chain_path": on_pre_failure_path(pre_own, failed),
        "cycles": "; ".join(f"{label} {'>'.join(c)} {kind}"
                            for (label, c), kind in sorted(reach["cycles"].items())),
        "outcomes": "; ".join(
            f"{label} {o[DELIVERED]}/{o[AT_PLR]}/{o[LOOP]}"
            for label, o in reach["outcomes"].items()),
        "informed_sets": len(omega),
        "two_set_states": n_full,
        "two_set_states_chain": n_chain,
        "count_verified": verified,
        "ties_pre": len(ties(pre_own)),
        "ties_post": len(ties(post_own)),
        "cost_only": " ".join(f"{u}:{d}" for u, d in
                              cost_only(links, failed, pre_own, post_own, dests)),
        "selection_b": f"{s}-{t}" in SELECTION_B,
    }


def _members(field: str, seeds: str) -> str:
    """Comma-separated routers with the failed link's endpoints in bold."""
    if not field:
        return "--"
    bold = set(seeds.split())
    return ", ".join(f"\\textbf{{{v}}}" if v in bold else v for v in field.split())


def _cycles_tex(field: str) -> str:
    """'NAT->LB ATLA>IPLS local; ...' -> 'ATLA--IPLS*, ...' for the table."""
    if not field:
        return "--"
    out = []
    for item in field.split("; "):
        _, cyc, kind = item.split(" ")
        out.append("--".join(cyc.split(">")) + ("$^{*}$" if kind == "local" else ""))
    return ", ".join(out)


def latex_table(rows: list[dict], locators: dict[str, str]) -> str:
    loc = ", ".join(f"{d} \\texttt{{{p}}}" for d, p in locators.items())
    body = "\n".join(
        f"{r['failure'].replace('-', '--')} & {_members(r['U_f'], r['seeds'])} & "
        f"{_members(r['U_f_chain'], r['seeds'])} & {_cycles_tex(r['cycles'])} & "
        f"{r['informed_sets']} & {r['two_set_states']} & "
        f"{r['two_set_states_chain']} \\\\"
        for r in rows)
    ties_pre = sum(r["ties_pre"] for r in rows)
    ties_post = sum(r["ties_post"] for r in rows)
    tie_note = ("No equal-cost ties towards any destination, before or after any "
                "single-link failure."
                if ties_pre == ties_post == 0 else
                f"Equal-cost ties: {ties_pre} before failure, {ties_post} after.")
    return rf"""% Requires \usepackage{{booktabs,tabularx}}.
\begin{{table}}[htbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\caption{{The install race per single-link failure $f$. $U_f$: routers whose next
hop towards a chain locator changes ({loc}). $U^{{C}}_f \subseteq U_f$: members
whose entry chain traffic can consult in some installed set. Endpoints of $f$ in
bold. Cycles: forwarding cycles chain traffic can enter, $^{{*}}$ marking a cycle
through the PLR. $|\Omega_f|$: reachable informed sets. Two-set states:
$\sum_{{I \in \Omega_f}} 2^{{|I \cap U|}}$ with $U = U_f$ and with $U = U^{{C}}_f$.}}
\label{{tab:install-race}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}l>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}p{{2.4cm}}>{{\raggedright\arraybackslash}}p{{2.5cm}}rrr@{{}}}}
\toprule
 & & & & & \multicolumn{{2}}{{c}}{{Two-set states}} \\
\cmidrule(l){{6-7}}
$f$ & $U_f$ & $U^{{C}}_f$ & Cycles & $|\Omega_f|$ & $U_f$ & $U^{{C}}_f$ \\
\midrule
{body}
\bottomrule
\end{{tabularx}}

\smallskip
\raggedright {tie_note}
\end{{table}}
"""


# --- report -----------------------------------------------------------------

def main() -> int:
    h = spec_guard()
    spec = T.load_spec()
    G = T.load_graph()
    links = spec_links(spec)
    locators = chain_locators(G)

    pre_own, pre_nx = own_tables(links), nx_tables(G)
    if pre_own != pre_nx:
        raise AssertionError("pre-failure: the two implementations disagree")

    print(f"\n  spec {h[:16]}...  matches the testbed stamps and affected_sets.csv")
    print(f"  chain {' -> '.join(a for a, _, _ in chain_segments())} -> "
          f"{chain_segments()[-1][1]}   locators "
          + "  ".join(f"{d} {p}" for d, p in locators.items()))

    rows = [analyse(G, links, f, pre_own) for f in T.failure_locations(G)]

    print(f"\n  {'failure':11}{'U_f':44}{'U^C_f':16}{'|Omega|':>8}"
          f"{'(I,J)':>7}{'(I,J^C)':>8}  cycles")
    for r in rows:
        print(f"  {r['failure']:11}{r['U_f'] or '-':44}{r['U_f_chain'] or '-':16}"
              f"{r['informed_sets']:>8}{r['two_set_states']:>7}"
              f"{r['two_set_states_chain']:>8}  {r['cycles'] or '-'}")

    problems = []
    if not all(r["count_verified"] for r in rows):
        problems.append("state-count formula disagrees with the explicit search")
    if any(bool(r["U_f_chain"]) != r["on_chain_path"] for r in rows):
        problems.append("chain-reachable subset contradicts the proposition")
    if any(r["ties_pre"] or r["ties_post"] for r in rows):
        problems.append("equal-cost ties present; the base-model walk is undefined")

    empty = [r["failure"] for r in rows if not r["U_f"]]
    off_chain = [r["failure"] for r in rows if r["U_f"] and not r["U_f_chain"]]
    touching = [r["failure"] for r in rows if r["U_f_chain"]]
    looping = [r["failure"] for r in rows if r["cycles"]]
    print(f"\n  U_f empty                  {', '.join(empty) or 'none'}")
    print(f"  U_f off the chain          {', '.join(off_chain)}")
    print(f"  chain-touching             {', '.join(touching)}")
    print(f"  chain cycles possible      {', '.join(looping)}")
    print(f"  Selection B touching       "
          f"{', '.join(f for f in SELECTION_B if f in touching)}")
    print(f"  Selection B not touching   "
          f"{', '.join(f for f in SELECTION_B if f not in touching)}")
    print(f"  largest state space        {max(r['two_set_states'] for r in rows):,} "
          f"(U_f), {max(r['two_set_states_chain'] for r in rows):,} (U^C_f)")
    print(f"  equal-cost ties            {sum(r['ties_pre'] for r in rows)} before, "
          f"{sum(r['ties_post'] for r in rows)} after, any destination")

    P.write_csv(OUT / "install_race.csv", rows)
    P.write_text(OUT / "install_race.tex", latex_table(rows, locators))
    print(f"\n  written  outputs/install_race.csv  outputs/install_race.tex\n")

    for p in problems:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
