"""
Objective 2, Steps 24-31 — from destination loops to chain exposure.

Phase 2 answers "does a loop exist for destination d". This phase answers
"does chain C traverse one", which is a different question: 2,556 states carry
a loop, but a chain is exposed only when one of its own segments starts inside
the exposed set.

SEGMENTS (Step 24). A chain visits its function nodes in order. Between two
consecutive service segments, traffic is forwarded to the next segment endpoint
by the underlay's shortest path, so each hop inherits the mixed forwarding
state for that endpoint.

A SPECIFICATION GAP. The procedure's Step 24 lists five segments, from a chain
ingress through the four functions to an egress. The frozen specification
defines only the four function nodes: there is no ingress or egress field. This
module reads optional `ingress` and `egress` keys and forms the extra segments
when they are present; with the specification as it stands it forms the three
internal segments only. The gap is reported rather than filled with invented
endpoints.

    python src/chains.py

Writes outputs/chain_exposure.csv and outputs/node_exposure.csv.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import loops as LP
import mixed as MX
import o1_data as D
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"


# --- Step 24 ---------------------------------------------------------------

@lru_cache(maxsize=None)
def segments(tenant: str) -> tuple[tuple[str, str, str], ...]:
    """The chain's forwarding segments as (from, to, label).

    Internal segments always; ingress and egress only if the specification
    supplies them.
    """
    spec = T.load_spec()
    rec = spec["tenants"][tenant]
    stages = [(s["fn"], s["node"]) for s in rec["chain"]]

    out = []
    if rec.get("ingress"):
        out.append((rec["ingress"], stages[0][1], f"ingress->{stages[0][0]}"))
    for (f1, n1), (f2, n2) in zip(stages, stages[1:]):
        out.append((n1, n2, f"{f1}->{f2}"))
    if rec.get("egress"):
        out.append((stages[-1][1], rec["egress"], f"{stages[-1][0]}->egress"))
    return tuple(out)


def specification_is_complete() -> bool:
    """True when every tenant supplies an ingress and an egress."""
    tenants = T.load_spec()["tenants"]
    return all(t.get("ingress") and t.get("egress") for t in tenants.values())


# --- Steps 26-28 -----------------------------------------------------------

@lru_cache(maxsize=None)
def _state(failure: str, A: frozenset[str], d: str) -> dict:
    return LP.loop_state(failure, A, d)


def chain_exposure(failure: str, A: frozenset[str], tenant: str) -> dict:
    """L(A, C), with the exposed segments named (Step 27)."""
    exposed = []
    for a, b, label in segments(tenant):
        if a == b:
            continue
        if a in _state(failure, A, b)["exposed"]:
            exposed.append(label)
    return {"L": int(bool(exposed)), "segments": tuple(exposed)}


def L_chain(failure: str, A: frozenset[str], tenant: str) -> int:
    return chain_exposure(failure, A, tenant)["L"]


def node_exposure(failure: str, A: frozenset[str], node: str,
                  destinations) -> tuple[int, int]:
    """(transit, destination) exposure counts for one router (Step 28).

    Transit: the router lies on a cycle for a destination other than itself,
    so traffic passing through it is trapped.
    Destination: traffic addressed to the router is caught in a loop.
    """
    transit = dest = 0
    for d in destinations:
        st = _state(failure, A, d)
        if d != node and node in st["on_loop"]:
            transit += 1
        if d == node and st["loop"]:
            dest += 1
    return transit, dest


# --- Step 30 ---------------------------------------------------------------

def hand_trace(failure: str, A: frozenset[str], tenant: str) -> list[str]:
    """A readable trace of one exposed chain, for checking by hand."""
    lines = [f"failure {failure}, level {len(A)}, tenant {tenant}",
             f"installed: {' '.join(sorted(A))}"]
    for a, b, label in segments(tenant):
        st = _state(failure, A, b)
        g = MX.mixed_graph(failure, A, b)
        walk, cur, seen = [a], a, {a}
        while cur != b:
            cur = g[cur]
            walk.append(cur)
            if cur in seen:
                break
            seen.add(cur)
        verdict = "LOOPS" if a in st["exposed"] else "reaches"
        lines.append(f"  {label:<12} {a} -> {b}: {' '.join(walk)}   {verdict}")
        if a in st["exposed"]:
            lines.append(f"  {'':<12} cycle {st['cycles'][0]}; "
                         f"installed on cycle: "
                         f"{sorted(r for r in st['cycles'][0] if r in A)}")
    return lines


# --- report ----------------------------------------------------------------

def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    tenants = sorted(T.load_spec()["tenants"])

    complete = specification_is_complete()
    print(f"\n  chain segments per tenant: {len(segments(tenants[0]))}"
          f"   ({'ingress and egress supplied' if complete else 'internal only'})")
    for tn in tenants:
        print(f"    tenant {tn}: "
              f"{'  '.join(f'{a}->{b}' for a, b, _ in segments(tn))}")
    if not complete:
        print("\n  NOTE  the specification defines no chain ingress or egress,")
        print("        so the two outer segments of Step 24 are not formed.")

    rows, node_rows, seg_counter = [], [], defaultdict(int)
    dests = sorted({b for tn in tenants for _, b, _ in segments(tn)})
    transit = defaultdict(int)
    dest_exp = defaultdict(int)

    print(f"\n  {'failure':12}" + "".join(f"{'tenant ' + t:>12}" for t in tenants)
          + f"{'both':>8}{'states':>9}")

    for f in locs:
        counts = {tn: 0 for tn in tenants}
        both = total = 0
        for level, configs in D.load_omega(f).items():
            for A in configs:
                total += 1
                ex = {tn: chain_exposure(f, A, tn) for tn in tenants}
                for tn in tenants:
                    counts[tn] += ex[tn]["L"]
                    for s in ex[tn]["segments"]:
                        seg_counter[(tn, s)] += 1
                both += all(ex[tn]["L"] for tn in tenants)

                for node in G:
                    tr, de = node_exposure(f, A, node, dests)
                    transit[node] += tr
                    dest_exp[node] += de

                rows.append({
                    "failure": f, "level_k": level,
                    "state": " ".join(sorted(A)),
                    **{f"L_{tn}": ex[tn]["L"] for tn in tenants},
                    **{f"segments_{tn}": " ".join(ex[tn]["segments"]) or "-"
                       for tn in tenants},
                    "L_both": int(all(ex[tn]["L"] for tn in tenants)),
                })

        print(f"  {f:12}" + "".join(f"{counts[t]:>12,}" for t in tenants)
              + f"{both:>8,}{total:>9,}")

    print(f"\n  Step 27 — exposed segments")
    for (tn, s), n in sorted(seg_counter.items(), key=lambda kv: -kv[1]):
        print(f"    tenant {tn}  {s:<12} {n:>6,} configurations")
    if not seg_counter:
        print("    none")

    print(f"\n  Step 28 — per-node exposure over chain destinations")
    print(f"    {'node':<8}{'transit':>10}{'destination':>14}")
    for node in sorted(G, key=lambda n: -transit[n]):
        if transit[node] or dest_exp[node]:
            print(f"    {node:<8}{transit[node]:>10,}{dest_exp[node]:>14,}")
        node_rows.append({"node": node, "transit": transit[node],
                          "destination": dest_exp[node],
                          "destinations_considered": " ".join(dests)})

    P.write_csv(OUT / "chain_exposure.csv", rows)
    P.write_csv(OUT / "node_exposure.csv", node_rows)
    print(f"\n  written  outputs/chain_exposure.csv ({len(rows):,} rows)  "
          f"node_exposure.csv")

    # Step 30
    example = next(((f, A) for f in locs
                    for lvl in D.load_omega(f).values() for A in lvl
                    if L_chain(f, A, tenants[0])), None)
    if example:
        print(f"\n  Step 30 — hand trace of one exposed chain\n")
        for line in hand_trace(example[0], example[1], tenants[0]):
            print(f"    {line}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
