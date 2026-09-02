"""
Objective 2, Steps 56-60 — placement of the shared function.

STEP 56. "On-loop appearances via transit" has no meaning until the counting
unit is stated. Six are computed here. Five count discrete events and differ by
what is held distinct; the sixth weights by probability and time and is the one
the model actually implies.

  U1  (failure, destination) pairs                       denominator 154
  U2  (failure, destination), chain destinations only    denominator  70
  U3  (failure, level, destination) triples              denominator 1,540
  U4  (configuration, destination) pairs               denominator 24,178
  U5  U4 restricted to chain destinations
  U6  expected transit-exposed time, in units of 1/mu    dimensionless ratio

U6 is recommended. Placement asks how much traffic transiting a node is caught
in a loop, which is a probability-weighted duration and not a count of
configurations. It is dimensionally the same quantity as E[X], so it composes
with the rest of the model; the count-based units do not.

ON THE REPORTED FIGURE OF 43. It is not reproduced by any of the six, under
either the current tie-free metrics or the divisor-100 metrics that produced
the superseded 21.4%. The transit counts are identical under both, so it is not
a metric artefact. U3 gives 86 for SNVA, exactly twice 43, and every cycle on
this topology is two-node; the most plausible reconstruction is that the
original counted each cycle once rather than once per participating router.
That is a conjecture and is recorded as one.

    python src/placement.py

Writes outputs/placement.csv and outputs/heuristics.csv.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import chains as CH
import levels as L
import loops as LP
import mixed as MX
import o1_data as D
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"

UNITS = {
    "U1_failure_dest": "distinct (failure, destination) pairs",
    "U2_failure_dest_chain": "as U1, chain destinations only",
    "U3_failure_level_dest": "distinct (failure, level, destination) triples",
    "U4_config_dest": "(configuration, destination) pairs",
    "U5_config_dest_chain": "as U4, chain destinations only",
    "U6_expected_time": "expected transit-exposed time, units of 1/mu",
}


def compute_units() -> tuple[dict, dict, dict]:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    chain_d = sorted({b for tn in ("A", "B") for _, b, _ in CH.segments(tn)})

    counts = {u: defaultdict(int) for u in UNITS}
    distinct = defaultdict(set)
    time = defaultdict(Fraction)
    denom = {"U1_failure_dest": len(locs) * G.number_of_nodes(),
             "U2_failure_dest_chain": len(locs) * len(chain_d),
             "U3_failure_level_dest": 0, "U4_config_dest": 0,
             "U5_config_dest_chain": 0, "U6_expected_time": 0}

    for f in locs:
        Gf, S = MX._graphs(f)[1], frozenset(f.split("-"))
        m = D.load_measure(f)
        for k, cfgs in D.load_omega(f).items():
            for A in cfgs:
                gap = (L.expected_gap_by_state(Gf, A)
                       if len(A) < G.number_of_nodes() else Fraction(0))
                for d in G:
                    denom["U4_config_dest"] += 1
                    if d in chain_d:
                        denom["U5_config_dest_chain"] += 1
                    for v in LP.loop_state(f, A, d)["on_loop"]:
                        if v == d:
                            continue
                        counts["U4_config_dest"][v] += 1
                        distinct[("U1_failure_dest", v)].add((f, d))
                        distinct[("U3_failure_level_dest", v)].add((f, k, d))
                        time[v] += m[A] * gap
                        if d in chain_d:
                            counts["U5_config_dest_chain"][v] += 1
                            distinct[("U2_failure_dest_chain", v)].add((f, d))
        denom["U3_failure_level_dest"] += 10 * G.number_of_nodes()

    for (u, v), s in distinct.items():
        counts[u][v] = len(s)
    for v, t in time.items():
        counts["U6_expected_time"][v] = t
    denom["U6_expected_time"] = sum(
        sum(D.load_gaps(f).values()) for f in locs) * G.number_of_nodes()
    return counts, denom, {}


def degree_rank(G):
    return {v: d for v, d in G.degree()}


def geographic_centrality(G) -> dict[str, float]:
    """Mean great-circle distance to every other node. Lower is more central."""
    coord = T.load_spec()["coordinates"]

    def km(a, b):
        R = 6371.0
        la1, lo1 = map(math.radians, coord[a])
        la2, lo2 = map(math.radians, coord[b])
        h = (math.sin((la2 - la1) / 2) ** 2
             + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
        return 2 * R * math.asin(math.sqrt(h))

    return {v: sum(km(v, u) for u in G if u != v) / (G.number_of_nodes() - 1)
            for v in G}


def spearman(a: dict, b: dict) -> float:
    """Rank correlation, computed directly to avoid a dependency."""
    keys = sorted(a)

    def ranks(d):
        order = sorted(keys, key=lambda k: d[k])
        r = {}
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and d[order[j + 1]] == d[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for m in range(i, j + 1):
                r[order[m]] = avg
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    n = len(keys)
    ma = sum(ra.values()) / n
    mb = sum(rb.values()) / n
    num = sum((ra[k] - ma) * (rb[k] - mb) for k in keys)
    da = math.sqrt(sum((ra[k] - ma) ** 2 for k in keys))
    db = math.sqrt(sum((rb[k] - mb) ** 2 for k in keys))
    return num / (da * db) if da and db else 0.0


def main() -> int:
    G = MX._graph()
    counts, denom, _ = compute_units()

    print(f"\n  Step 56 — counting units and denominators\n")
    for u, desc in UNITS.items():
        d = denom[u]
        shown = f"{float(d):,.2f}" if isinstance(d, Fraction) else f"{d:,}"
        print(f"    {u:<26}{desc:<48}{shown:>12}")

    print(f"\n  Step 57 — per-node transit exposure\n")
    hdr = "".join(f"{u.split('_')[0]:>10}" for u in UNITS)
    print(f"  {'node':<7}{hdr}")
    order = sorted(G, key=lambda v: -float(counts["U6_expected_time"][v]))
    for v in order:
        row = "".join(
            f"{float(counts[u][v]):>10.2f}" if u == "U6_expected_time"
            else f"{counts[u][v]:>10}" for u in UNITS)
        print(f"  {v:<7}{row}")

    print(f"\n  Step 58 — recommended unit U6, as a rate\n")
    print(f"    {'node':<7}{'expected time':>15}{'share of total':>16}")
    tot = sum(counts["U6_expected_time"].values())
    for v in order:
        t = counts["U6_expected_time"][v]
        print(f"    {v:<7}{float(t):>15.4f}{float(t / tot) if tot else 0:>15.2%}")

    # Step 59 -------------------------------------------------------------
    deg = degree_rank(G)
    geo = {v: -c for v, c in geographic_centrality(G).items()}
    exposure = {v: float(counts["U6_expected_time"][v]) for v in G}

    print(f"\n  Step 59 — heuristics against the exposure ranking\n")
    print(f"    {'heuristic':<24}{'Spearman rho':>14}{'top node':>12}")
    rows_h = []
    for name, h in (("degree", deg), ("geographic centrality", geo)):
        rho = spearman(h, exposure)
        top = max(h, key=lambda v: h[v])
        print(f"    {name:<24}{rho:>14.3f}{top:>12}")
        rows_h.append({"heuristic": name, "spearman_rho": round(rho, 4),
                       "top_node": top,
                       "exposure_top_node": order[0],
                       "reproduces_ranking": top == order[0]})

    # Step 60 -------------------------------------------------------------
    shared = sorted(D.shared_functions())[0][1]
    print(f"\n  Step 60 — shared function placement")
    print(f"    specification places the shared function at {shared}")
    print(f"    highest transit exposure under U6: {order[0]}")
    print(f"    {'confirmed' if order[0] == shared else 'DOES NOT MATCH'}")

    rows = [{"node": v, "recommended_unit_U6": str(counts["U6_expected_time"][v]),
             "U6_float": float(counts["U6_expected_time"][v]),
             "U6_share": float(counts["U6_expected_time"][v] / tot) if tot else 0,
             **{u: counts[u][v] for u in UNITS if u != "U6_expected_time"},
             **{f"denom_{u}": denom[u] for u in UNITS},
             "rank_U6": order.index(v) + 1,
             "degree": deg[v]}
            for v in G]

    P.write_csv(OUT / "placement.csv", rows)
    P.write_csv(OUT / "heuristics.csv", rows_h)
    print(f"\n  written  outputs/placement.csv  heuristics.csv\n")
    return 0 if order[0] == shared else 1


if __name__ == "__main__":
    sys.exit(main())
