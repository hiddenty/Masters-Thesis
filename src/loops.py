"""
Objective 2, Steps 15-23 — the loop predicate.

Because each router has exactly one next hop per destination (Step 12), the
mixed forwarding graph is FUNCTIONAL: following successors from any router
yields a unique walk that either reaches d or enters a cycle. General cycle
detection is unnecessary; Tarjan's treatment covers the arbitrary digraph, and
this case admits a linear walk with three states per router.

Three sets are produced per (A, d):

  on-loop   routers lying on a cycle
  exposed   routers whose walk enters a cycle: the on-loop set together with
            the trees feeding into it
  reaching  routers whose walk terminates at d

The distinction between on-loop and exposed matters in Phase 3. The chain
predicate asks whether the chain's traffic enters a loop, not whether a loop
exists somewhere in the network.

    python src/loops.py

Writes outputs/loop_map.csv and outputs/loop_lengths.csv.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import mixed as MX
import o1_data as D
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"

REACHES, LOOPS = True, False


# --- Steps 16-19 -----------------------------------------------------------

def analyse(g: dict[str, str], d: str) -> tuple[dict[str, bool], list[list[str]]]:
    """One pass over the functional graph.

    Returns the per-router status (reaches d, or enters a cycle) and the list
    of distinct cycles found. Each router is walked at most once because a
    resolved status terminates any later walk that meets it.
    """
    status: dict[str, bool] = {}
    cycles: list[list[str]] = []

    for start in g:
        if start in status:
            continue
        path, seen_at, cur = [], {}, start

        while True:
            if cur == d:
                result = REACHES
                break
            if cur in status:
                result = status[cur]
                break
            if cur in seen_at:
                cycle = path[seen_at[cur]:]
                cycles.append(cycle)
                for r in cycle:
                    status[r] = LOOPS
                result = LOOPS
                break
            seen_at[cur] = len(path)
            path.append(cur)
            cur = g.get(cur)
            if cur is None:                      # cannot occur; Step 13
                result = LOOPS
                break

        for r in path:
            status.setdefault(r, result)

    return status, cycles


def loop_state(failure: str, A: frozenset[str], d: str) -> dict:
    g = MX.mixed_graph(failure, A, d)
    status, cycles = analyse(g, d)
    on_loop = {r for c in cycles for r in c}
    return {
        "loop": bool(cycles),                                    # Step 17
        "on_loop": frozenset(on_loop),                           # Step 18
        "exposed": frozenset(r for r, ok in status.items() if ok is LOOPS),
        "cycles": cycles,                                        # Step 21
    }


def L_d(failure: str, A: frozenset[str], d: str) -> int:
    """The per-destination loop indicator."""
    return int(loop_state(failure, A, d)["loop"])


# --- Step 20: the independent check ---------------------------------------

def two_router_loops(failure: str, A: frozenset[str], d: str) -> set[frozenset[str]]:
    """Pairs (u,v) with nh(u,d) = v and nh(v,d) = u.

    Francois and Bonaventure characterise the elementary transient loop this
    way. Checking the walk-based predicate against a closed condition on
    adjacent pairs is an independent route to the same answer, in the spirit of
    Objective 1's brute-force verification.
    """
    g = MX.mixed_graph(failure, A, d)
    return {frozenset({u, v}) for u, v in g.items()
            if v is not None and g.get(v) == u}


# --- report ----------------------------------------------------------------

def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]

    map_rows, length_counter = [], Counter()
    pair_loop_capable: dict[tuple[str, str], bool] = defaultdict(bool)
    problems = []
    total_states = loop_states = 0

    print(f"\n  {'failure':12}{'(A,d)':>9}{'with loop':>11}{'share':>8}"
          f"{'loop-capable (d)':>18}")

    for f in locs:
        n_states = n_loops = 0
        capable_d = set()

        for level, configs in D.load_omega(f).items():
            for A in configs:
                for d in G:
                    st = loop_state(f, A, d)
                    n_states += 1
                    if st["loop"]:
                        n_loops += 1
                        capable_d.add(d)
                        pair_loop_capable[(f, d)] = True
                        for c in st["cycles"]:
                            length_counter[len(c)] += 1

                    # Step 20: cross-check on two-router cycles
                    walk_pairs = {frozenset(c) for c in st["cycles"] if len(c) == 2}
                    if walk_pairs != two_router_loops(f, A, d):
                        problems.append(f"{f} {sorted(A)} {d}: two-router mismatch")

                    # Step 22: the converged boundary only.
                    #
                    # The procedure originally asserted no loop at level 2 as
                    # well, on the reasoning that no router has installed. That
                    # is wrong: level 2 is A = S, so the two endpoints HAVE
                    # installed and nobody else has. That is not the absence of
                    # disagreement, it is the classic microloop condition, and
                    # loops do occur there.
                    if len(A) == G.number_of_nodes() and st["loop"]:
                        problems.append(f"{f} level {len(A)} {d}: loop when converged")

                    map_rows.append({
                        "failure": f, "level_k": level,
                        "state": " ".join(sorted(A)), "destination": d,
                        "loop": int(st["loop"]),
                        "on_loop": " ".join(sorted(st["on_loop"])) or "-",
                        "exposed": " ".join(sorted(st["exposed"])) or "-",
                        "n_exposed": len(st["exposed"]),
                        "cycle_len": st["cycles"][0].__len__() if st["cycles"] else 0,
                    })

        total_states += n_states
        loop_states += n_loops
        print(f"  {f:12}{n_states:>9,}{n_loops:>11,}"
              f"{100 * n_loops / n_states:>7.1f}%{len(capable_d):>13} of 11")

    # Step 23 --------------------------------------------------------------
    capable = sum(1 for v in pair_loop_capable.values() if v)
    n_pairs = len(locs) * G.number_of_nodes()

    print(f"\n  {total_states:,} (configuration, destination) states examined")
    print(f"  {loop_states:,} contain a loop  "
          f"({100 * loop_states / total_states:.1f}%)")
    print(f"\n  Step 23 — loop-capable (destination, failed-link) pairs")
    print(f"    {capable} of {n_pairs}  ({100 * capable / n_pairs:.1f}%)"
          f"   previously reported: 21.4%")

    print(f"\n  Step 21 — cycle length distribution")
    for ln in sorted(length_counter):
        print(f"    length {ln}: {length_counter[ln]:,} occurrences")

    P.write_csv(OUT / "loop_map.csv", map_rows)
    P.write_csv(OUT / "loop_lengths.csv",
                [{"cycle_length": k, "occurrences": v}
                 for k, v in sorted(length_counter.items())])
    print(f"\n  written  outputs/loop_map.csv ({len(map_rows):,} rows)  "
          f"loop_lengths.csv")

    print()
    for p in problems[:10]:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
