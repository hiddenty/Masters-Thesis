"""
Objective 2, Step 2 — the Objective 1 contract.

Re-running the Objective 1 suite establishes that its tests pass. It does not
say WHICH of its results Objective 2 depends on, and a green suite is a weak
assertion: a deleted test file still passes, and a hardcoded expected count
goes stale the moment a test is added.

This module states the dependency explicitly. Each invariant names the
Objective 2 step that would break if it failed, so a failure here reports a
blocked step rather than a red dot.

    python src/invariants.py

Exit 0 if every invariant holds, 1 otherwise.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from fractions import Fraction

import networkx as nx

import forwarding as F
import levels as L
import measure as M
import orderings as O
import topology as T

H9 = sum(Fraction(1, i) for i in range(1, 10))
results: list[tuple[str, str, bool, str]] = []


def record(iid: str, depends: str, ok: bool, detail: str = "") -> None:
    results.append((iid, depends, ok, detail))


def check_all() -> None:
    G = T.load_graph()
    spec = T.load_spec()
    locs = T.failure_locations(G)

    # I1 -----------------------------------------------------------------
    bridges = list(nx.bridges(G))
    record("I1  two-edge-connected", "Lemma 2, Step 22",
           nx.is_connected(G) and not bridges,
           f"{len(bridges)} bridges")

    # I2 -----------------------------------------------------------------
    ties = T.count_ecmp_ties(G)
    record("I2  no equal-cost ties", "Step 12, functional graph",
           not ties, f"{len(ties)} of 110 pairs")

    # I3 -----------------------------------------------------------------
    n = spec["cascade"]["n"]
    record("I3  cascade n = N - |S|", "Step 39, R(C) vs cascade",
           n == G.number_of_nodes() - 2 == 9, f"n = {n}")

    # I4 -----------------------------------------------------------------
    flood = poset = 0
    for s, t in locs:
        Gf, S = T.post_failure(G, s, t), frozenset({s, t})
        flood += O.count_orderings_dp(Gf, S)
        poset += O.count_poset_linear_extensions(Gf, S)
    record("I4  ordering totals", "Step 3, support size",
           (flood, poset) == (148808, 36159), f"{flood:,} / {poset:,}")

    # I5, I9 --------------------------------------------------------------
    all_norm, all_omega, all_gap, bound_ok = True, True, True, True
    for s, t in locs:
        Gf, S = T.post_failure(G, s, t), frozenset({s, t})
        w = M.measure_by_set(Gf, S)

        lvl = defaultdict(Fraction)
        for A, p in w.items():
            lvl[len(A)] += p
        all_norm &= all(v == 1 for v in lvl.values())

        all_omega &= set(w) == O.seed_connected_sets(Gf, S)

        total = Fraction(0)
        for A in w:
            if len(A) < G.number_of_nodes():
                eg = L.expected_gap_by_state(Gf, A)
                all_gap &= eg == Fraction(1, len(O.frontier(Gf, A)))
                total += w[A] * eg
        bound_ok &= total >= H9

    record("I5  sum P(A) = 1 per level", "Step 32, pi_k <= 1",
           all_norm, "exact rational")
    record("I9  Omega = seed-connected", "Step 32, summation domain", all_omega)
    record("I8a E[G|A] = 1/|F(A)|", "Step 46, residual computable", all_gap)
    record("I8b sum E[G_k] >= H_9", "Step 52, monotone gaps",
           bound_ok, f"H_9 = {float(H9):.6f}")

    # I6, I7 --------------------------------------------------------------
    same = checked = max_depth = 0
    for s, t in locs:
        Gf = T.post_failure(G, s, t)
        post = F.next_hops(Gf)
        for plr, far in ((s, t), (t, s)):
            for d in G:
                if not F.protects(G, plr, d, s, t):
                    continue
                r = F.tilfa_repair(G, Gf, plr, far, d)
                checked += 1
                same += r["first_hop"] == post[d][plr]
                max_depth = max(max_depth, r["n_segments"])
    record("I6  repair hop = post-conv hop", "Step 11, seeds forward as converged",
           same == checked == 110, f"{same}/{checked}")
    record("I7  repair depth <= 1 segment", "Step 10, no mid-path tunnel exit",
           max_depth <= 1, f"max {max_depth}")

    # I10 ------------------------------------------------------------------
    ok, detail = _xfail_intact()
    record("I10 Step 43 xfail intact", "Step 49, closes it", ok, detail)


def _xfail_intact() -> tuple[bool, str]:
    """The deferral must be the expected one.

    A suite reporting '1 xfailed' is satisfied by any xfail. If the Step 43
    marker were removed and a different test marked instead, the count would
    be unchanged and the deferral silently lost.
    """
    import pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))
    try:
        import test_levels
        fn = test_levels.test_within_level_loop_variance
    except (ImportError, AttributeError) as exc:
        return False, f"marker not found: {exc}"

    for m in getattr(fn, "pytestmark", []):
        if m.name == "xfail":
            strict = m.kwargs.get("strict") is True
            raises = m.kwargs.get("raises") is NotImplementedError
            reason = "43" in str(m.kwargs.get("reason", ""))
            if strict and raises and reason:
                return True, "strict, NotImplementedError"
            return False, f"strict={strict} raises={raises} reason={reason}"
    return False, "no xfail mark"


def main() -> int:
    print("\n  Objective 1 results that Objective 2 builds on\n")
    print(f"  {'invariant':<32}{'depends on':<40}status")
    check_all()
    for iid, depends, ok, detail in results:
        print(f"  {iid:<32}{depends:<40}{'ok' if ok else 'FAIL'}"
              f"{('   ' + detail) if detail else ''}")

    failed = [r for r in results if not r[2]]
    print()
    if failed:
        print("  CONTRACT BROKEN. Blocked Objective 2 steps:")
        for iid, depends, _, _ in failed:
            print(f"    {depends}   ({iid.split()[0]})")
        print()
        return 1
    print(f"  {len(results)} invariants hold. Objective 2 may build on them.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
