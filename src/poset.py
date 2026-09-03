"""
Phase 3 — poset eligibility at fixed CV = 1.

Phase 2 varied the delay law at fixed eligibility. This varies eligibility at
fixed delay law. Together they separate the two effects.

    F_poset(A) = { v not in A : every neighbour u of v with h(u) = h(v)-1 is in A }

Clocks stay exponential, so this is a coherent alternative continuous-time
Markov chain on the same lattice with a restricted generator. It is also the
model Objective 1 rejected, so reproducing its ordering counts confirms that
F_poset is the same object the 4.12x comparison was made against.

The loop layer is untouched. Only the frontier and the measure are swapped, and
the assembly is reused through exposure.decomposition rather than forked.

    python src/poset.py

Writes outputs/poset.csv.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import networkx as nx

import chains as CH
import density as DEN
import deterministic as DT
import exposure as EX
import mixed as MX
import o1_data as D
import orderings as O
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
TENANTS = ("A", "B")


# --- Step 3.1 --------------------------------------------------------------

@lru_cache(maxsize=None)
def _preds(failure: str) -> dict[str, frozenset[str]]:
    """Neighbours one hop closer to the seed set."""
    G = MX._graph()
    s, t = failure.split("-")
    Gf = T.post_failure(G, s, t)
    h = DT.hop_distance(failure)
    return {v: frozenset(u for u in Gf.neighbors(v) if h[u] == h[v] - 1)
            for v in Gf if h[v] > 0}


def frontier_poset(failure: str, A: frozenset[str]) -> tuple[str, ...]:
    """Eligible only once every predecessor has installed."""
    pred = _preds(failure)
    return tuple(sorted(v for v in pred if v not in A and pred[v] <= A))


# --- Step 3.3 --------------------------------------------------------------

@lru_cache(maxsize=None)
def measure_poset(failure: str) -> dict[frozenset[str], Fraction]:
    """P_poset(A) by the same forward dynamic programming, exact rational."""
    G = MX._graph()
    S = frozenset(failure.split("-"))
    n = G.number_of_nodes()
    weight = {S: Fraction(1)}
    layer = {S}
    for _ in range(n - len(S)):
        nxt, contrib = set(), defaultdict(Fraction)
        for A in layer:
            F = frontier_poset(failure, A)
            share = weight[A] * Fraction(1, len(F))
            for v in F:
                B = A | {v}
                contrib[B] += share
                nxt.add(B)
        weight.update(contrib)
        layer = nxt
    return weight


def omega_poset(failure: str) -> dict[int, list[frozenset[str]]]:
    out = defaultdict(list)
    for A in measure_poset(failure):
        out[len(A)].append(A)
    return dict(sorted(out.items()))


def gap_poset(failure: str, A: frozenset[str]) -> Fraction:
    """E[G|A] = 1/|F_poset(A)|, in units of 1/mu."""
    return Fraction(1, len(frontier_poset(failure, A)))


# --- report ----------------------------------------------------------------

def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    problems, rows = [], []

    # Step 3.1
    print("\n  Step 3.1 — F_poset(A) subset of F(A)\n")
    checked = 0
    for f in locs:
        Gf, S = MX._graphs(f)[1], frozenset(f.split("-"))
        for A in O.seed_connected_sets(Gf, S):
            if len(A) == G.number_of_nodes():
                continue
            if not set(frontier_poset(f, A)) <= set(O.frontier(Gf, A)):
                problems.append(f"{f}: F_poset not contained in F at {sorted(A)}")
            checked += 1
    print(f"    verified at {checked:,} configurations across {len(locs)} failures: "
          f"{'holds' if not problems else 'FAILS'}")

    # Step 3.2
    print("\n  Step 3.2 — reproduce the Objective 1 poset counts\n")
    print(f"  {'failure':12}{'poset orderings':>17}{'from D3':>10}{'match':>7}")
    total = 0
    for f in locs:
        Gf, S = MX._graphs(f)[1], frozenset(f.split("-"))
        n = sum(1 for _ in _enumerate_poset(f, S, G.number_of_nodes()))
        ref = O.count_poset_linear_extensions(Gf, S)
        total += n
        if n != ref:
            problems.append(f"{f}: poset count {n} != {ref}")
        print(f"  {f:12}{n:>17,}{ref:>10,}{'yes' if n == ref else 'NO':>7}")
    print(f"  {'TOTAL':12}{total:>17,}{36159:>10,}"
          f"{'yes' if total == 36159 else 'NO':>7}")
    if total != 36159:
        problems.append(f"aggregate poset count {total} != 36,159")

    # Step 3.3
    print("\n  Step 3.3 — poset state space and measure\n")
    print(f"  {'failure':12}{'|Omega_pos|':>13}{'|Omega|':>9}{'share':>8}"
          f"{'subset':>8}{'sums to 1':>11}")
    for f in locs:
        op, om = omega_poset(f), D.load_omega(f)
        npos = sum(len(v) for v in op.values())
        nful = sum(len(v) for v in om.values())
        subset = all(set(op[k]) <= set(om[k]) for k in op)
        m = measure_poset(f)
        ones = all(sum(m[A] for A in op[k]) == 1 for k in op)
        if not subset:
            problems.append(f"{f}: Omega_poset not contained in Omega")
        if not ones:
            problems.append(f"{f}: P_poset does not sum to 1")
        print(f"  {f:12}{npos:>13}{nful:>9}{npos / nful:>7.1%}"
              f"{'yes' if subset else 'NO':>8}{'exact' if ones else 'NO':>11}")

    # Step 3.4
    print("\n  Step 3.4 — E[X] under poset dynamics\n")
    print(f"  {'failure':12}{'ten':>4}{'pi_2 pos':>10}{'E[X] pos':>10}"
          f"{'E[X] exp':>10}{'E[X] det':>10}{'pos/exp':>9}{'identity':>10}")
    exposed = [(f, tn) for f in locs for tn in TENANTS
               if any(DEN.pi_k(f, tn).values())]
    for f, tn in exposed:
        m = measure_poset(f)
        parts = EX.expected_exposure(f, tn, measure=m,
                                     gap_fn=lambda A, _f=f: gap_poset(_f, A))
        dec = EX.decomposition(f, tn, measure=m,
                               gap_fn=lambda A, _f=f: gap_poset(_f, A))
        ok = parts["factorised"] + parts["residual"] == parts["exact"]
        pi2 = dec[2]["pi_k"]
        exp = EX.expected_exposure(f, tn)["exact"]
        det = DT.deterministic_exposure(f, tn)
        if not ok:
            problems.append(f"{f} {tn}: poset decomposition not an identity")
        if pi2 != 1:
            problems.append(f"{f} {tn}: pi_2 poset = {pi2}, expected 1")

        # E[G_k] pointwise comparison
        gaps_exp = D.load_gaps(f)
        worse = all(dec[k]["E_G_k"] >= gaps_exp[k] for k in dec)
        if not worse:
            problems.append(f"{f} {tn}: E[G_k] poset not >= exponential")

        print(f"  {f:12}{tn:>4}{float(pi2):>10.3f}{float(parts['exact']):>10.4f}"
              f"{float(exp):>10.4f}{float(det):>10.4f}"
              f"{float(parts['exact'] / exp):>9.3f}{'exact' if ok else 'NO':>10}")
        rows.append({
            "failure": f, "tenant": tn,
            "E_X_poset": str(parts["exact"]),
            "E_X_poset_float": float(parts["exact"]),
            "E_X_exp": str(exp), "E_X_det": str(det),
            "ratio_poset_over_exp": round(float(parts["exact"] / exp), 4),
            "factorised": str(parts["factorised"]),
            "residual": str(parts["residual"]),
            "identity_holds": ok,
            "pi_2_poset": str(pi2),
        })

    P.write_csv(OUT / "poset.csv", rows)
    print(f"\n  written  outputs/poset.csv\n")
    for p in problems[:8]:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


def _enumerate_poset(failure, S, n):
    """Backtracking enumeration under the poset condition."""
    def walk(A):
        if len(A) == n:
            yield ()
            return
        for v in frontier_poset(failure, A):
            for rest in walk(A | {v}):
                yield (v,) + rest
    yield from walk(S)


if __name__ == "__main__":
    sys.exit(main())
