"""
Objective 2, Steps 32-38 — the per-level loop density.

    pi_k(C) = sum over A in Omega_k of P(A) . L(A, C)

Exact rational throughout. This is where the ordering layer of Objective 1 and
the loop map of Phase 3 combine, and it is the last quantity needed before
E[X] can be assembled.

ON THE BOUNDARIES. The procedure's Step 33 asserts pi_2 = 0 and pi_11 = 0.
Only the second holds. Level 2 is A = S, in which the two endpoints have
installed and nobody else has; that is the classic microloop condition rather
than the absence of disagreement, and seven (failure, tenant) pairs are exposed
there. The same error appeared at Step 22 and has the same cause.

    python src/density.py

Writes outputs/pi_k.csv and outputs/pi_joint.csv.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import chains as CH
import mixed as MX
import o1_data as D
import orderings as O
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
TENANTS = ("A", "B")


# --- Step 32 ---------------------------------------------------------------

def pi_k(failure: str, tenant: str) -> dict[int, Fraction]:
    """Per-level loop density, exact."""
    m = D.load_measure(failure)
    return {k: sum(m[A] * CH.L_chain(failure, A, tenant) for A in configs)
            for k, configs in D.load_omega(failure).items()}


def pi_joint(failure: str) -> dict[int, Fraction]:
    """Both chains simultaneously exposed (Step 37).

    Objective 4 uses this as an upper bound on cross-tenant misattribution:
    simultaneous exposure is necessary for it, not sufficient.
    """
    m = D.load_measure(failure)
    return {k: sum(m[A] * min(CH.L_chain(failure, A, t) for t in TENANTS)
                   for A in configs)
            for k, configs in D.load_omega(failure).items()}


# --- Step 34: the independent route ---------------------------------------

def pi_k_by_orderings(failure: str, tenant: str) -> dict[int, Fraction]:
    """pi_k summed over enumerated orderings rather than over Omega_k.

    Shares none of the subset aggregation. Sum-to-one does not detect a
    predicate that is wrong in a way that normalises.
    """
    G = MX._graph()
    s, t = failure.split("-")
    Gf, S = T.post_failure(G, s, t), frozenset({s, t})

    acc: dict[int, Fraction] = defaultdict(Fraction)
    for sigma in O.enumerate_orderings(Gf, S):
        A, p = S, Fraction(1)
        prefixes = [S]
        for v in sigma:
            p *= Fraction(1, len(O.frontier(Gf, A)))
            A = A | {v}
            prefixes.append(A)
        for Aj in prefixes:
            acc[len(Aj)] += p * CH.L_chain(failure, Aj, tenant)
    return dict(acc)


# --- Step 38: what the measure contributes --------------------------------

def pi_k_uniform(failure: str, tenant: str) -> dict[int, Fraction]:
    """pi_k under the uniform measure over orderings.

    This is what treating the enumeration as the distribution amounts to.
    """
    G = MX._graph()
    s, t = failure.split("-")
    Gf, S = T.post_failure(G, s, t), frozenset({s, t})

    total = 0
    visits: dict[int, Fraction] = defaultdict(Fraction)
    for sigma in O.enumerate_orderings(Gf, S):
        total += 1
        A = S
        prefixes = [S]
        for v in sigma:
            A = A | {v}
            prefixes.append(A)
        for Aj in prefixes:
            visits[len(Aj)] += CH.L_chain(failure, Aj, tenant)
    return {k: Fraction(v, total) for k, v in visits.items()}


# --- report ----------------------------------------------------------------

def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    rows, joint_rows, problems = [], [], []

    print(f"\n  Step 32 — pi_k by failure and tenant (non-zero locations)\n")
    print(f"  {'failure':12}{'tenant':>8}" +
          "".join(f"{'k=' + str(k):>8}" for k in range(2, 12)) + f"{'peak':>7}")

    active = []
    for f in locs:
        for tn in TENANTS:
            pk = pi_k(f, tn)
            if not any(pk.values()):
                continue
            active.append((f, tn))
            peak = max(pk, key=lambda k: pk[k])
            print(f"  {f:12}{tn:>8}" +
                  "".join(f"{float(pk[k]):>8.3f}" for k in range(2, 12)) +
                  f"{peak:>7}")

            for k, v in pk.items():
                if not 0 <= v <= 1:
                    problems.append(f"{f} {tn} k={k}: pi = {v}")
                rows.append({"failure": f, "tenant": tn, "level_k": k,
                             "pi_k": str(v), "pi_k_float": float(v)})

    for f in locs:
        pj = pi_joint(f)
        for k, v in pj.items():
            joint_rows.append({"failure": f, "level_k": k,
                               "pi_joint": str(v), "pi_joint_float": float(v)})
            for tn in TENANTS:
                if v > pi_k(f, tn).get(k, Fraction(0)):
                    problems.append(f"{f} k={k}: joint exceeds tenant {tn}")

    # Step 33 (corrected) --------------------------------------------------
    n_lvl2 = sum(1 for f, tn in active if pi_k(f, tn)[2] > 0)
    n_conv = sum(1 for f, tn in active if pi_k(f, tn)[11] != 0)
    print(f"\n  Step 33 — boundaries")
    print(f"    pi at the converged level is zero everywhere: "
          f"{'yes' if n_conv == 0 else 'NO'}")
    print(f"    pi at level 2 is non-zero at {n_lvl2} of {len(active)} "
          f"active (failure, tenant) pairs")
    if n_conv:
        problems.append("non-zero pi at the converged level")

    # Step 34 ---------------------------------------------------------------
    print(f"\n  Step 34 — against summation over orderings")
    for f, tn in active[:4]:
        a, b = pi_k(f, tn), pi_k_by_orderings(f, tn)
        agree = all(a[k] == b.get(k, Fraction(0)) for k in a)
        print(f"    {f:12} tenant {tn}: {'exact agreement' if agree else 'MISMATCH'}")
        if not agree:
            problems.append(f"{f} {tn}: routes disagree")

    # Step 38 ---------------------------------------------------------------
    print(f"\n  Step 38 — frontier-product measure against uniform")
    print(f"    {'failure':12}{'tenant':>8}{'sum pi (exact)':>16}"
          f"{'sum pi (uniform)':>18}{'relative diff':>15}")
    for f, tn in active:
        pk, pu = pi_k(f, tn), pi_k_uniform(f, tn)
        se, su = sum(pk.values()), sum(pu.values())
        rel = float((su - se) / se) if se else 0.0
        print(f"    {f:12}{tn:>8}{float(se):>16.4f}{float(su):>18.4f}"
              f"{rel:>14.1%}")

    P.write_csv(OUT / "pi_k.csv", rows)
    P.write_csv(OUT / "pi_joint.csv", joint_rows)
    print(f"\n  written  outputs/pi_k.csv ({len(rows)} rows)  pi_joint.csv")

    print()
    for p in problems[:10]:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
