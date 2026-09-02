"""
Objective 2, Steps 39-43 — the state-space reduction.

RESTRICTION LEMMA (Step 40). L(A, C) depends on A only through A intersect
R(C), where

    R(C) = union of R(b) over the DESTINATIONS b of the chain's segments.

Proof. Let u be a router outside R(d). By the definition of the affected set,
u's forwarding entry for d is unchanged by the failure, so nh_pre(u,d) =
nh_post(u,d) and u's out-edge in the mixed graph for destination d is the same
whether or not u has installed. The functional graph for d is therefore
determined by A intersect R(d), and so are the cycles in it and the exposed
set. A chain is exposed when some segment (a -> b) has a inside the exposed set
for destination b, which depends on A intersect R(b). Taking the union over the
segment destinations gives the claim. QED

Only the destinations of segments enter R(C); the sources do not, because a
source affects the answer through where it sits in the graph rather than
through its own forwarding entry.

The framing paper states that this reduction is "proven rather than asserted,
since it changes the size of the object being summed over". This module
discharges that: the lemma above, and Step 42's verification that the reduced
sum returns the identical rational.

    python src/reduction.py

Writes outputs/reduction.csv.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import chains as CH
import density as DEN
import mixed as MX
import o1_data as D
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
TENANTS = ("A", "B")


# --- Step 39 ---------------------------------------------------------------

@lru_cache(maxsize=None)
def R_chain(failure: str, tenant: str) -> frozenset[str]:
    """R(C), the routers whose state can affect this chain's exposure."""
    R = D.load_affected(failure)
    return frozenset().union(*(R[b] for _, b, _ in CH.segments(tenant)))


def restriction(A: frozenset[str], RC: frozenset[str]) -> frozenset[str]:
    return A & RC


# --- Step 41 ---------------------------------------------------------------

def reduced_classes(failure: str, tenant: str
                    ) -> dict[int, dict[frozenset[str], Fraction]]:
    """Aggregate P(A) over the classes induced by A -> A intersect R(C).

    L is then evaluated once per class rather than once per configuration.
    """
    RC = R_chain(failure, tenant)
    m = D.load_measure(failure)
    out: dict[int, dict[frozenset[str], Fraction]] = {}

    for k, configs in D.load_omega(failure).items():
        classes: dict[frozenset[str], Fraction] = defaultdict(Fraction)
        for A in configs:
            classes[restriction(A, RC)] += m[A]
        out[k] = dict(classes)
    return out


def pi_k_reduced(failure: str, tenant: str) -> dict[int, Fraction]:
    """pi_k evaluated over equivalence classes.

    A representative configuration is needed to call L, since the predicate
    reads the full state. The lemma guarantees any representative gives the
    same answer, and Step 42 verifies it.
    """
    RC = R_chain(failure, tenant)
    reps: dict[tuple[int, frozenset[str]], frozenset[str]] = {}
    for k, configs in D.load_omega(failure).items():
        for A in configs:
            reps.setdefault((k, restriction(A, RC)), A)

    return {k: sum(w * CH.L_chain(failure, reps[(k, r)], tenant)
                   for r, w in classes.items())
            for k, classes in reduced_classes(failure, tenant).items()}


# --- Step 42 ---------------------------------------------------------------

def lemma_holds(failure: str, tenant: str) -> list[str]:
    """Configurations sharing a restriction must share an L value.

    This tests the lemma directly rather than only its consequence.
    """
    RC = R_chain(failure, tenant)
    seen: dict[frozenset[str], int] = {}
    problems = []
    for configs in D.load_omega(failure).values():
        for A in configs:
            r = restriction(A, RC)
            L = CH.L_chain(failure, A, tenant)
            if r in seen and seen[r] != L:
                problems.append(
                    f"{failure} {tenant}: restriction {sorted(r) or '{}'} gives "
                    f"both L=0 and L=1")
            seen.setdefault(r, L)
    return problems


# --- report ----------------------------------------------------------------

def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    rows, problems = [], []

    print(f"\n  {'failure':12}{'tenant':>7}{'|R(C)|':>8}{'R(C)':>26}"
          f"{'states':>8}{'classes':>9}{'factor':>8}{'pi match':>10}")

    tot_states = tot_classes = 0
    for f in locs:
        for tn in TENANTS:
            RC = R_chain(f, tn)
            classes = reduced_classes(f, tn)
            n_states = sum(len(c) for c in D.load_omega(f).values())
            n_classes = sum(len(c) for c in classes.values())

            full, red = DEN.pi_k(f, tn), pi_k_reduced(f, tn)
            match = all(full[k] == red[k] for k in full)
            if not match:
                problems.append(f"{f} {tn}: reduced sum differs")
            problems += lemma_holds(f, tn)

            tot_states += n_states
            tot_classes += n_classes

            print(f"  {f:12}{tn:>7}{len(RC):>8}"
                  f"{(' '.join(sorted(RC)) or '-'):>26}"
                  f"{n_states:>8}{n_classes:>9}{n_states / n_classes:>7.2f}x"
                  f"{('exact' if match else 'NO'):>10}")

            rows.append({
                "failure": f, "tenant": tn,
                "R_C_size": len(RC), "R_C": " ".join(sorted(RC)) or "-",
                "states": n_states, "classes": n_classes,
                "reduction_factor": round(n_states / n_classes, 4),
                "bound_2_pow_RC": 2 ** len(RC),
                "pi_matches_full": match,
            })

    print(f"\n  {'TOTAL':12}{'':>7}{'':>8}{'':>26}"
          f"{tot_states:>8}{tot_classes:>9}{tot_states / tot_classes:>7.2f}x")

    print(f"\n  Step 43 — reduction achieved")
    print(f"    aggregate {tot_states:,} configurations -> {tot_classes:,} "
          f"classes  ({tot_states / tot_classes:.2f}x)")
    best = max(rows, key=lambda r: r["reduction_factor"])
    print(f"    best      {best['failure']} tenant {best['tenant']}: "
          f"{best['reduction_factor']:.2f}x  (|R(C)| = {best['R_C_size']})")
    print(f"    Objective 1 predicted up to 32x from 2^9 -> 2^4 on a single")
    print(f"    destination; a three-segment chain unions three affected sets.")

    P.write_csv(OUT / "reduction.csv", rows)
    print(f"\n  written  outputs/reduction.csv")

    print()
    for p in problems[:10]:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
