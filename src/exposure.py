"""
Objective 2, Steps 44-51 — assembling E[X].

    E[X] = sum_k pi_k(C) . E[G_k]  +  sum_k Cov(L_k, G_k)          (Prop. 2)

The residual is the cost of assumption A1, conditional-mean homogeneity of the
gap within a level. Both framing documents describe it as a term that
measurement must supply. It is not: Objective 1 established

    E[G | A] = 1 / (|F(A)| . mu)                                   (Cor. 1)

so both factors of the covariance are known in closed form and the residual is
computable here, exactly. Objective 3's role changes accordingly, from
supplying an unknown to validating a prediction.

All quantities are in units of 1/mu. Objective 3 supplies the single scalar.

    python src/exposure.py

Writes outputs/exposure.csv and outputs/a1_map.csv.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import chains as CH
import density as DEN
import levels as L
import mixed as MX
import o1_data as D
import orderings as O
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
TENANTS = ("A", "B")

EXACT_BY_CONSTRUCTION = "exact: L constant in level"
EXACT_BY_COINCIDENCE = "exact: residual zero despite variance"
A1_DEPENDENT = "A1-dependent"


def _case(failure: str):
    G = MX._graph()
    s, t = failure.split("-")
    return T.post_failure(G, s, t), frozenset({s, t})


def decomposition(failure: str, tenant: str,
                  measure: dict | None = None,
                  gap_fn=None) -> dict[int, dict[str, Fraction]]:
    """Per level: pi_k, E[G_k], E[L.G|k] and the covariance residual.

    `measure` and `gap_fn` default to the frontier-product measure and
    E[G|A] = 1/|F(A)| of Objective 1. Passing alternatives evaluates the same
    assembly under different dynamics, which is how the poset comparison of
    Phase 3 reuses this code rather than forking it. The loop layer is
    untouched either way: L(A, C) is delay-independent.
    """
    Gf, S = _case(failure)
    m = measure if measure is not None else D.load_measure(failure)
    gap = gap_fn if gap_fn is not None else (lambda A: L.expected_gap_by_state(Gf, A))

    levels: dict[int, list] = {}
    for A in m:
        levels.setdefault(len(A), []).append(A)
    N = MX._graph().number_of_nodes()

    out: dict[int, dict[str, Fraction]] = {}
    for k, configs in sorted(levels.items()):
        if k >= N:                              # the converged level has no gap
            continue
        pi = eg = elg = Fraction(0)
        for A in configs:
            g = gap(A)
            l = Fraction(CH.L_chain(failure, A, tenant))
            pi += m[A] * l
            eg += m[A] * g
            elg += m[A] * l * g
        out[k] = {"pi_k": pi, "E_G_k": eg, "E_LG_k": elg,
                  "cov_k": elg - pi * eg}
    return out


def expected_exposure(failure: str, tenant: str,
                      measure: dict | None = None,
                      gap_fn=None) -> dict[str, Fraction]:
    """Steps 45-47. The identity must hold as an equality of rationals."""
    levels = decomposition(failure, tenant, measure, gap_fn)
    return {
        "factorised": sum(v["pi_k"] * v["E_G_k"] for v in levels.values()),
        "residual": sum(v["cov_k"] for v in levels.values()),
        "exact": sum(v["E_LG_k"] for v in levels.values()),
    }


def loop_variance(failure: str, tenant: str) -> dict[int, Fraction]:
    """Step 49, closing Objective 1's deferral."""
    Gf, S = _case(failure)
    return L.within_level_loop_variance(
        Gf, S, lambda A: Fraction(CH.L_chain(failure, A, tenant)))


def a1_status(failure: str, tenant: str) -> dict[int, str]:
    """Step 50. Where is A1 load-bearing, and where is it not needed at all."""
    var = loop_variance(failure, tenant)
    dec = decomposition(failure, tenant)
    out = {}
    for k, v in dec.items():
        if var.get(k, Fraction(0)) == 0:
            out[k] = EXACT_BY_CONSTRUCTION
        elif v["cov_k"] == 0:
            out[k] = EXACT_BY_COINCIDENCE
        else:
            out[k] = A1_DEPENDENT
    return out


def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    rows, a1_rows, problems = [], [], []

    active = [(f, tn) for f in locs for tn in TENANTS
              if any(DEN.pi_k(f, tn).values())]

    print(f"\n  Steps 45-48 — E[X] in units of 1/mu\n")
    print(f"  {'failure':12}{'tenant':>7}{'factorised':>13}{'residual':>12}"
          f"{'exact':>12}{'residual %':>12}{'identity':>10}")

    for f, tn in active:
        parts = expected_exposure(f, tn)
        ok = parts["factorised"] + parts["residual"] == parts["exact"]
        if not ok:
            problems.append(f"{f} {tn}: identity fails")
        share = float(parts["residual"] / parts["exact"]) if parts["exact"] else 0.0
        print(f"  {f:12}{tn:>7}{float(parts['factorised']):>13.5f}"
              f"{float(parts['residual']):>12.5f}{float(parts['exact']):>12.5f}"
              f"{share:>11.2%}{('exact' if ok else 'NO'):>10}")
        rows.append({
            "failure": f, "tenant": tn,
            "factorised": str(parts["factorised"]),
            "factorised_float": float(parts["factorised"]),
            "residual": str(parts["residual"]),
            "residual_float": float(parts["residual"]),
            "exact": str(parts["exact"]),
            "exact_float": float(parts["exact"]),
            "residual_share": round(share, 6),
            "identity_holds": ok,
        })

    for f in locs:
        for tn in TENANTS:
            if (f, tn) not in active:
                rows.append({"failure": f, "tenant": tn, "factorised": "0",
                             "factorised_float": 0.0, "residual": "0",
                             "residual_float": 0.0, "exact": "0",
                             "exact_float": 0.0, "residual_share": 0.0,
                             "identity_holds": True})

    # Steps 49-50 -----------------------------------------------------------
    print(f"\n  Steps 49-50 — where A1 is load-bearing\n")
    print(f"  {'failure':12}{'tenant':>7}{'exact by':>10}{'exact by':>11}"
          f"{'A1-':>8}")
    print(f"  {'':12}{'':>7}{'construction':>10}{'coincidence':>11}"
          f"{'dependent':>8}")

    tally = defaultdict(int)
    for f in locs:
        for tn in TENANTS:
            st = a1_status(f, tn)
            var = loop_variance(f, tn)
            dec = decomposition(f, tn)
            c = {k: sum(1 for v in st.values() if v == k)
                 for k in (EXACT_BY_CONSTRUCTION, EXACT_BY_COINCIDENCE,
                           A1_DEPENDENT)}
            for k, v in c.items():
                tally[k] += v
            if (f, tn) in active:
                print(f"  {f:12}{tn:>7}{c[EXACT_BY_CONSTRUCTION]:>10}"
                      f"{c[EXACT_BY_COINCIDENCE]:>11}{c[A1_DEPENDENT]:>8}")
            for k in sorted(st):
                a1_rows.append({
                    "failure": f, "tenant": tn, "level_k": k,
                    "var_L": str(var.get(k, Fraction(0))),
                    "var_L_float": float(var.get(k, Fraction(0))),
                    "cov_k": str(dec[k]["cov_k"]),
                    "cov_k_float": float(dec[k]["cov_k"]),
                    "status": st[k],
                })

    total = sum(tally.values())
    print(f"\n  across all {total} (failure, tenant, level) triples:")
    for k in (EXACT_BY_CONSTRUCTION, EXACT_BY_COINCIDENCE, A1_DEPENDENT):
        print(f"    {k:<40}{tally[k]:>5}  ({100 * tally[k] / total:.1f}%)")

    P.write_csv(OUT / "exposure.csv", rows)
    P.write_csv(OUT / "a1_map.csv", a1_rows)
    print(f"\n  written  outputs/exposure.csv  a1_map.csv")

    print()
    for p in problems[:10]:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
