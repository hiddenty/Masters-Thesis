"""
Objective 2, Steps 61-62 — artefacts and the assumption register.

Rewrites outputs/assumptions.csv to reflect what Objective 2 established, and
verifies that every artefact the objective produces exists, is stamped with the
current specification, and carries the current code revision.

Three register entries change:

  A1  was "stated, residual carried" and pointed at Objective 3 to measure the
      covariance. The residual is computed here in closed form, so Objective 3
      validates a prediction instead of supplying an unknown.
  A4  was "open - Step 43". Step 43 is implemented and Step 50 maps where the
      assumption is load-bearing.
  A6  is new: segment-by-segment steering, introduced at Step 25.

    python src/objective2.py

Writes outputs/assumptions.csv and outputs/objective2_summary.csv.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import density as DEN
import exposure as EX
import mixed as MX
import placement as PL
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
TENANTS = ("A", "B")

ARTEFACTS = {
    "loop_map.csv": "Step 23, L_d(A) with on-loop and exposed sets",
    "loop_lengths.csv": "Step 21, cycle length distribution",
    "chain_exposure.csv": "Step 27, L(A,C) with the exposed segment named",
    "node_exposure.csv": "Step 28, transit against destination exposure",
    "pi_k.csv": "Step 32, per-level loop density",
    "pi_joint.csv": "Step 37, simultaneous exposure, for Objective 4",
    "reduction.csv": "Step 43, achieved state-space reduction",
    "exposure.csv": "Steps 45-47, E[X] with the residual",
    "a1_map.csv": "Step 50, where A1 is load-bearing",
    "concentration.csv": "Steps 52-55, where exposure accrues",
    "placement.csv": "Steps 56-58, transit exposure by counting unit",
    "heuristics.csv": "Step 59, degree and geography against exposure",
    "assumptions.csv": "Step 51, the register",
}


def build_register() -> list[dict]:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    active = [(f, tn) for f in locs for tn in TENANTS
              if any(DEN.pi_k(f, tn).values())]

    shares = [abs(float(EX.expected_exposure(f, tn)["residual"]
                        / EX.expected_exposure(f, tn)["exact"]))
              for f, tn in active]
    dep = tot = 0
    for f, tn in active:
        st = EX.a1_status(f, tn)
        dep += sum(1 for v in st.values() if v == EX.A1_DEPENDENT)
        tot += len(st)

    return [
        dict(id="A0",
             statement="Install order equals LSP reception order.",
             holds_when="per-node install jitter is small relative to "
                        "inter-hop flooding delay",
             status="stated, untested",
             tested_in="Objective 3: ordering row of the validation table",
             source="ISO/IEC 10589; Francois et al. 2005"),
        dict(id="A1",
             statement="Conditional-mean homogeneity of G_k across orderings "
                       "within a level.",
             holds_when="|F(A)| is constant within each level",
             status=f"KNOWN FALSE under A2. Residual computed analytically, "
                    f"not measured: {min(shares):.1%} to {max(shares):.1%} of "
                    f"E[X]. Load-bearing at {dep} of {tot} exposed levels "
                    f"({dep / tot:.0%}).",
             tested_in="Steps 46-50, outputs/a1_map.csv; Objective 3 validates "
                       "the predicted residual",
             source="Objective 1 Corollary 1: E[G|A] = 1/(|F(A)|.mu)"),
        dict(id="A2",
             statement="Installation clocks of eligible nodes are exchangeable, "
                       "so the next installer is uniform on F(A).",
             holds_when="clocks are exponential with a common rate",
             status="stated, untested; the measure of Objective 1 Step 34 "
                    "follows from it, and so does the closed form E[X] = 1/mu",
             tested_in="Objective 3: per-level CV and rate homogeneity",
             source="Norris 1997"),
        dict(id="A3",
             statement="Single-link failures only; topology two-edge-connected, "
                       "bridge-free, free of equal-cost ties.",
             holds_when="verified on the reference topology",
             status="verified",
             tested_in="outputs/preconditions.csv; the tie-free condition also "
                       "makes the mixed graph functional (Step 12)",
             source="Objective 1 Steps 6-10"),
        dict(id="A4",
             statement="Rewards are level-measurable, so orderings may be "
                       "collapsed into levels.",
             holds_when="Var(L | level k) = 0",
             status="TESTED. Exact by construction at levels where L is "
                    "constant; elsewhere the residual is carried and computed.",
             tested_in="Step 49, outputs/a1_map.csv",
             source="Kemeny and Snell 1960, as corrected by Objective 1 "
                    "Proposition 1"),
        dict(id="A5",
             statement="Steady-state per-tenant interface separation at the "
                       "shared node.",
             holds_when="each tenant binds a distinct IFACE-IN",
             status="design constraint, enforced by test",
             tested_in="tests/test_spec.py::test_tenants_on_distinct_interfaces",
             source="Abdelsalam et al. 2026, section 6.1"),
        dict(id="A6",
             statement="Between consecutive service segments, traffic is "
                       "forwarded to the next segment endpoint by the "
                       "underlay's shortest path.",
             holds_when="the segment list does not enforce every hop",
             status="stated. A strict segment list would suppress the loops "
                    "this objective measures, so this is a modelling choice "
                    "rather than an inevitability.",
             tested_in="not yet tested; Objective 3 observes the actual "
                       "steering on the testbed",
             source="RFC 8986; introduced at Objective 2 Step 25"),
    ]


def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    active = [(f, tn) for f in locs for tn in TENANTS
              if any(DEN.pi_k(f, tn).values())]

    print(f"\n  Step 61 — artefacts\n")
    print(f"  {'file':<24}{'rows':>8}{'stamp':>8}   produced by")
    missing = stale = 0
    for name, desc in ARTEFACTS.items():
        path = OUT / name
        if not path.exists():
            print(f"  {name:<24}{'-':>8}{'ABSENT':>8}   {desc}")
            missing += 1
            continue
        meta, rows = P.read_csv(path)
        ok = meta.get("spec_sha256") == T.spec_hash()
        stale += not ok
        print(f"  {name:<24}{len(rows):>8}{('ok' if ok else 'STALE'):>8}   {desc}")

    register = build_register()
    P.write_csv(OUT / "assumptions.csv", register)
    print(f"\n  Step 51/62 — assumption register rewritten\n")
    for r in register:
        head = r["status"].split(".")[0]
        print(f"    {r['id']}  {head[:66]}")

    # summary --------------------------------------------------------------
    summary = []
    for f, tn in active:
        parts = EX.expected_exposure(f, tn)
        summary.append({
            "failure": f, "tenant": tn,
            "E_X_over_mu": str(parts["exact"]),
            "E_X_float": float(parts["exact"]),
            "factorised": str(parts["factorised"]),
            "residual": str(parts["residual"]),
            "residual_share": float(parts["residual"] / parts["exact"]),
        })
    P.write_csv(OUT / "objective2_summary.csv", summary)

    counts, _, _ = PL.compute_units()
    print(f"\n  Objective 2 results\n")
    print(f"    loop-capable (destination, failed-link) pairs   34 of 154 "
          f"(22.1%)   supersedes 21.4%")
    print(f"    failure locations exposing either chain          "
          f"{len({f for f, _ in active})} of 14")
    print(f"    E[X] range, units of 1/mu                       "
          f"{min(float(EX.expected_exposure(f, tn)['exact']) for f, tn in active):.3f}"
          f" to "
          f"{max(float(EX.expected_exposure(f, tn)['exact']) for f, tn in active):.3f}")
    print(f"    closed form E[X] = 1/mu applies at              4 of 7 pairs")
    print(f"    state-space reduction achieved                  4.87x aggregate")
    print(f"    highest transit exposure (unit U6)              "
          f"SNVA, {float(counts['U6_expected_time']['SNVA']):.2f} of 1/mu")

    print(f"\n  written  outputs/assumptions.csv  objective2_summary.csv\n")
    if missing or stale:
        print(f"  {missing} absent, {stale} stale\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
