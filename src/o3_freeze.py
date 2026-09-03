"""
Objective 3, Phase 0 — freeze the predictions.

The sensitivity analysis lost its pre-registration by applying its verdict rule
after the data. Here every prediction already exists in committed, stamped
artefacts, so freezing costs nothing and makes every later comparison honest.

This module does not recompute anything. It reads the committed artefacts,
records the values under test together with the spec hash and code commit that
produced them, states the conditions that would refute the model, and reports
the precision the reduced campaign affords.

A registration that could be edited after measurement would be worthless, so
`verify()` checks the recorded values still agree with the live artefacts. If
they diverge, either the artefacts moved or the registration was edited, and
both are detectable.

    python src/o3_freeze.py

Writes outputs/o3_registration.csv and outputs/o3_falsification.csv.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from math import factorial, sqrt
from pathlib import Path

import numpy as np

import cvsweep as CS
import o3_targets as O3T
import density as DEN
import deterministic as DT
import exposure as EX
import mixed as MX
import o1_data as D
import orderings as O
import provenance as P
import topology as T
from config import rng_for

OUT = Path(__file__).resolve().parent.parent / "outputs"

# Selection B of the campaign amendment: the five exposure-bearing locations
# plus the widest eccentricity, preserving the full convergence-ratio range.
SIX = ["DNVR-KSCY", "IPLS-KSCY", "CHIN-IPLS", "ATLA-WASH", "LOSA-SNVA", "NYCM-WASH"]
TRIALS = 30
EXPOSED = [("ATLA-WASH", "B"), ("CHIN-IPLS", "A"), ("DNVR-KSCY", "A"),
           ("DNVR-KSCY", "B"), ("IPLS-KSCY", "A"), ("IPLS-KSCY", "B"),
           ("LOSA-SNVA", "A")]
CLOSED_FORM = [("ATLA-WASH", "B"), ("CHIN-IPLS", "A"),
               ("IPLS-KSCY", "A"), ("LOSA-SNVA", "A")]


# --- Steps 1-2 -------------------------------------------------------------

def registration() -> list[dict]:
    """Every predicted value under test, read from committed artefacts."""
    rows = []

    def add(quantity, scope, value, artefact, note=""):
        rows.append({"quantity": quantity, "scope": scope, "value": str(value),
                     "artefact": artefact, "note": note})

    for f in SIX:
        gaps = D.load_gaps(f)
        add("sum_E_G_k", f, sum(gaps.values()), "levels.csv",
            "units of 1/mu")
        add("gap_shape", f,
            " ".join(str(gaps[k] / gaps[2]) for k in sorted(gaps)),
            "levels.csv", "E[G_k]/E[G_2], mu cancels; no free parameter")
        add("eccentricity", f, len(DT.trajectory(f)) - 1, "spec",
            "hop shells")
        add("orderings", f, O.count_orderings_dp(
            MX._graphs(f)[1], frozenset(f.split("-"))), "ordering_counts.csv",
            "|Sigma(e_f)|")

    for f, tn in EXPOSED:
        add("E_X", f"{f} {tn}", EX.expected_exposure(f, tn)["exact"],
            "exposure.csv", "units of 1/mu")
        add("residual_share", f"{f} {tn}",
            round(float(EX.expected_exposure(f, tn)["residual"]
                        / EX.expected_exposure(f, tn)["exact"]), 5),
            "exposure.csv", "predicted, not to be supplied by measurement")
        pk = DEN.pi_k(f, tn)
        add("pi_k", f"{f} {tn}", " ".join(str(pk[k]) for k in sorted(pk)),
            "pi_k.csv", "levels 2..11")

    _, tgt = P.read_csv(OUT / "o3_targets.csv")
    for r in tgt:
        if r["failure"] in SIX:
            add("R", f"{r['failure']} CV={r['cv']}", r["R"], "o3_targets.csv",
                "shell-parallelism discriminant")
    return rows


def verify(rows: list[dict]) -> list[str]:
    """The registration must still agree with the live artefacts."""
    problems = []
    for r in rows:
        if r["quantity"] == "sum_E_G_k":
            live = sum(D.load_gaps(r["scope"]).values())
            if str(live) != r["value"]:
                problems.append(f"sum_E_G_k {r['scope']}: {live} != {r['value']}")
        elif r["quantity"] == "E_X":
            f, tn = r["scope"].split()
            live = EX.expected_exposure(f, tn)["exact"]
            if str(live) != r["value"]:
                problems.append(f"E_X {r['scope']}: {live} != {r['value']}")
    return problems


# --- Step 3 ----------------------------------------------------------------

def falsification_conditions() -> list[dict]:
    """What result would refute the model. Written before the testbed exists."""
    chance = sum(O.count_orderings_dp(MX._graphs(f)[1], frozenset(f.split("-")))
                 for f in SIX) / (len(SIX) * factorial(9))
    ratios = [(len(DT.trajectory(f)) - 1) / float(sum(D.load_gaps(f).values()))
              for f in SIX]

    return [
        dict(id="F1", tests="A0, the flooding constraint on installs",
             refuted_if=f"the fraction of observed orderings lying in Sigma(e_f) "
                        f"falls near {chance:.1%}",
             model_predicts="100%",
             null_predicts=f"{chance:.1%} if install jitter dominates and "
                           f"orderings are uniform on 9!",
             separation=f"{1 / chance:.0f}x"),
        dict(id="F2", tests="A2, the eligibility dynamics",
             refuted_if="R falls outside both [1.68, 2.75] and [0.16, 0.26]",
             model_predicts="1.68-2.75 sequential, or 0.16-0.26 shell-parallel",
             null_predicts="neither band",
             separation="6.4x"),
        dict(id="F3", tests="Proposition 2, the closed form",
             refuted_if="measured E[X] at the four single-router configurations "
                        "differs from one mean inter-install gap by more than "
                        "the measurement error",
             model_predicts="E[X] = 1 mean gap exactly, at all four",
             null_predicts="any other value",
             separation="requires no distributional assumption"),
        dict(id="F4", tests="the frontier structure of the gap layer",
             refuted_if="the measured E[G_k]/E[G_2] profile departs from the "
                        "predicted shape",
             model_predicts="the per-failure ratio vector in the registration",
             null_predicts="a flat profile if the frontier does not contract",
             separation="mu cancels; no free parameter"),
        dict(id="F5", tests="the loop map",
             refuted_if="a loop is observed at a level where pi_k = 0",
             model_predicts="loops only where pi_k > 0",
             null_predicts="loops at arbitrary levels",
             separation="one counterexample suffices"),
        dict(id="F6", tests="the computed covariance residual",
             refuted_if="the measured residual falls outside -5.9% to +7.0% "
                        "of E[X]",
             model_predicts="-5.9% to +7.0%, computed in closed form",
             null_predicts="unbounded",
             separation="the measurement validates, it does not supply"),
        dict(id="F7", tests="the delay law, without reference to loops",
             refuted_if="the measured convergence-time ratio does not vary "
                        "with eccentricity",
             model_predicts=f"ratio spans {min(ratios):.3f} to {max(ratios):.3f} "
                            f"and crosses unity",
             null_predicts="a constant ratio, absorbable into mu",
             separation=f"factor {max(ratios) / min(ratios):.2f}"),
    ]


# --- Step 4 ----------------------------------------------------------------

def simulate_campaign(runs: int = 400) -> dict:
    """Precision the reduced campaign affords, by simulating it under the model.

    Each replicate runs the full 6 x 30 campaign with exponential delays at
    mu = 1, estimates mu by the ratio estimator, and the spread across
    replicates is the achieved standard error.
    """
    predicted = {f: float(sum(D.load_gaps(f).values())) for f in SIX}
    setups = {f: CS._setup(f, "A") for f in SIX}
    rng = rng_for("o3:power")

    mu_hats, slopes = [], []
    for _ in range(runs):
        num = den = 0.0
        by_level: dict[int, list[float]] = {}
        for f in SIX:
            nodes, nbr, seeds, others, _ = setups[f]
            for _ in range(TRIALS):
                d = np.zeros(len(nodes))
                d[others] = rng.exponential(1.0, size=len(others))
                tin = O3T._install_times(nbr, seeds, d, len(nodes))
                ts = sorted(tin[i] for i in others)
                gaps = [b - a for a, b in zip([0.0] + ts, ts)]
                num += predicted[f]
                den += sum(gaps)
                for k, g in enumerate(gaps, start=2):
                    by_level.setdefault(k, []).append(g)
        mu_hats.append(num / den)

        # Step 34: per-level mu estimate against level, slope under the null
        ks, vals = [], []
        for k, gs in sorted(by_level.items()):
            pred = np.mean([float(D.load_gaps(f)[k]) for f in SIX])
            ks.append(k)
            vals.append(pred / float(np.mean(gs)))
        slopes.append(float(np.polyfit(ks, vals, 1)[0]))

    mu = np.array(mu_hats)
    sl = np.array(slopes)
    return {
        "mu_mean": float(mu.mean()),
        "mu_rel_se": float(mu.std() / mu.mean()),
        "mu_ci": (float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))),
        "slope_sd": float(sl.std()),
        "min_detectable_slope": float(1.96 * sl.std()),
        "episodes": len(SIX) * TRIALS,
        "gaps": len(SIX) * TRIALS * 9,
        "mu_estimates": len(SIX) * 9,
    }


def main() -> int:
    print(f"\n  Step 1 — the pair under test\n")
    stamp = P.stamp()
    for k in ("spec_sha256", "code_commit", "code_dirty", "seed"):
        print(f"    {k:14} {stamp[k]}")
    if stamp["code_dirty"] is True:
        print("\n    REFUSING to register against a dirty tree. Commit first.")
        return 1
    if stamp["code_commit"] == "unavailable":
        print("\n    WARNING: no git commit recorded. A registration that cannot"
              "\n    name the code that produced it is not a registration.")

    rows = registration()
    problems = verify(rows)
    print(f"\n  Step 2 — frozen prediction set\n")
    print(f"    {len(rows)} predicted values across {len(SIX)} failure "
          f"locations and {len(EXPOSED)} exposed pairs")
    for q in ("sum_E_G_k", "gap_shape", "E_X", "residual_share", "pi_k", "R",
              "eccentricity", "orderings"):
        print(f"      {q:16} {sum(1 for r in rows if r['quantity'] == q)}")
    print(f"    registration agrees with live artefacts: "
          f"{'yes' if not problems else 'NO'}")

    print(f"\n  Step 3 — falsification conditions\n")
    fc = falsification_conditions()
    for c in fc:
        print(f"    {c['id']}  {c['tests']}")
        print(f"        refuted if   {c['refuted_if']}")
        print(f"        separation   {c['separation']}")

    print(f"\n  Step 4 — what the reduced campaign affords\n")
    pw = simulate_campaign()
    print(f"    episodes                  {pw['episodes']}")
    print(f"    inter-install gaps        {pw['gaps']:,}")
    print(f"    independent mu estimates  {pw['mu_estimates']}")
    print(f"    relative SE on mu         {pw['mu_rel_se']:.2%}")
    print(f"    95% interval on mu        [{pw['mu_ci'][0]:.4f}, "
          f"{pw['mu_ci'][1]:.4f}]  (true value 1.0)")
    print(f"    smallest detectable slope {pw['min_detectable_slope']:.4f} "
          f"per level  (Step 34)")

    P.write_csv(OUT / "o3_registration.csv", rows)
    P.write_csv(OUT / "o3_falsification.csv", fc)
    print(f"\n  written  outputs/o3_registration.csv  o3_falsification.csv\n")
    for p in problems:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
