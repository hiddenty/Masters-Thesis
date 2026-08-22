"""
Objective 2, Steps 52-55 — where exposure accrues.

The procedure's Phase 7 was written to establish that exposure concentrates at
LATER convergence levels. Three of its premises do not hold, and this module
reports what does.

  Step 52 claims E[G_k] is monotone in k. It is not. E[G_k] = E[1/|F(A)|] and
  the frontier expands as the cascade spreads outward before contracting as
  vertices run out, so E[G_k] is U-shaped: it falls from k=2, bottoms at k=3
  or 4, then rises.

  Step 53 expects pi_k to peak in the interior. It peaks at k=2 and decreases
  monotonically (Phase 4).

  Step 55 refers to a monotone likelihood ratio argument. The likelihood ratio
  between the exposure weighting and the loop-density weighting at level k is
  proportional to E[G_k], so MLR requires E[G_k] monotone. It is not, and the
  argument is withdrawn rather than asserted.

What survives is the direction, established numerically rather than by an
ordering: the CENTROID of exposure exceeds the centroid of loop density at
every failure location. Exposure is shifted later relative to loop density
while both remain front-loaded.

    python src/concentration.py

Writes outputs/concentration.csv.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import density as DEN
import mixed as MX
import o1_data as D
import orderings as O
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
TENANTS = ("A", "B")


def gaps_are_monotone(failure: str) -> bool:
    eg = D.load_gaps(failure)
    ks = sorted(eg)
    return all(eg[k] <= eg[k + 1] for k in ks[:-1])


def gap_shape(failure: str) -> tuple[int, str]:
    """(argmin level, shape). U-shaped when the minimum is interior."""
    eg = D.load_gaps(failure)
    ks = sorted(eg)
    lo = min(ks, key=lambda k: eg[k])
    if lo == ks[0]:
        return lo, "increasing"
    if lo == ks[-1]:
        return lo, "decreasing"
    return lo, "U-shaped"


def centroids(failure: str, tenant: str) -> tuple[Fraction, Fraction]:
    """(loop-density centroid, exposure centroid) over levels."""
    pk, eg = DEN.pi_k(failure, tenant), D.load_gaps(failure)
    ks = sorted(eg)
    tot_pi = sum(pk[k] for k in ks)
    w = {k: pk[k] * eg[k] for k in ks}
    tot_w = sum(w.values())
    if tot_pi == 0 or tot_w == 0:
        return Fraction(0), Fraction(0)
    return (sum(k * pk[k] for k in ks) / tot_pi,
            sum(k * w[k] for k in ks) / tot_w)


def mlr_holds(failure: str) -> bool:
    """The likelihood ratio between the two weightings is E[G_k]."""
    return gaps_are_monotone(failure)


def cumulative_share(failure: str, tenant: str) -> dict[int, Fraction]:
    """Fraction of E[X] accrued by the end of level k."""
    pk, eg = DEN.pi_k(failure, tenant), D.load_gaps(failure)
    ks = sorted(eg)
    w = {k: pk[k] * eg[k] for k in ks}
    total = sum(w.values())
    if total == 0:
        return {k: Fraction(0) for k in ks}
    acc, out = Fraction(0), {}
    for k in ks:
        acc += w[k]
        out[k] = acc / total
    return out


def level_reaching(share: dict[int, Fraction], target: Fraction) -> int:
    for k in sorted(share):
        if share[k] >= target:
            return k
    return max(share)


def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    active = [(f, tn) for f in locs for tn in TENANTS
              if any(DEN.pi_k(f, tn).values())]
    rows = []

    print(f"\n  Step 52 — the shape of E[G_k]\n")
    print(f"  {'failure':12}{'monotone':>10}{'shape':>12}{'min at k':>10}")
    for f in locs[:6]:
        lo, shape = gap_shape(f)
        print(f"  {f:12}{('yes' if gaps_are_monotone(f) else 'no'):>10}"
              f"{shape:>12}{lo:>10}")
    print(f"\n    E[G_k] = E[1/|F(A)|]. The frontier expands as the cascade")
    print(f"    spreads, then contracts as vertices run out, so the expected")
    print(f"    gap falls before it rises. Step 52's premise does not hold.")

    print(f"\n  Steps 53-55 — where exposure accrues\n")
    print(f"  {'failure':12}{'tenant':>7}{'pi peak':>9}{'pi centroid':>13}"
          f"{'exp centroid':>14}{'shift':>8}{'MLR':>6}")

    for f, tn in active:
        pk = DEN.pi_k(f, tn)
        c_pi, c_ex = centroids(f, tn)
        peak = max(pk, key=lambda k: pk[k])
        share = cumulative_share(f, tn)
        mlr = mlr_holds(f)

        print(f"  {f:12}{tn:>7}{peak:>9}{float(c_pi):>13.4f}"
              f"{float(c_ex):>14.4f}{float(c_ex - c_pi):>8.4f}"
              f"{('yes' if mlr else 'no'):>6}")

        rows.append({
            "failure": f, "tenant": tn,
            "pi_peak_level": peak,
            "pi_centroid": str(c_pi), "pi_centroid_float": float(c_pi),
            "exposure_centroid": str(c_ex),
            "exposure_centroid_float": float(c_ex),
            "shift": float(c_ex - c_pi),
            "mlr_holds": mlr,
            "gap_shape": gap_shape(f)[1],
            "level_50pc": level_reaching(share, Fraction(1, 2)),
            "level_90pc": level_reaching(share, Fraction(9, 10)),
        })

    print(f"\n  Cumulative share of E[X] by level\n")
    print(f"  {'failure':12}{'tenant':>7}" +
          "".join(f"{'k=' + str(k):>8}" for k in range(2, 11)))
    for f, tn in active:
        share = cumulative_share(f, tn)
        print(f"  {f:12}{tn:>7}" +
              "".join(f"{float(share[k]):>8.2f}" for k in range(2, 11)))

    print(f"\n  Level by which half the exposure has accrued: "
          f"{sorted({r['level_50pc'] for r in rows})}")
    print(f"  Level by which ninety per cent has accrued:    "
          f"{sorted({r['level_90pc'] for r in rows})}")

    shifts = [r["shift"] for r in rows]
    print(f"\n  Centroid shift is positive at {sum(s > 0 for s in shifts)} of "
          f"{len(shifts)} locations, range {min(shifts):.2f} to {max(shifts):.2f}")
    print(f"  MLR holds at {sum(r['mlr_holds'] for r in rows)} of {len(rows)}")

    P.write_csv(OUT / "concentration.csv", rows)
    print(f"\n  written  outputs/concentration.csv\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
