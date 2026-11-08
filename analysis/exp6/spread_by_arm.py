"""
Campaign 7, exploratory (not a criterion; added 8 Nov 2026 after S1 was
seen): does running SR avoidance's helpers widen the installation spread the
helpers must cover?

For every kept episode and every loop pair (u, v) of the moved chain
segment's destination, the gap theta_v - theta_u between the two routers'
installations, by arm and failure, beside the stall watch's longest wait.
A gap over eta is what lets a pair loop when every helper is on time.

    python analysis/exp6/spread_by_arm.py     -> study/outputs/compare_spread.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

import calibrate as C  # noqa: E402
import compare_eval as CE  # noqa: E402
import provenance as P  # noqa: E402
import race as RC  # noqa: E402
import srpaths as S  # noqa: E402


def main() -> int:
    eps, log, _ = CE.load(CE.OUT)
    gaps, stall = {}, {}
    for e in C.subsets(eps)["kept"]:
        r = log[(e.failure, e.trial)]
        stall.setdefault(r["arm"], []).append(float(r["stall_ms"]))
        th = CE.thetas(e)
        if th is None:
            continue
        for a, b, _ in RC.pairs(e.failure):
            gaps.setdefault((r["arm"], e.failure), []).append(th[b] - th[a])
    rows = []
    for (arm, f), g in sorted(gaps.items()):
        g = np.array(g)
        s = np.array([float(log[(e.failure, e.trial)]["stall_ms"]) for e in C.subsets(eps)["kept"]
                      if e.failure == f and log[(e.failure, e.trial)]["arm"] == arm])
        rows.append({"arm": arm, "failure": f, "pairs": len(g), "gap_median_ms": float(np.median(g)),
                     "gap_p95_ms": float(np.percentile(g, 95)), "gap_max_ms": float(g.max()),
                     "gaps_over_eta": int((g > S.ETA_MS).sum()), "episodes": len(s),
                     "stall_median_ms": float(np.median(s)), "stall_p90_ms": float(np.percentile(s, 90)),
                     "stall_max_ms": float(s.max())})
        print(f"  {arm:9} {f:10} pairs {len(g):3d}  gap median {np.median(g):5.2f}  95th "
              f"{np.percentile(g, 95):5.2f}  max {g.max():5.2f} ms  over {S.ETA_MS}: {(g > S.ETA_MS).sum()}")
    for arm, s in sorted(stall.items()):
        s = np.array(s)
        print(f"  {arm:9} stall median {np.median(s):.1f} ms  90th {np.percentile(s, 90):.1f}  max {s.max():.1f}")
    sr = [g for (arm, _), gs in gaps.items() if arm == "sr" for g in gs]
    other = [g for (arm, _), gs in gaps.items() if arm != "sr" for g in gs]
    k_sr, k_o = sum(g > S.ETA_MS for g in sr), sum(g > S.ETA_MS for g in other)
    p = fisher_exact([[k_sr, len(sr) - k_sr], [k_o, len(other) - k_o]], alternative="greater").pvalue
    print(f"\n  gaps over eta: SR {k_sr} of {len(sr)} pairs, other arms {k_o} of {len(other)}; "
          f"Fisher's exact test, one-sided, p = {p:.3f}")
    P.write_csv(CE.OUT / "compare_spread.csv", rows)
    print(f"  written  {CE.OUT / 'compare_spread.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
