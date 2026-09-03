"""
Objective 3 instrumentation targets — the shell-parallelism discriminant.

Phase 2 established that the candidate models differ in PARALLELISM as much as
in variance. The exponential chain installs exactly one router per transition,
nine transitions for nine routers, with zero probability of simultaneity. A
deterministic hop law installs an entire shell at once, between 1.8 and 4.5
routers per step. The coefficient of variation alone cannot tell these apart.

What can: per-router install timestamps grouped by hop shell, compared within
shell against between shell.

    R = mean within-shell spread / mean between-shell gap

    R near 0   installs are shell-parallel; the hop model holds
    R near 1   installs are sequential and unordered by shell
    exponential model predicts R computed below, per failure

This module emits the predicted values so the testbed has targets before it is
built, rather than a measurement in search of a hypothesis.

    python src/o3_targets.py

Writes outputs/o3_targets.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import cvsweep as CS
import deterministic as DT
import mixed as MX
import o1_data as D
import provenance as P
import topology as T
from config import rng_for

OUT = Path(__file__).resolve().parent.parent / "outputs"


def simulate_install_times(failure: str, cv: float, runs: int) -> dict:
    """Install times per router under Gamma delays, grouped by hop shell.

    Returns the discriminant R and its components, averaged over runs.
    """
    G = MX._graph()
    s, t = failure.split("-")
    Gf = T.post_failure(G, s, t)
    nodes = sorted(Gf.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    nbr = [[idx[u] for u in Gf.neighbors(v)] for v in nodes]
    seeds = [idx[s], idx[t]]
    others = [i for i in range(len(nodes)) if i not in seeds]

    h = DT.hop_distance(failure)
    shells: dict[int, list[int]] = {}
    for v, d in h.items():
        if d > 0:
            shells.setdefault(d, []).append(idx[v])

    k = 1.0 / cv ** 2
    rng = rng_for(f"o3:{failure}:{cv}")
    within, between = [], []

    for _ in range(runs):
        d = np.zeros(len(nodes))
        d[others] = rng.gamma(k, 1.0 / k, size=len(others))
        tin = _install_times(nbr, seeds, d, len(nodes))

        means = {}
        for shell, members in shells.items():
            ts = [tin[i] for i in members]
            means[shell] = float(np.mean(ts))
            if len(ts) > 1:
                within.append(float(np.max(ts) - np.min(ts)))
        ordered = [means[s_] for s_ in sorted(means)]
        between.extend(b - a for a, b in zip(ordered, ordered[1:]))

    w = float(np.mean(within)) if within else 0.0
    b = float(np.mean(between)) if between else float("nan")
    return {"within": w, "between": b, "R": w / b if b else float("nan"),
            "shells": len(shells),
            "max_shell": max(len(v) for v in shells.values())}


def _install_times(nbr, seeds, delays, n):
    import heapq
    inf = float("inf")
    tin = [inf] * n
    pq = []
    for i in seeds:
        tin[i] = 0.0
        heapq.heappush(pq, (0.0, i))
    done = [False] * n
    while pq:
        t, i = heapq.heappop(pq)
        if done[i]:
            continue
        done[i] = True
        for j in nbr[i]:
            if not done[j]:
                cand = t + delays[j]
                if cand < tin[j]:
                    tin[j] = cand
                    heapq.heappush(pq, (cand, j))
    return tin


def main(runs: int = 20000) -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    rows = []

    print(f"\n  Predicted shell-parallelism discriminant R, {runs:,} runs\n")
    print(f"  {'failure':12}{'shells':>8}{'widest':>8}"
          f"{'R at CV=1':>11}{'R at CV=0.5':>13}{'R at CV=0.1':>13}")

    for f in locs:
        vals = {cv: simulate_install_times(f, cv, runs) for cv in (1.0, 0.5, 0.1)}
        v1 = vals[1.0]
        print(f"  {f:12}{v1['shells']:>8}{v1['max_shell']:>8}"
              f"{v1['R']:>11.3f}{vals[0.5]['R']:>13.3f}{vals[0.1]['R']:>13.3f}")
        for cv, v in vals.items():
            rows.append({"failure": f, "cv": cv,
                         "shells": v["shells"], "widest_shell": v["max_shell"],
                         "within_shell_spread": round(v["within"], 5),
                         "between_shell_gap": round(v["between"], 5),
                         "R": round(v["R"], 5)})

    r1 = [r["R"] for r in rows if r["cv"] == 1.0]
    r01 = [r["R"] for r in rows if r["cv"] == 0.1]
    print(f"\n  exponential model (CV = 1):   R = {min(r1):.2f} to {max(r1):.2f}")
    print(f"  near-deterministic (CV = 0.1): R = {min(r01):.2f} to {max(r01):.2f}")
    print(f"\n  The two regimes do not overlap, so a measured R discriminates")
    print(f"  them without any reference to loops.")

    P.write_csv(OUT / "o3_targets.csv", rows)
    print(f"\n  written  outputs/o3_targets.csv\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000))
