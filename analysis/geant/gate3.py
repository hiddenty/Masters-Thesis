"""
Gate 3 (study/protocol.md, Section 8.3): the generator on Abilene, before any
GEANT load result.

200 gamma-law episodes per failure of Analysis L, through Analysis L's model
at its arms, matrices and load levels, with the 50 ms buffer and 400-byte
packets; the exponential law beside them. The gate passes if

  - in at least 90% of the cells (failure, arm, matrix and load level) the
    generated mean stream loss per episode lies inside the trace-driven 95%
    bootstrap interval (study/outputs/load_runs.csv.gz), and
  - the median generated installation at the PLR lies within the measured
    117.6 to 118.7 ms after detection.

The generated-minus-trace difference per arm and load becomes GEANT's error
band (gate3_cells.csv).

    python analysis/geant/gate3.py [--jobs 2]
"""

from __future__ import annotations

import csv
import gzip
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "analysis" / "load"))

import numpy as np  # noqa: E402

import generator as GN  # noqa: E402
import routing as RT  # noqa: E402
import run as RN  # noqa: E402

BUFFER_MS, SIZE = 50.0, 400
PLR_LO, PLR_HI = 117.6, 118.7
SHARE = 0.90
BOOT = 4000


def stream_loss(r: dict) -> float:
    return float(r["st_lost_loop_pk"]) + float(r["st_lost_cong_pk"]) + float(r["st_lost_instant_pk"])


def trace_cells() -> dict:
    out = defaultdict(list)
    with gzip.open(RN.OUT / "load_runs.csv.gz", "rt") as fh:
        for r in csv.DictReader(l for l in fh if not l.startswith("#")):
            if float(r["buffer_ms"]) == BUFFER_MS and int(r["size_B"]) == SIZE:
                out[(r["failure"], r["arm"], float(r["timer_ms"]), r["matrix"], r["level"])].append(stream_loss(r))
    return out


def work(args):
    ep, arm, timer = args
    RN._struct_cache.clear()
    iv = RN.intervals(ep, arm, timer)
    rows = []
    for mx in RN.MATRICES:
        for name, lv in RN.LEVELS:
            r = RN.one(ep, arm, timer, mx, name, lv, BUFFER_MS, SIZE, iv)
            rows.append(((ep["failure"], arm, timer, mx, name), ep["generated"], stream_loss(r)))
    return rows


def pairs(n: int = 200) -> list[dict]:
    """The diagnostic: mean loop time per pair of the moved chain segment's
    destination under controls, max(theta_v - theta_u, 0), trace against
    generated, and each end of the failed link's detection."""
    import race as RC
    import calibrate as C
    net = RT.abilene()
    eps = RN.episodes()
    out = []
    for f in RN.FAILURES:
        w = C.walk_for(f)
        gen = {law: GN.generate(net, f, law, n) for law in ("gamma", "exp")}
        tr = [e for e in eps if e["failure"] == f]
        lt = lambda e, u, v: max(e["theta"][(v, w.dst)] - e["theta"][(u, w.dst)], 0.0)
        for u, v, kind in RC.pairs(f):
            row = {"failure": f, "pair": f"{u}->{v}", "kind": kind,
                   "trace_ms": float(np.mean([lt(e, u, v) for e in tr]))}
            for law, g in gen.items():
                row[f"{law}_ms"] = float(np.mean([lt(e, u, v) for e in g]))
            out.append(row)
        s, t = f.split("-")
        for end in (s, t):
            row = {"failure": f, "pair": f"detection at {end}", "kind": "",
                   "trace_ms": float(np.mean([e["det"][end] for e in tr]))}
            for law, g in gen.items():
                row[f"{law}_ms"] = float(np.mean([e["det"][end] for e in g]))
            out.append(row)
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--pairs", action="store_true", help="only the per-pair diagnostic")
    a = ap.parse_args(argv)
    if a.pairs:
        import provenance as P
        rows = pairs(a.n)
        for r in rows:
            print(f"  {r['failure']:10} {r['pair']:18} {r['kind']:6} trace {r['trace_ms']:6.3f}  "
                  f"gamma {r['gamma_ms']:6.3f}  exp {r['exp_ms']:6.3f} ms")
        P.write_csv(RN.OUT / "gate3_pairs.csv", rows)
        print(f"  written  {RN.OUT / 'gate3_pairs.csv'}")
        return 0
    net = RT.abilene()
    gen = {law: {f: GN.generate(net, f, law, a.n) for f in RN.FAILURES} for law in ("gamma", "exp")}
    trace = trace_cells()
    eps = RN.episodes()
    # the PLR's installation after its detection, at the PLR of the moved chain segment
    import calibrate as C
    plr_gen = {law: [] for law in gen}
    plr_trace = []
    for f in RN.FAILURES:
        w = C.walk_for(f)
        plr = sorted(w.plrs)[0]
        for law in gen:
            plr_gen[law] += [e["theta"][(plr, w.dst)] - e["det"][plr] for e in gen[law][f]]
        plr_trace += [e["theta"][(plr, w.dst)] - e["det"][plr] for e in eps if e["failure"] == f]
    tasks = [(ep, arm, timer) for law in gen for f in RN.FAILURES for ep in gen[law][f] for arm, timer in RT.ARMS]
    got = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(a.jobs) as pool:
        for rows in pool.map(work, tasks, chunksize=8):
            for cell, law, x in rows:
                got[law][cell].append(x)
    rng = np.random.default_rng(20261107)
    out, inside = [], {law: 0 for law in gen}
    for cell, xs in sorted(trace.items()):
        x = np.asarray(xs)
        lo, hi = np.percentile(rng.choice(x, (BOOT, len(x))).mean(axis=1), [2.5, 97.5])
        row = dict(zip(("failure", "arm", "timer_ms", "matrix", "level"), cell))
        row.update(trace_episodes=len(x), trace_mean=x.mean(), trace_lo=lo, trace_hi=hi)
        for law in gen:
            g = np.asarray(got[law][cell])
            m = g.mean()
            ok = lo - 1e-9 <= m <= hi + 1e-9
            inside[law] += ok
            row.update({f"{law}_mean": m, f"{law}_inside": int(ok), f"{law}_minus_trace": m - x.mean()})
        out.append(row)
    n = len(out)
    med = {law: float(np.median(v)) for law, v in plr_gen.items()}
    import provenance as P
    P.write_csv(RN.OUT / "gate3_cells.csv", out)
    print(f"  cells: {n} (failure x arm x matrix x level), buffer {BUFFER_MS:g} ms, {SIZE}-byte packets")
    for law in gen:
        print(f"  {law:5}: {inside[law]} of {n} cells inside the trace interval ({inside[law] / n:.1%}); "
              f"median PLR installation {med[law]:.2f} ms after detection")
    print(f"  trace: median PLR installation {np.median(plr_trace):.2f} ms after detection")
    ok = inside["gamma"] >= SHARE * n and PLR_LO <= med["gamma"] <= PLR_HI
    print(f"  Gate 3 -> {'pass' if ok else 'FAIL'}")
    bad = [r for r in out if not r["gamma_inside"]]
    by = defaultdict(int)
    for r in bad:
        by[(r["failure"], r["arm"], r["timer_ms"])] += 1
    for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:12]:
        print(f"      outside: {k[0]} {k[1]} {k[2]:g}: {v} cells")
    print(f"  written  {RN.OUT / 'gate3_cells.csv'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
