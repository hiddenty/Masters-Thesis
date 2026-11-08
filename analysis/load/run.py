"""
Analysis L (study/protocol.md, Section 8.2): every kept episode of campaign 3
at the five failures, through the fluid model (model.py) under each arm,
traffic matrix, load level, buffer and packet size.

    python analysis/load/run.py --gate2         G2a and G2b on every episode at zero load,
                                                and G2b on a sample under load
    python analysis/load/run.py                 every run -> study/outputs/load_runs.csv.gz,
                                                load_summary.csv, load_links.csv
    python analysis/load/run.py --failure DNVR-KSCY --episodes 5    a quick look

Inputs: study/outputs/timelines_installs.csv and timelines_receipts.csv
(export_timelines.py), episodes-evaluation*.csv (which episodes are kept),
analysis/load/inputs/tm_busiest.csv and tm_median.csv (select_matrices.py,
bit/s between routers).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

import model as M  # noqa: E402
import routing as RT  # noqa: E402

DATA = ROOT / ("study" if os.environ.get("THESIS_DATA") == "study" else "")
OUT = DATA / "outputs"
INPUTS = HERE / "inputs"
FAILURES = ("LOSA-SNVA", "DNVR-KSCY", "IPLS-KSCY", "CHIN-IPLS", "DNVR-SNVA")
STREAMS = {"LOSA-SNVA": ("LOSA", "SNVA"), "DNVR-KSCY": ("SNVA", "KSCY"),
           "IPLS-KSCY": ("KSCY", "CHIN"), "CHIN-IPLS": ("KSCY", "CHIN"),
           "DNVR-SNVA": ("SNVA", "KSCY")}       # calibrate.walk_for: the moved chain segment
MATRICES = ("busiest", "median")
LEVELS = (("unscaled", None), ("50", 0.50), ("80", 0.80), ("90", 0.90), ("95", 0.95),
          ("100", 1.00), ("105", 1.05))
BUFFERS_MS = (10.0, 50.0)
SIZES = (400, 1000)
TAIL_MS = 1000.0        # the window runs to 1 s after the last timer expires


def read_rows(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


# --- inputs ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def nodes() -> tuple:
    return tuple(sorted(RT.graph()))


@lru_cache(maxsize=None)
def flows(failure: str) -> tuple:
    """(src, dst) of every flow: the matrix's pairs, then the stream."""
    N = nodes()
    return tuple((s, d) for s in N for d in N if s != d) + (STREAMS[failure],)


@lru_cache(maxsize=None)
def matrix(name: str) -> np.ndarray:
    """Background rates, bytes/s, in flows() order (without the stream)."""
    rows = read_rows(INPUTS / f"tm_{name}.csv")
    tm = {r["origin"]: {k: float(v) for k, v in r.items() if k != "origin"} for r in rows}
    N = nodes()
    return np.array([tm[s][d] / 8 for s in N for d in N if s != d])


def kept_episodes() -> set:
    out = set()
    for p in sorted(OUT.glob("episodes-evaluation*.csv")):
        for r in read_rows(p):
            if r["status"] == "ok" and not r["flags"]:
                out.add((r["failure"], int(r["trial"])))
    return out


def episodes(failures=FAILURES, limit: int | None = None) -> list[dict]:
    """Each kept episode of campaign 3: every mover's installation of every
    destination (ms after the failure) and each endpoint's detection."""
    kept = kept_episodes()
    inst = defaultdict(dict)
    for r in read_rows(OUT / "timelines_installs.csv"):
        if r["phase"] == "evaluation" and r["status"] == "ok":
            inst[(r["failure"], int(r["trial"]))][(r["router"], r["dest"])] = int(r["install_us"]) / 1000
    det = defaultdict(dict)
    for r in read_rows(OUT / "timelines_receipts.csv"):
        if r["phase"] == "evaluation" and r["role"] == "endpoint" and r["detection_us"] != "":
            det[(r["failure"], int(r["trial"]))][r["router"]] = int(r["detection_us"]) / 1000
    out, missing = [], defaultdict(int)
    for f in failures:
        ctx = RT.context(f)
        need = {(v, d) for d, D in ctx.items() for v in D.movers}
        trials = sorted(t for g, t in kept if g == f)
        n = 0
        for t in trials:
            th = inst.get((f, t), {})
            if not need <= set(th) or set(f.split("-")) - set(det.get((f, t), {})):
                missing[f] += 1
                continue
            out.append({"failure": f, "trial": t, "theta": th, "det": det[(f, t)]})
            n += 1
            if limit and n >= limit:
                break
    for f, k in missing.items():
        print(f"  {f}: {k} kept episodes left out, an installation or a detection missing", file=sys.stderr)
    return out


# --- the intervals of one episode under one arm ----------------------------------------

_trace_cache: dict = {}
_struct_cache: dict = {}


def struct_for(failure: str, sig: tuple) -> M.Struct:
    """sig: per destination (sorted), the movers' states."""
    key = (failure, sig)
    S = _struct_cache.get(key)
    if S is not None:
        return S
    ctx = RT.context(failure)
    by_d = {d: dict(zip(ctx[d].movers, states)) for d, states in zip(sorted(ctx), sig)}
    traces = []
    for s, d in flows(failure):
        k = (failure, d, s, tuple(by_d[d].values()))
        tr = _trace_cache.get(k)
        if tr is None:
            tr = _trace_cache[k] = RT.trace(ctx[d], s, by_d[d])
        traces.append(tr)
    _, order, _ = RT.link_index()
    S = _struct_cache[key] = M.build(traces, len(order))
    return S


def uniform(failure: str, state: str) -> M.Struct:
    ctx = RT.context(failure)
    return struct_for(failure, tuple(tuple(state for _ in ctx[d].movers) for d in sorted(ctx)))


def intervals(ep: dict, arm: str, timer: float) -> tuple[list, float]:
    f = ep["failure"]
    ctx = RT.context(f)
    tls = {}
    for d, D in ctx.items():
        th = {v: ep["theta"][(v, d)] for v in D.movers}
        for v in D.movers:
            tls[(v, d)] = RT.tidy(RT.timeline(D, v, arm, timer, th, ep["det"]))
    times = sorted({t for tl in tls.values() for t, _ in tl} | {0.0})
    t_end = times[-1] + TAIL_MS
    edges = times + [t_end]
    out = []
    for a, b in zip(edges, edges[1:]):
        if b <= a:
            continue
        sig = tuple(tuple(RT.state_at(tls[(v, d)], a) for v in ctx[d].movers) for d in sorted(ctx))
        out.append((a / 1000, b / 1000, struct_for(f, sig)))
    return out, t_end / 1000


# --- the network ------------------------------------------------------------------------

@lru_cache(maxsize=None)
def capacity() -> np.ndarray:
    _, order, cap = RT.link_index()
    return np.array([cap[e] / 8 for e in order])           # bytes/s


def failed_links(failure: str) -> tuple:
    li, _, _ = RT.link_index()
    s, t = failure.split("-")
    return li[(s, t)], li[(t, s)]


@lru_cache(maxsize=None)
def busiest_use(failure: str, mx: str) -> tuple[float, int]:
    """The controls arm after convergence, unscaled: the highest link use and
    its link (background only, no encapsulation)."""
    S = uniform(failure, "post")
    r = np.append(matrix(mx), 0.0)
    fin = r[:, None] * np.where(S.valid, 1.0, 0.0)
    lin = np.bincount(S.P[S.valid], fin[S.valid], minlength=len(capacity()))
    u = lin / capacity()
    return float(u.max()), int(u.argmax())


def scale_for(failure: str, mx: str, level) -> float:
    return 1.0 if level is None else level / busiest_use(failure, mx)[0]


def sizes(failure: str, size: int) -> np.ndarray:
    return np.array([float(size)] * (len(flows(failure)) - 1) + [float(M.STREAM_BYTES)])


# --- one run ----------------------------------------------------------------------------------

def one(ep: dict, arm: str, timer: float, mx: str, level_name: str, level, buf_ms: float,
        size: int, iv=None) -> dict:
    f = ep["failure"]
    iv, t_end = iv or intervals(ep, arm, timer)
    scale = scale_for(f, mx, level) if mx else 0.0
    bg = matrix(mx or "median") * scale
    r = np.append(bg, M.STREAM_PPS * M.STREAM_BYTES)
    C = capacity()
    B = C * buf_ms / 1000
    res = M.run(iv, r, sizes(f, size), C, B, uniform(f, "pre"), failed_links(f), t_end)
    T = res["tally"]
    # the same window on the converged routing from the start: the congestion
    # the failure leaves for good, against which the transient's is measured
    ref = M.run([(0.0, t_end, uniform(f, "post"))], r, sizes(f, size), C, B, uniform(f, "pre"),
                failed_links(f), t_end)["tally"]
    st = len(r) - 1
    bgm = np.arange(len(r)) != st
    resid = (res["offered"] + res["initial"] - T.delivered - T.instant - T.loop - T.cong - res["queued"])
    tot = (res["offered"] + res["initial"]).sum()
    _, order, _ = RT.link_index()
    qdelay = T.peak / C * 1000
    share = np.where(T.sent > 0, T.encap / np.where(T.sent > 0, T.sent, 1), 0.0)
    pk = int(qdelay.argmax())
    sb = M.STREAM_BYTES
    return {
        "failure": f, "trial": ep["trial"], "arm": arm, "timer_ms": timer, "matrix": mx or "none",
        "level": level_name, "scale": round(scale, 6), "buffer_ms": buf_ms, "size_B": size,
        "window_ms": round(t_end * 1000, 3),
        "bg_offered_B": T_sum(res["offered"], bgm), "bg_delivered_B": T_sum(T.delivered, bgm),
        "bg_lost_instant_B": T_sum(T.instant, bgm), "bg_lost_loop_B": T_sum(T.loop, bgm),
        "bg_lost_cong_B": T_sum(T.cong, bgm), "bg_queued_end_B": T_sum(res["queued"], bgm),
        "bg_queued_start_B": T_sum(res["initial"], bgm),
        "bg_cong_ref_B": T_sum(ref.cong, bgm), "st_cong_ref_pk": ref.cong[st] / sb,
        "bg_cong_excess_B": T_sum(T.cong, bgm) - T_sum(ref.cong, bgm),
        "st_cong_excess_pk": (T.cong[st] - ref.cong[st]) / sb,
        "st_sent_pk": res["offered"][st] / sb, "st_lost_instant_pk": T.instant[st] / sb,
        "st_lost_loop_pk": T.loop[st] / sb, "st_lost_cong_pk": T.cong[st] / sb,
        "st_loop_ms": T.loop_s[st] * 1000,
        "peak_queue_ms": float(qdelay[pk]), "peak_queue_link": "%s>%s" % order[pk],
        "encap_share_max": float(share.max()),
        "encap_share_net": float(T.encap.sum() / T.sent.sum()) if T.sent.sum() else 0.0,
        "header_B": float(T.header.sum()), "sent_B": float(T.sent.sum()),
        "balance_rel": float(abs(resid.sum()) / tot) if tot else 0.0,
        "_qdelay": qdelay, "_share": share,
    }


def T_sum(x, mask) -> float:
    return float(x[mask].sum())


# --- the whole analysis -----------------------------------------------------------------------

def work(args):
    """Every run of one episode under one arm."""
    ep, arm, timer = args
    _struct_cache.clear()
    iv = intervals(ep, arm, timer)
    rows = []
    for mx in MATRICES:
        for name, lv in LEVELS:
            for buf in BUFFERS_MS:
                for size in SIZES:
                    rows.append(one(ep, arm, timer, mx, name, lv, buf, size, iv))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gate2", action="store_true")
    ap.add_argument("--failure", action="append")
    ap.add_argument("--episodes", type=int, help="at most this many episodes per failure")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    eps = episodes(tuple(a.failure) if a.failure else FAILURES, a.episodes)
    print(f"  {len(eps)} episodes: " + ", ".join(
        f"{f} {sum(e['failure'] == f for e in eps)}" for f in (a.failure or FAILURES)))
    if a.gate2:
        return gate2(eps)
    tasks = [(ep, arm, timer) for ep in eps for arm, timer in RT.ARMS]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, rs in enumerate(pool.map(work, tasks, chunksize=4), start=1):
            rows += rs
            if k % 200 == 0:
                print(f"    {k} of {len(tasks)} episode-arms, {time.time() - t0:.0f} s", flush=True)
    write(rows)
    print(f"  {len(rows)} runs in {time.time() - t0:.0f} s; worst byte balance {max(r['balance_rel'] for r in rows):.1e}")
    return 0


def gate2(eps) -> int:
    """G2a: at zero background load, the stream's loop loss equals 2000/s
    times its loop time from Lemma 3.1 (race.episode_exposure), within one
    packet, under controls. G2b: the byte balance in every run made here."""
    import calibrate as C
    import race as RC
    bad_a, bad_b, n_a, worst = [], [], 0, 0.0
    for ep in eps:
        f = ep["failure"]
        w = C.walk_for(f)
        th = {v: ep["theta"][(v, w.dst)] for v in w.movers}
        lemma = RC.episode_exposure(f, "none", 0, th)["any"] if RC.pairs(f) else 0.0
        for arm, timer in RT.ARMS:
            r = one(ep, arm, timer, None, "zero", None, 50.0, 400)
            worst = max(worst, r["balance_rel"])
            if r["balance_rel"] > 1e-9:
                bad_b.append((f, ep["trial"], arm, timer, "zero", r["balance_rel"]))
            if arm == "controls":
                n_a += 1
                want = M.STREAM_PPS * lemma / 1000
                if abs(r["st_lost_loop_pk"] - want) > 1.0:
                    bad_a.append((f, ep["trial"], r["st_lost_loop_pk"], want, r["st_loop_ms"], lemma))
    rng = np.random.default_rng(20261107)
    sample = [eps[i] for i in rng.choice(len(eps), min(20, len(eps)), replace=False)]
    for ep in sample:
        for arm, timer in RT.ARMS:
            for mx in MATRICES:
                for name, lv in (("unscaled", None), ("105", 1.05)):
                    r = one(ep, arm, timer, mx, name, lv, 10.0, 400)
                    worst = max(worst, r["balance_rel"])
                    if r["balance_rel"] > 1e-9:
                        bad_b.append((ep["failure"], ep["trial"], arm, timer, f"{mx} {name}", r["balance_rel"]))
    print(f"  G2a: {n_a - len(bad_a)} of {n_a} episodes within one packet -> {'pass' if not bad_a else 'FAIL'}")
    for b in bad_a[:10]:
        print(f"      {b[0]} #{b[1]}: model {b[2]:.2f} packets, Lemma 3.1 {b[3]:.2f} "
              f"(model loop {b[4]:.3f} ms, Lemma {b[5]:.3f} ms)")
    print(f"  G2b: worst byte balance {worst:.1e} of the bytes offered; {len(bad_b)} runs over 1e-9 -> "
          f"{'pass' if not bad_b else 'FAIL'}")
    for b in bad_b[:10]:
        print("      ", b)
    return 0 if not (bad_a or bad_b) else 1


def write(rows: list[dict]) -> None:
    import provenance as P
    OUT.mkdir(parents=True, exist_ok=True)
    keys = [k for k in rows[0] if not k.startswith("_")]
    with gzip.open(OUT / "load_runs.csv.gz", "wt", newline="") as fh:
        for k, v in P.stamp().items():
            fh.write(f"#!{k}={v}\n")
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    cell = defaultdict(list)
    for r in rows:
        cell[(r["failure"], r["arm"], r["timer_ms"], r["matrix"], r["level"], r["buffer_ms"], r["size_B"])].append(r)
    rng = np.random.default_rng(20261107)
    summ, links = [], []
    _, order, _ = RT.link_index()
    for key, rs in sorted(cell.items()):
        row = dict(zip(("failure", "arm", "timer_ms", "matrix", "level", "buffer_ms", "size_B"), key))
        row["episodes"] = len(rs)
        row["scale"] = rs[0]["scale"]
        for m in ("st_lost_loop_pk", "st_lost_cong_pk", "st_cong_excess_pk", "st_lost_instant_pk"):
            x = np.array([r[m] for r in rs])
            boots = rng.choice(x, (2000, len(x))).mean(axis=1)
            row[f"{m}_mean"] = x.mean()
            row[f"{m}_lo"], row[f"{m}_hi"] = np.percentile(boots, [2.5, 97.5])
        for m in ("bg_lost_loop_B", "bg_lost_cong_B", "bg_cong_excess_B", "bg_lost_instant_B", "bg_offered_B", "header_B",
                  "peak_queue_ms", "encap_share_max", "encap_share_net", "window_ms"):
            row[f"{m}_mean"] = float(np.mean([r[m] for r in rs]))
        row["bg_lost_share_mean"] = float(np.mean([(r["bg_lost_loop_B"] + r["bg_lost_cong_B"] + r["bg_lost_instant_B"])
                                                   / r["bg_offered_B"] if r["bg_offered_B"] else 0.0 for r in rs]))
        summ.append(row)
        q = np.mean([r["_qdelay"] for r in rs], axis=0)
        sh = np.mean([r["_share"] for r in rs], axis=0)
        for l, e in enumerate(order):
            links.append({**{k: row[k] for k in ("failure", "arm", "timer_ms", "matrix", "level", "buffer_ms", "size_B")},
                          "link": "%s>%s" % e, "peak_queue_ms_mean": q[l], "encap_share_mean": sh[l]})
    P.write_csv(OUT / "load_summary.csv", summ)
    P.write_csv(OUT / "load_links.csv", links)
    print(f"  written  {OUT / 'load_runs.csv.gz'}, load_summary.csv, load_links.csv")


if __name__ == "__main__":
    sys.exit(main())
