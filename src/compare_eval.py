"""
Campaign 7 (Exp. 6): SR micro-loop avoidance, the proposed algorithm and
RFC 8333 against controls on the testbed (study/protocol.md, Section 8.1).

Loop times come from the route events with every helper's stamps applied,
as in campaign 6 (hold_eval.wrap_episode). A pair a -> b loops from when a
starts sending to b natively to when b stops sending back to a:
max(leave_b - reach_a, 0).

  controls   leave and reach are the routers' installations
  RFC 8333   the PLR reaches its new next hop when the hold's rule comes out
             (hold_eval.episode)
  proposed   the hold, plus the wrap at the remote pair's upstream router
             (hold_eval.wrap_episode)
  SR         every mover leaves its old next hop when its temporary path
             goes in (its copy of the old route held it there until then)
             and reaches its new one natively when the path comes out

    python src/compare_eval.py --record    write outputs/addendum_record.txt (before the run)
    python src/compare_eval.py --process   the captures -> compare_events.csv, compare_timers.csv
    python src/compare_eval.py             S1-S5 and the descriptive measures;
                                           outputs/compare_results.csv, compare_report.txt

The stream's receiver log, capture/compare/<failure>/<trial>.stream: a
"#!" line holding sent=<N>, then one line per packet received, in arrival
order: "<seq> <send_us> <recv_us>".
"""

from __future__ import annotations

import hashlib
import io
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy import stats

import calibrate as C
import hold_eval as HE
import paths
import provenance as P
import race as RC
import srpaths as S

OUT = paths.OUT
CAPTURE = paths.CAPTURE / "compare"
SESSION = "compare"
LATE_MAX_MS = HE.LATE_MAX_MS        # 3.0
EARLY_MAX_MS = HE.EARLY_MAX_MS      # 0.2
BOUND = 0.05                        # S1, S2
S3_LOWER = 0.25
S4_CUT = 0.95
S5_SHARE = 0.90
BOOT = 4000
# protocol 8.5 (8 Nov 2026): campaign 7 runs without the stream, so a missing
# receiver log no longer excludes an episode and S4 is not measured
STREAM_REQUIRED = False
# Session 1's log was overwritten by session 2's (both started at position 1 of
# episodes-compare.csv); analysis/exp6/rebuild_session1.py rebuilt it from the
# session's terminal output, the seeded order and the captures.
LOGS = ("episodes-compare-session1.csv", "episodes-compare.csv")


def load(outputs: Path = OUT):
    """Both sessions' episodes, with their log rows keyed (failure, trial)."""
    ss = tuple((f"{SESSION}-{k}", 1, name, f"{SESSION}_events.csv", f"{SESSION}_events_segments.csv",
                f"{SESSION}_timers.csv") for k, name in enumerate(LOGS, start=1) if (outputs / name).exists())
    eps = [HE.E.Episode(**vars(e)) for e in C.load(outputs, ss)]
    log = {}
    for sess in ss:
        _, rows = P.read_csv(outputs / sess[2])
        for r in rows:
            log[(r["failure"], int(r["trial"]))] = dict(r, session=sess[0])
    return eps, log, [sess[2] for sess in ss]
WINDOW_MS = 6000.0                  # campaign.CONVERGE_S: the helpers are cleaned up after it


# --- the record, written before the run ----------------------------------------

def git(*args) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=C.ROOT)
    return r.stdout.strip() if r.returncode == 0 else f"(git {' '.join(args)} failed)"


def record_text(G) -> str:
    from config import rng_for
    import campaign as CA
    proto = paths.DATA / "protocol.md"
    sha = hashlib.sha256(proto.read_bytes()).hexdigest() if proto.exists() else "(study/protocol.md missing)"
    items = S.plan(rng_for(CA.order_stream("compare")))
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("Campaign 7 (Exp. 6), written before its first episode (study/protocol.md, Section 8.1)\n")
        print(f"protocol sha256  {sha}")
        print(f"code commit      {git('rev-parse', 'HEAD')}")
        dirty = git("status", "--porcelain", "--", "src", "spec", "testbed")
        print(f"uncommitted      {'none' if not dirty else dirty.replace(chr(10), '; ')}")
        print(f"timer            {S.ETA_MS} ms in every arm")
        print(f"order stream     {CA.order_stream('compare')}\n")
        print("design (episodes)")
        for f, arms in S.DESIGN.items():
            print(f"  {f:10} " + ", ".join(f"{a} {n}" for a, n in arms.items()))
        print("\nSR avoidance's helpers")
        for f in S.DESIGN:
            for t in S.targets(f, G):
                print(f"  {f:10} {t['node']:5} {t['mode']:5} segs {' '.join(t['nodes']):10} "
                      f"{len(t['sids'])} SID, {S.header_bytes(len(t['sids']))} B")
        for name, keep in (("session 1", lambda f: f == "DNVR-KSCY"),
                           ("session 2", lambda f: f != "DNVR-KSCY")):
            sel = [(f, t, a) for f, t, a in items if keep(f)]
            print(f"\n{name}: {len(sel)} episodes, in order (position failure#trial arm)")
            for k, (f, t, a) in enumerate(sel, start=1):
                print(f"  {k:3d} {f}#{t:03d} {a}")
    return buf.getvalue()


# --- one episode per arm ----------------------------------------------------------

def thetas(e) -> dict | None:
    w = C.walk_for(e.failure)
    th = {v: C._ms(e.rows[v].get(f"install_{w.dst}_us")) if v in e.rows else None for v in w.movers}
    return None if any(x is None for x in th.values()) else th


def pair_loops(failure: str, leave: dict, reach: dict) -> dict:
    x = {"local": 0.0, "remote": 0.0}
    for a, b, kind in RC.pairs(failure):
        x[kind] += max(leave[b] - reach[a], 0.0)
    return dict(x, any=x["local"] + x["remote"])


def sr_episode(e, log_row: dict, stamps: dict) -> dict | None:
    """The episode's loop time with every temporary path's stamps applied,
    and whether every locator path ran to time. A mover with no stamp for
    the locator stays on its copy of the old route until the episode ends,
    so a missing 'wrap' counts as leaving at the end of the window, and a
    missing 'del' as reaching the new next hop natively only then."""
    f = e.failure
    th = thetas(e)
    if th is None:
        return None
    eta = float(log_row.get("eta_ms") or 0)
    leave, reach = dict(th), dict(th)
    out = {"failure": f, "trial": e.trial, "valid": True, "lag_max_ms": "", "out_max_ms": "",
           "out_min_ms": "", "extra_ms": "", "valid1": True}
    lags, outs, extra = [], [], []
    for v in th:
        d = stamps.get(v, {})
        t0 = int(e.rows[v]["t0_epoch_us"])
        rel = lambda us: None if us is None else (us - t0) / 1000
        put, dl = rel(d.get("wrap")), rel(d.get("del"))
        # a helper that never acted keeps its router on the copy (or on the
        # temporary path) until it is cleaned up at the end of the window
        leave[v] = max(th[v], put) if put is not None else max(th[v], WINDOW_MS)
        reach[v] = max(th[v], dl) if dl is not None else max(th[v], WINDOW_MS)
        ok = put is not None and dl is not None
        if ok:
            lags.append(put - th[v])
            outs.append(dl - th[v] - eta)
            extra.append(dl - th[v])
            ok = put - th[v] <= LATE_MAX_MS and -EARLY_MAX_MS <= dl - th[v] - eta <= LATE_MAX_MS
        out["valid"] &= ok
        # the loopback's paths, reported without a criterion
        put1, dl1 = rel(d.get("wrap1")), rel(d.get("del1"))
        out["valid1"] &= (put1 is not None and dl1 is not None and put1 - th[v] <= LATE_MAX_MS
                          and -EARLY_MAX_MS <= dl1 - th[v] - eta <= LATE_MAX_MS)
    if lags:
        out.update(lag_max_ms=max(lags), out_max_ms=max(outs), out_min_ms=min(outs), extra_ms=max(extra))
    out.update(pair_loops(f, leave, reach))
    return out


def arm_episode(arm: str, e, log_row: dict) -> dict | None:
    if arm == "sr":
        path = CAPTURE / e.failure / f"{e.trial:03d}.sr"
        stamps = S.parse(path.read_text()) if path.exists() else {}
        return sr_episode(e, log_row, stamps)
    if arm == "proposed":
        r = HE.wrap_episode(e, log_row)
        if r is not None:
            r["extra_ms"] = max((x for x in (r["hold_ms"], r["wrap_ms"]) if x != ""), default="")
        return r
    if arm == "rfc8333":
        r = HE.episode(e, log_row)
        if r is not None:
            r["extra_ms"] = r["hold_ms"]
        return r
    th = thetas(e)
    if th is None:
        return None
    return dict(pair_loops(e.failure, th, th), failure=e.failure, trial=e.trial, valid=True, extra_ms=0.0)


# --- the stream ---------------------------------------------------------------------

def stream(path: Path) -> dict | None:
    """Loss, duplicates, reordering and one-way delay from a receiver log;
    None when the log is missing or carries no sent count (cut short)."""
    if not path.exists():
        return None
    sent, recs = None, []
    for line in path.read_text().splitlines():
        if line.startswith("#!"):
            m = re.search(r"\bsent=(\d+)", line)
            if m:
                sent = int(m.group(1))
            continue
        parts = line.split()
        if len(parts) >= 3 and all(p.lstrip("-").isdigit() for p in parts[:3]):
            recs.append(tuple(int(p) for p in parts[:3]))
    if sent is None:
        return None
    seen, dup, reord, top, delay = set(), 0, 0, -1, []
    for seq, snd, rcv in recs:
        if seq in seen:
            dup += 1
            continue
        seen.add(seq)
        if seq < top:
            reord += 1
        top = max(top, seq)
        delay.append((rcv - snd) / 1000)
    return {"sent": sent, "received": len(seen), "lost": sent - len(seen), "dup": dup,
            "reordered": reord, "delay_med_ms": float(np.median(delay)) if delay else "",
            "delay_max_ms": max(delay) if delay else ""}


# --- the criteria -----------------------------------------------------------------------

def upper95(k: int, n: int) -> float:
    return HE.upper95(k, n)


def interval95(k: int, n: int) -> tuple[float, float]:
    """Two-sided 95% Clopper-Pearson interval on a probability."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def session_of(failure: str) -> int:
    return 1 if failure == "DNVR-KSCY" else 2


def evaluate(rows: list[dict], rng) -> tuple[str, list[dict]]:
    """rows: one per kept episode with a stream log, with "arm", the loop
    times, "valid" and the stream measures. Returns the report and its table."""
    by = {a: [r for r in rows if r["arm"] == a] for a in S.ARMS}
    out, buf = [], io.StringIO()
    with redirect_stdout(buf):
        print("  mean loop time per episode, ms (95%), and episodes with a loop")
        for a in S.ARMS:
            for f in S.DESIGN:
                rs = [r for r in by[a] if r["failure"] == f]
                if not rs:
                    continue
                sm = HE.summary(rs, rng)
                k = sum(r["any"] > 0 for r in rs)
                loss = [r["lost"] for r in rs if r["lost"] is not None] or [float("nan")]
                row = {"arm": a, "failure": f, **sm, "looped": k, "upper95": upper95(k, len(rs)),
                       "loss_mean": float(np.mean(loss)), "valid": sum(bool(r["valid"]) for r in rs)}
                out.append(row)
                print(f"  {a:9} {f:10} n={len(rs):3d}  {sm['any_ms']:.3f} ({sm['any_lo']:.3f}-{sm['any_hi']:.3f})"
                      f"  local {sm['local_looped']}, remote {sm['remote_looped']}, any {k};"
                      + (f"  stream loss {np.mean(loss):.1f} packets" if not np.isnan(loss).all() else ""))
        print()
        sr = by["sr"]
        if sr:
            k = sum(r["any"] > 0 for r in sr)
            u = upper95(k, len(sr))
            print(f"  S1: SR avoidance, {k} of {len(sr)} episodes with a loop; upper bound {u:.1%} -> "
                  f"{'met' if u < BOUND else 'not met'}")
        pr = [r for r in by["proposed"] if r["failure"] == "DNVR-KSCY"]
        if pr:
            k = sum(r["any"] > 0 for r in pr)
            u = upper95(k, len(pr))
            print(f"  S2: proposed at DNVR-KSCY, {k} of {len(pr)} with a loop; upper bound {u:.1%} -> "
                  f"{'met' if u < BOUND else 'not met'}")
        rf = [r for r in by["rfc8333"] if r["failure"] == "DNVR-KSCY"]
        if rf:
            k = sum(r["remote"] > 0 for r in rf)
            lo, hi = interval95(k, len(rf))
            print(f"  S3: RFC 8333 alone at DNVR-KSCY, remote pair looped in {k} of {len(rf)} "
                  f"({k / len(rf):.0%}, 95% {lo:.0%}-{hi:.0%}) -> {'met' if lo > S3_LOWER else 'not met'}")
        cuts = []
        for a in ("sr", "proposed"):
            for s in (1, 2):
                arm = [r["lost"] for r in by[a] if session_of(r["failure"]) == s and r["lost"] is not None]
                ctl = [r["lost"] for r in by["controls"] if session_of(r["failure"]) == s and r["lost"] is not None]
                if not arm or not ctl:
                    continue
                if np.mean(ctl) == 0:
                    print(f"  S4: {a}, session {s}: the controls lost nothing, so no cut can be computed")
                    cuts.append(False)
                    continue
                point, lo, hi = HE.reduction(arm, ctl, rng)
                cuts.append(point >= S4_CUT)
                print(f"  S4: {a}, session {s}: loss {np.mean(arm):.2f} against {np.mean(ctl):.2f} packets, "
                      f"down {point:.1%} (95% {lo:.1%}-{hi:.1%})")
        if cuts:
            print(f"  S4 -> {'met' if all(cuts) else 'not met'}")
        elif not any(r["lost"] is not None for r in rows):
            print("  S4: not measured (no receiver logs; withdrawn by protocol 8.5)")
        if sr:
            v = sum(bool(r["valid"]) for r in sr)
            v1 = sum(bool(r["valid1"]) for r in sr)
            print(f"  S5: {v} of {len(sr)} SR episodes with every locator path to time ({v / len(sr):.0%}) -> "
                  f"{'met' if v >= S5_SHARE * len(sr) else 'not met'}; loopback paths to time in {v1}")
        print("\n  reported without a criterion")
        for a in S.ARMS:
            rs = by[a]
            if not rs:
                continue
            ex = [r["extra_ms"] for r in rs if r.get("extra_ms") not in ("", None)]
            dl = [r["delay_max_ms"] for r in rs if r.get("delay_max_ms") not in ("", None)]
            st = [r for r in rs if r["lost"] is not None]
            print(f"  {a:9} extra time before the final route, median {np.median(ex) if ex else float('nan'):.2f} ms"
                  + (f"; stream: lost {sum(r['lost'] for r in st)}, reordered {sum(r['reordered'] for r in st)},"
                     f" duplicated {sum(r['dup'] for r in st)}, worst delay "
                     f"{max(dl) if dl else float('nan'):.2f} ms" if st else ""))
        lag = [r["lag_max_ms"] for r in sr if r["lag_max_ms"] != ""]
        if lag:
            print(f"  SR helpers: latest path in after its router's installation, median {np.median(lag):.2f} ms, "
                  f"max {max(lag):.2f}; out minus eta {min(r['out_min_ms'] for r in sr if r['out_min_ms'] != ''):.2f}"
                  f" to {max(r['out_max_ms'] for r in sr if r['out_max_ms'] != ''):.2f} ms")
        print("\n  SR avoidance's helpers per failure (routers acting, SIDs per packet, header bytes)")
        import topology as T
        G = T.load_graph()
        for f in S.DESIGN:
            ts = S.targets(f, G)
            print(f"  {f:10} {len(ts)} routers, {2 * len(ts)} temporary paths: "
                  + ", ".join(f"{t['node']} {len(t['sids'])} SID {S.header_bytes(len(t['sids']))} B" for t in ts))
    return buf.getvalue(), out


def report(outputs: Path = OUT) -> tuple[str, list[dict]]:
    eps, log, logs = load(outputs)
    kept = C.subsets(eps)["kept"]
    rows, no_stream, no_events = [], 0, 0
    for e in kept:
        lr = log[(e.failure, e.trial)]
        arm = lr.get("arm")
        r = arm_episode(arm, e, lr)
        if r is None:
            no_events += 1
            continue
        st = stream(CAPTURE / e.failure / f"{e.trial:03d}.stream")
        if st is None:
            no_stream += 1
            if STREAM_REQUIRED:
                continue
            st = {"sent": "", "received": "", "lost": None, "dup": None, "reordered": None,
                  "delay_med_ms": "", "delay_max_ms": ""}
        rows.append({**r, **st, "arm": arm, "failure": e.failure, "trial": e.trial,
                     "session": lr.get("session", "")})
    rng = np.random.default_rng(C.SEED)
    text, out = evaluate(rows, rng)
    head = (f"Episode logs: {', '.join(logs)}\n"
            f"Campaign 7 (Exp. 6): {len(eps)} episodes, {len(kept)} kept; {no_events} without every mover's "
            f"installation, {no_stream} without a whole receiver log"
            f"{'' if STREAM_REQUIRED else ' (not an exclusion, protocol 8.5)'}; {len(rows)} evaluated\n\n")
    return head + text, out, rows


def process() -> int:
    caps = sorted(str(p) for p in CAPTURE.glob("*") if p.is_dir())
    if not caps:
        print(f"no captures under {CAPTURE}")
        return 2
    src = Path(__file__).resolve().parent
    logs = sorted(OUT.glob("episodes-compare*.csv"))
    for cmd in ([sys.executable, str(src / "episode_events.py"), *caps,
                 "--csv", str(OUT / f"{SESSION}_events.csv"), "--brief"],
                [sys.executable, str(src / "timer_check.py"), *caps,
                 *(["--log", str(logs[0])] if logs else []), "--csv", str(OUT / f"{SESSION}_timers.csv")]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        print("\n".join(r.stdout.strip().splitlines()[-2:]))
        if r.returncode not in (0, 1):
            print(r.stderr[-2000:])
            return r.returncode
    return 0


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", action="store_true", help="write the record before the run")
    ap.add_argument("--force", action="store_true", help="--record: replace an existing record")
    ap.add_argument("--process", action="store_true", help="turn the captures into events and timers")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    rec = OUT / "addendum_record.txt"
    if a.record:
        import topology as T
        if rec.exists() and not a.force:
            print(f"{rec} exists; the record is written once, before the run (--force to replace)")
            return 2
        text = record_text(T.load_graph())
        print(text, end="")
        if not a.no_write:
            P.write_text(rec, text, comment="#")
            print(f"\n  written  {rec}")
        return 0
    if a.process:
        return process()
    if not rec.exists():
        print(f"{rec} is missing: the record must be written before the run")
        return 2
    text, rows, per_episode = report(OUT)
    print(text, end="")
    if not a.no_write and rows:
        P.write_csv(OUT / "compare_results.csv", rows)
        keys = list(dict.fromkeys(k for r in per_episode for k in r))
        P.write_csv(OUT / "compare_episodes.csv", per_episode, fieldnames=keys)
        P.write_text(OUT / "compare_report.txt", text, comment="#")
        print("\n  written  outputs/compare_results.csv, compare_episodes.csv, compare_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
