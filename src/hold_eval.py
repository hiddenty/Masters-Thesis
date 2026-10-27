"""
Objective 3's live run: RFC 8333's delay at the PLR on the testbed, against
the in-session controls at eta = 0 and the predictions recorded before the
run (outputs/hold_record.txt).

Each held episode's PLR switches to its new route when the hold's rule comes
out (src/hold.py), so its loop time is the race walked with the PLR's
installation of the protected route replaced by the later of that and the
rule's removal. An episode counts when the rule went in before the PLR
installed and came out between eta and eta + 3 ms after it (the removal is
stamped after `ip rule del` returns).

    python src/hold_eval.py --record   write outputs/hold_record.txt (before the run)
    python src/hold_eval.py            the comparison; outputs/hold_results.csv, hold_report.txt
    python src/hold_eval.py --session hold2 [--record]
                                       the second run, which also holds the loopback the
                                       probes use (src/hold.py), as a check on real packets
    python src/hold_eval.py --session hold2r [--record]
                                       the second run again, on a VM no slower than
                                       BENCH_MAX_MS (work plan D4, 27 October 2026)
    python src/hold_eval.py --session wrap [--record]
                                       the remote pair: the PLR's delay plus the wrap at the
                                       remote pair's upstream router (SNVA at DNVR-KSCY)
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy import stats

import calibrate as C
import evaluate as E
import hold as H
import objective2_two_set as O2
import provenance as P
import race as RC

OUT = C.OUT
COUNTS = {"LOSA-SNVA": 60, "IPLS-KSCY": 60, "CHIN-IPLS": 60, "DNVR-KSCY": 30}
COUNTS2 = {"LOSA-SNVA": 20, "IPLS-KSCY": 20, "CHIN-IPLS": 20}
CONTROLS2 = 10
BENCH_MAX_MS = 13.5     # the hold run 11.13 ms, the wrap run 11.59 ms; hold2, none to time, 15.49 ms
COUNTS_W = {"DNVR-KSCY": 30}
CONTROLS_W = 20


def sessions(name: str = "hold") -> tuple:
    return ((name, 1, f"episodes-{name}.csv", f"{name}_events.csv",
             f"{name}_events_segments.csv", f"{name}_timers.csv"),)
LOCAL_ONLY = ("LOSA-SNVA", "IPLS-KSCY", "CHIN-IPLS")
LATE_MAX_MS = 3.0
EARLY_MAX_MS = 0.2
BOOT = 4000


def load(outputs: Path = OUT, session: str = "hold"):
    ss = sessions(session)
    eps = [E.Episode(**vars(e)) for e in C.load(outputs, ss)]
    _, rows = P.read_csv(outputs / ss[0][2])
    log = {(r["failure"], int(r["trial"])): r for r in rows}
    return eps, log


def upper95(k: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound on a probability."""
    return 1.0 if k >= n else float(stats.beta.ppf(0.95, k + 1, n - k))


def episode(e, log_row: dict) -> dict | None:
    """The episode's loop time with the hold applied, and whether the hold
    ran as designed. None when a mover's installation is missing."""
    f = e.failure
    w = C.walk_for(f)
    plr = H.TARGETS[f][0]
    th = {v: C._ms(e.rows[v].get(f"install_{w.dst}_us")) if v in e.rows else None for v in w.movers}
    if any(x is None for x in th.values()):
        return None
    eta = float(log_row.get("eta_ms") or 0)
    out = {"failure": f, "trial": e.trial, "eta_ms": eta, "theta_plr_ms": th[plr],
           "hold_ms": "", "valid": True}
    if eta > 0:
        t0 = int(e.rows[plr]["t0_epoch_us"])
        rel = {k: (int(log_row[f"hold_{k}_us"]) - t0) / 1000 if log_row.get(f"hold_{k}_us") else None
               for k in ("add", "new", "del")}
        ok = rel["add"] is not None and rel["del"] is not None and rel["add"] < th[plr]
        hold = rel["del"] - th[plr] if ok else None
        out["valid"] = bool(ok and -EARLY_MAX_MS <= hold - eta <= LATE_MAX_MS)
        out["hold_ms"] = hold if hold is not None else ""
        if log_row.get("hold_del1_us"):
            out["hold1_ms"] = (int(log_row["hold_del1_us"]) - t0) / 1000 - th[plr]
        if rel["del"] is not None:
            th = dict(th, **{plr: max(th[plr], rel["del"])})
    out.update(RC.episode_exposure(f, "none", 0, th))
    return out


def summary(rows: list[dict], rng) -> dict:
    n = len(rows)
    out = {"n": n}
    for k in ("any", "local", "remote"):
        x = [r[k] for r in rows]
        m, lo, hi = C.mean_ci(x, rng, BOOT) if n else (float("nan"),) * 3
        out.update({f"{k}_ms": m, f"{k}_lo": lo, f"{k}_hi": hi,
                    f"{k}_looped": sum(v > 0 for v in x)})
    out["local_upper95"] = upper95(out["local_looped"], n) if n else float("nan")
    return out


def reduction(held: list[float], control: list[float], rng) -> tuple[float, float, float]:
    """1 - mean(held)/mean(control), with a bootstrap 95% interval."""
    h, c = np.asarray(held, float), np.asarray(control, float)
    point = 1 - h.mean() / c.mean()
    b = [1 - rng.choice(h, len(h)).mean() / max(rng.choice(c, len(c)).mean(), 1e-12) for _ in range(BOOT)]
    return float(point), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# --- the record, written before the run ------------------------------------

def predictions() -> list[dict]:
    """The race (P1) at eta, and the replay of the calibration and evaluation
    episodes at eta, per looping failure, in ms."""
    par = O2.calibrated()
    mu, k = par["mu"], par["kappa_node"]
    rows = []
    sets = {"calibration": C.subsets(C.load())["kept"], "evaluation": C.subsets(E.load())["kept"]}
    rng = np.random.default_rng(C.SEED)
    for f in C.LOOPING:
        a0, a = RC.analytic(f, "none", 0, k, mu), RC.analytic(f, "rfc8333", H.ETA_MS, k, mu)
        row = {"failure": f, "race_zero_ms": a0["any"], "race_ms": a["any"],
               "race_local_ms": a["local"], "race_remote_ms": a["remote"],
               "race_p_local_loop": float(np.mean(_sim_local_loop(k, mu, H.ETA_MS, rng)))}
        for name, eps in sets.items():
            r0 = RC.replay(eps, f, "none", 0, rng)
            r = RC.replay(eps, f, "rfc8333", H.ETA_MS, rng)
            row.update({f"{name}_zero_ms": r0["any_ms"], f"{name}_ms": r["any_ms"],
                        f"{name}_remote_ms": r["remote_ms"], f"{name}_looped": r["looping_share"]})
        rows.append(row)
    return rows


def _sim_local_loop(kappa, mu, eta_ms, rng, n=400_000):
    a = rng.exponential(1 / mu, n)
    fb = rng.exponential(kappa / mu, n) + rng.exponential(1 / mu, n)
    return fb > a + eta_ms


CRITERIA = f"""Criteria, fixed before the run (held episodes that count, kept and valid):
  1. Local loops removed. At LOSA-SNVA, IPLS-KSCY and CHIN-IPLS together, the
     one-sided 95% upper bound on the chance that a held episode has a local
     loop is below 5% (without the delay, 66-81% of episodes loop).
  2. Loop time. Over the same three failures, mean loop time falls by at
     least 95% against the in-session controls (the bootstrap 95% interval
     is reported beside it).
  3. DNVR-KSCY. The upper bound of criterion 1 for its local loop is below
     10%, and its remote loop stays: the held mean remote loop time lies
     inside the controls' 95% interval.
  4. Probes. In held episodes at the three local-only failures, no probe
     expires; probes lost on a repair are no more frequent than in the controls.
  5. The delay ran as designed in at least 95% of held episodes: the rule in
     before the PLR's installation, out {EARLY_MAX_MS} ms before to {LATE_MAX_MS} ms after
     eta past it ({H.ETA_MS} ms)."""


CRITERIA2 = """Criteria for the second run (hold2), fixed before it: the first run held
only the locator, and the probes go to the destination's loopback, a
separate route that it left unheld; this run holds both, so the probes see
the delay.
  A. In held episodes at the three failures, at most one probe in total
     expires in a cycle the route events predict (the probes' own loopback
     windows, computed without the delay); in the controls at least three
     do (the first run's controls: 17 in 59 episodes).
  B. Criteria 1, 2 and 5 of the first run hold on this run's episodes."""


def record2_text() -> str:
    return (f"Objective 3's live run, second part: RFC 8333's delay at the PLR on the locator and the\n"
            f"destination's loopback, eta = {H.ETA_MS} ms\n"
            "Plan: python src/campaign.py --phase hold2 --counts "
            + ",".join(f"{f}={n}" for f, n in COUNTS2.items()) + f" --controls {CONTROLS2}\n"
            f"  {sum(COUNTS2.values()) + CONTROLS2 * len(COUNTS2)} episodes\n\n"
            "Predictions: as for the first run (outputs/hold_record.txt); the probes, sent every\n"
            "5 ms, now meet the held loopback route.\n\n" + CRITERIA2 + "\n")


CRITERIA2R = f"""Criteria for the second run's repeat (hold2r), fixed before it. In the second
run the rule came out 15.4-19.1 ms after the PLR's installation, against eta and at
most {LATE_MAX_MS:g} ms more, on a VM whose CPU benchmark was 15.49 ms (11.13 ms in the
first run): none of its 44 held episodes ran to time, so criteria 1 and 2 could not
be judged. This run uses the same plan and code, on a VM no
slower than {BENCH_MAX_MS} ms. Criterion A counted probes; one would-be loop of the
second run (IPLS-KSCY 007, a 106 ms window) took 17, so A' counts would-be loops,
as the wrap run's W3 did.
  A'. Probes. In held episodes at the three failures, at most one would-be loop
      (from the route events without the delay) catches an expiring probe; in
      the controls at least three do, so that the probes can see a loop at all.
  B.  Criteria 1, 2 and 5 of the first run hold on this run's episodes.
  C.  The session starts only if its CPU benchmark is at most {BENCH_MAX_MS} ms
      (python src/campaign.py --bench-max)."""


def record2r_text() -> str:
    return (f"Objective 3's live run, second part repeated: RFC 8333's delay at the PLR on the locator\n"
            f"and the destination's loopback, eta = {H.ETA_MS} ms\n"
            "Plan: python src/campaign.py --phase hold2r --counts "
            + ",".join(f"{f}={n}" for f, n in COUNTS2.items())
            + f" --controls {CONTROLS2} --bench-max {BENCH_MAX_MS:g}\n"
            f"  {sum(COUNTS2.values()) + CONTROLS2 * len(COUNTS2)} episodes\n\n"
            "Predictions: as for the first run (outputs/hold_record.txt).\n\n" + CRITERIA2R + "\n")


def session_benchmarks(outputs: Path, session: str) -> list[float]:
    """The CPU benchmark at the start of each of a phase's sessions."""
    out = []
    for path in sorted(outputs.glob(f"session-{session}-*.txt")):
        for line in path.read_text().splitlines():
            if line.startswith("cpu benchmark at start:"):
                try:
                    out.append(float(line.split(":", 1)[1].split()[0]))
                except ValueError:
                    pass
    return out


def caught_loops(episodes) -> dict:
    """Would-be loops (from the route events without the delay) over a set of
    episodes: how many, how many a probe was sent into, how many caught an
    expiring probe (evaluate.probes)."""
    by = E.probes(episodes)["by_failure"]
    return {k: sum(d.get(k, 0) for d in by.values()) for k in ("loops", "sent", "caught")}


def record_text() -> str:
    rows = predictions()
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Objective 3's live run: RFC 8333's delay at the PLR, eta = {H.ETA_MS} ms")
        print("Plan: python src/campaign.py --phase hold --counts "
              + ",".join(f"{f}={n}" for f, n in COUNTS.items()) + f" --controls {H.CONTROLS}")
        print(f"  {sum(COUNTS.values()) + H.CONTROLS * len(COUNTS)} episodes\n")
        print("Predictions (ms): the race at zero and at eta; the replay at eta (zero in brackets)")
        for r in rows:
            print(f"  {r['failure']:10s} race {r['race_zero_ms']:.3f} -> {r['race_ms']:.3f} "
                  f"(remote {r['race_remote_ms']:.3f}; P(local loop) {r['race_p_local_loop']:.4f})"
                  f" | calibration {r['calibration_ms']:.3f} ({r['calibration_zero_ms']:.3f})"
                  f" | evaluation {r['evaluation_ms']:.3f} ({r['evaluation_zero_ms']:.3f})")
        print("\n" + CRITERIA)
    return buf.getvalue()


# --- the comparison --------------------------------------------------------

def report(outputs: Path = OUT, session: str = "hold") -> tuple[str, list[dict]]:
    eps, log = load(outputs, session)
    kept = C.subsets(eps)["kept"]
    rng = np.random.default_rng(C.SEED)
    per = [x for e in kept if e.failure in H.TARGETS
           and (x := episode(e, log[(e.failure, e.trial)])) is not None]
    held = [r for r in per if r["eta_ms"] > 0]
    ctrl = [r for r in per if r["eta_ms"] == 0]
    valid = [r for r in held if r["valid"]]
    out = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Objective 3's live run ({session}): {len(eps)} episodes, {len(kept)} kept; "
              f"held {len(held)} ({len(valid)} valid), controls {len(ctrl)}\n")
        hs = sorted(r["hold_ms"] for r in held if r["hold_ms"] != "")
        if hs:
            print(f"  the hold, rule out after the PLR's installation: median {np.median(hs):.2f} ms, "
                  f"range {hs[0]:.2f}-{hs[-1]:.2f} (eta {H.ETA_MS})")
        print(f"  criterion 5: {len(valid)} of {len(held)} held episodes valid "
              f"({len(valid) / max(len(held), 1):.0%})\n")
        met = {"1": False, "2": False, "5": bool(held) and len(valid) >= 0.95 * len(held)}
        print("  mean loop time, ms (95%); episodes with a loop, local / remote")
        for f in C.LOOPING:
            for arm, rs in (("held", [r for r in valid if r["failure"] == f]),
                            ("control", [r for r in ctrl if r["failure"] == f])):
                s = summary(rs, rng)
                out.append({"failure": f, "arm": arm, **s})
                if s["n"]:
                    print(f"  {f:10s} {arm:8s} n={s['n']:3d}  {s['any_ms']:.3f} ({s['any_lo']:.3f}-"
                          f"{s['any_hi']:.3f})  local {s['local_looped']}, remote {s['remote_looped']}"
                          f"  [local upper bound {s['local_upper95']:.1%}]")
        lh = [r for r in valid if r["failure"] in LOCAL_ONLY]
        lc = [r for r in ctrl if r["failure"] in LOCAL_ONLY]
        k = sum(r["local"] > 0 for r in lh)
        ub = upper95(k, len(lh)) if lh else float("nan")
        met["1"] = bool(lh) and ub < 0.05
        print(f"\n  criterion 1: {k} of {len(lh)} held episodes at the three local-only failures "
              f"loop; upper bound {ub:.1%} -> {'met' if ub < 0.05 else 'not met'}")
        if lh and lc:
            red = reduction([r["any"] for r in lh], [r["any"] for r in lc], rng)
            met["2"] = red[0] >= 0.95
            print(f"  criterion 2: loop time reduced by {red[0]:.1%} (95% {red[1]:.1%} to {red[2]:.1%}) "
                  f"-> {'met' if red[0] >= 0.95 else 'not met'}")
        dh = [r for r in valid if r["failure"] == "DNVR-KSCY"]
        dc = [r for r in ctrl if r["failure"] == "DNVR-KSCY"]
        if dh and dc:
            kd = sum(r["local"] > 0 for r in dh)
            sd = summary(dc, rng)
            mh = float(np.mean([r["remote"] for r in dh]))
            ok = upper95(kd, len(dh)) < 0.10 and sd["remote_lo"] <= mh <= sd["remote_hi"]
            print(f"  criterion 3: DNVR-KSCY local loops {kd} of {len(dh)} (upper bound "
                  f"{upper95(kd, len(dh)):.1%}); remote {mh:.3f} ms against the controls' "
                  f"{sd['remote_ms']:.3f} ({sd['remote_lo']:.3f}-{sd['remote_hi']:.3f}) -> "
                  f"{'met' if ok else 'not met'}")
        by = {(e.failure, e.trial): e for e in kept}
        # the probe check asks only whether the rule steers real packets, so it
        # takes every held episode, in or out of the timing window (a longer
        # hold is still a hold); the record's criterion A says "held episodes"
        la = [r for r in held if r["failure"] in LOCAL_ONLY]
        for arm, rs in (("held", la), ("control", lc)):
            pr = E.probes([by[(r["failure"], r["trial"])] for r in rs])["totals"]
            print(f"  criterion 4, {arm} ({len(rs)} episodes): probes expired in a predicted cycle "
                  f"{pr.get('te_in_loop', 0)}, elsewhere {pr.get('te_elsewhere', 0)}; came back from "
                  f"a predicted loop {pr.get('delivered_in_loop', 0)}; lost on a repair {pr.get('lost_repair', 0)}")
        # each held episode in which a probe expired in a would-be loop, with what
        # the route events leave of it after the hold; and probes lost in a
        # would-be loop, split by whether the reply's own path looped then
        _i = lambda v: int(float(v)) if v not in (None, "") else 0
        lost_rl = lost_no = 0
        for r in la:
            e = by[(r["failure"], r["trial"])]
            for g in e.segments:
                if g.get("probe_runs") != "icmp6":
                    continue
                if _i(g.get("probe_te_in_loop")):
                    print(f"    caught, held: {e.failure} {e.trial:03d} {g['segment']}: {g['probe_te_in_loop']} "
                          f"expired; would-be window {_i(g['probe_loop_us']) / 1000:.1f} ms; hold "
                          f"{r['hold_ms']:.2f} ms; loop left by the route events {r['local']:.2f} ms")
                n = _i(g.get("probe_lost_in_loop"))
                if _i(g.get("probe_reply_loop_us")):
                    lost_rl += n
                else:
                    lost_no += n
        print(f"    held, lost in a would-be loop: {lost_rl} with the reply's own path looping, {lost_no} without")
        if session == "hold":
            print("  (the first run held only the locator; the probes go to the destination's loopback,")
            print("   which it did not hold, so criterion 4 does not test this run's delay: see hold2)")
        if session == "hold2r":
            ch = caught_loops([by[(r["failure"], r["trial"])] for r in la])
            cc = caught_loops([by[(r["failure"], r["trial"])] for r in lc])
            ok = ch["caught"] <= 1 and cc["caught"] >= 3
            print(f"  A', held ({len(la)} episodes): would-be loops {ch['loops']}, a probe sent into "
                  f"{ch['sent']}, one caught {ch['caught']}")
            print(f"  A', control ({len(lc)} episodes): would-be loops {cc['loops']}, a probe sent into "
                  f"{cc['sent']}, one caught {cc['caught']} -> {'met' if ok else 'not met'}")
            print(f"  B: criteria 1, 2 and 5 -> {'met' if all(met.values()) else 'not met'} ("
                  + ", ".join(f"{k} {'met' if v else 'not met'}" for k, v in met.items()) + ")")
            bs = session_benchmarks(outputs, session)
            okc = bool(bs) and max(bs) <= BENCH_MAX_MS
            print(f"  C: session benchmark{'s' if len(bs) > 1 else ''} "
                  + (", ".join(f"{b:g}" for b in bs) + " ms" if bs else "not found")
                  + f" (limit {BENCH_MAX_MS:g}) -> {'met' if okc else 'not met'}")
        both = [r for r in held if r["valid"] and r.get("hold1_ms", "") != ""]
        if both:
            h1 = sorted(r["hold1_ms"] for r in both)
            print(f"  the loopback's hold: median {np.median(h1):.2f} ms, range {h1[0]:.2f}-{h1[-1]:.2f}")
    return buf.getvalue(), out


# --- the remote pair's wrap (--session wrap) --------------------------------

def wrap_episode(e, log_row: dict) -> dict | None:
    """The episode's loop time with the PLR's hold and the wrap applied.
    Each pair a -> b loops from when a starts sending to b to when b stops
    sending back to a: max(leave_b - reach_a, 0). Without mitigation both
    are the router's installation. The PLR reaches its new next hop when the
    hold's rule comes out; the wrapping router leaves its old next hop when
    the wrap goes in (its copy of the old route held it there until then)
    and reaches its new one when the wrap's rule comes out."""
    f = e.failure
    w = C.walk_for(f)
    plr = H.TARGETS[f][0]
    u = H.WRAPS[f][0]
    th = {v: C._ms(e.rows[v].get(f"install_{w.dst}_us")) if v in e.rows else None for v in w.movers}
    if any(x is None for x in th.values()):
        return None
    eta = float(log_row.get("eta_ms") or 0)
    leave, reach = dict(th), dict(th)
    out = {"failure": f, "trial": e.trial, "eta_ms": eta, "hold_ms": "", "wrap_lag_ms": "",
           "wrap_ms": "", "valid": True}
    if eta > 0:
        rel = lambda key, v: ((int(log_row[key]) - int(e.rows[v]["t0_epoch_us"])) / 1000
                              if log_row.get(key) else None)
        add, dl = rel("hold_add_us", plr), rel("hold_del_us", plr)
        put, wd = rel("wrap_wrap_us", u), rel("wrap_del_us", u)
        ok_h = add is not None and dl is not None and add < th[plr]
        ok_w = put is not None and wd is not None
        if dl is not None:
            reach[plr] = max(th[plr], dl)
            out["hold_ms"] = dl - th[plr]
        if put is not None:
            leave[u] = max(th[u], put)
            out["wrap_lag_ms"] = put - th[u]
        if wd is not None:
            reach[u] = max(th[u], wd)
            out["wrap_ms"] = wd - th[u]
        out["valid"] = bool(ok_h and ok_w and -EARLY_MAX_MS <= out["hold_ms"] - eta <= LATE_MAX_MS
                            and out["wrap_lag_ms"] <= LATE_MAX_MS
                            and -EARLY_MAX_MS <= out["wrap_ms"] - eta <= LATE_MAX_MS)
    x = {"local": 0.0, "remote": 0.0}
    for a, b, kind in RC.pairs(f):
        x[kind] += max(leave[b] - reach[a], 0.0)
    out.update(x, any=x["local"] + x["remote"])
    return out


CRITERIA_W = f"""Criteria, fixed before the run. Loop times come from the route events with
the hold's and the wrap's own stamps applied (src/hold_eval.py wrap_episode), so
they hold whether or not the emulation ran to time; criterion W4 reports the timing.
  W1. Remote loop removed. In delayed episodes the one-sided 95% upper bound on
      the chance that the remote pair (SNVA -> LOSA) loops is below 10%.
  W2. Local loop still removed. The same bound for the local pair is below 10%.
  W3. Probes. In delayed episodes at most one would-be loop (from the route events
      without mitigation) catches an expiring probe; the controls are reported beside.
  W4. Timing. In at least 90% of delayed episodes the hold ran as before, the wrap
      went in within {LATE_MAX_MS} ms of SNVA's installation, and its rule came out
      {EARLY_MAX_MS} ms before to {LATE_MAX_MS} ms after eta past it."""


def record_wrap_text() -> str:
    par = O2.calibrated()
    mu, k = par["mu"], par["kappa_node"]
    rng = np.random.default_rng(C.SEED)
    f = "DNVR-KSCY"
    a0, a1, a = (RC.analytic(f, "none", 0, k, mu), RC.analytic(f, "rfc8333", H.ETA_MS, k, mu),
                 RC.analytic(f, "combined", H.ETA_MS, k, mu))
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Objective 3's live run, remote pair: RFC 8333's delay at the PLR (DNVR) plus the wrap at\n"
              f"SNVA towards HSTN's decapsulation SID, eta = {H.ETA_MS} ms for both")
        print("Plan: python src/campaign.py --phase wrap --counts "
              + ",".join(f"{g}={n}" for g, n in COUNTS_W.items()) + f" --controls {CONTROLS_W}")
        print(f"  {sum(COUNTS_W.values()) + CONTROLS_W * len(COUNTS_W)} episodes\n")
        print("Predictions at DNVR-KSCY (ms): local / remote")
        print(f"  race, no mitigation   {a0['local']:.3f} / {a0['remote']:.3f}")
        print(f"  race, RFC 8333 alone  {a1['local']:.3f} / {a1['remote']:.3f}")
        print(f"  race, with the wrap   {a['local']:.3f} / {a['remote']:.3f}  "
              f"(remote share left {RC.remote(k, H.ETA_MS * mu) / RC.remote(k):.2%})")
        for name, eps in (("calibration", C.subsets(C.load())["kept"]),
                          ("evaluation", C.subsets(E.load())["kept"])):
            r0, r1, r = (RC.replay(eps, f, "none", 0, rng), RC.replay(eps, f, "rfc8333", H.ETA_MS, rng),
                         RC.replay(eps, f, "combined", H.ETA_MS, rng))
            print(f"  replay, {name:11s} {r0['local_ms']:.3f} / {r0['remote_ms']:.3f} without; "
                  f"{r1['local_ms']:.3f} / {r1['remote_ms']:.3f} RFC 8333 alone; "
                  f"{r['local_ms']:.3f} / {r['remote_ms']:.3f} with the wrap (n={r['episodes']})")
        print("  the first live run's controls at DNVR-KSCY: remote loop in 12 of 20, mean 1.07 ms\n")
        print(CRITERIA_W)
    return buf.getvalue()


def report_wrap(outputs: Path = OUT, session: str = "wrap") -> tuple[str, list[dict]]:
    eps, log = load(outputs, session)
    kept = C.subsets(eps)["kept"]
    rng = np.random.default_rng(C.SEED)
    per = [x for e in kept if e.failure in H.WRAPS
           and (x := wrap_episode(e, log[(e.failure, e.trial)])) is not None]
    held = [r for r in per if r["eta_ms"] > 0]
    ctrl = [r for r in per if r["eta_ms"] == 0]
    valid = [r for r in held if r["valid"]]
    out = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Objective 3's live run, remote pair ({session}): {len(eps)} episodes, {len(kept)} kept; "
              f"delayed {len(held)} ({len(valid)} to time), controls {len(ctrl)}\n")
        for key, what in (("hold_ms", "the PLR's rule out after its installation"),
                          ("wrap_lag_ms", "the wrap in after SNVA's installation"),
                          ("wrap_ms", "the wrap's rule out after SNVA's installation")):
            v = sorted(r[key] for r in held if r[key] != "")
            if v:
                print(f"  {what}: median {np.median(v):.2f} ms, range {v[0]:.2f}-{v[-1]:.2f}")
        print("\n  mean loop time, ms (95%); episodes with a loop, local / remote")
        for arm, rs in (("delayed", held), ("control", ctrl)):
            sm = summary(rs, rng)
            out.append({"failure": "DNVR-KSCY", "arm": arm, **sm})
            if sm["n"]:
                print(f"  {arm:8s} n={sm['n']:3d}  {sm['any_ms']:.3f} ({sm['any_lo']:.3f}-{sm['any_hi']:.3f})"
                      f"  local {sm['local_ms']:.3f}, remote {sm['remote_ms']:.3f};"
                      f"  looped local {sm['local_looped']}, remote {sm['remote_looped']}")
        n = len(held)
        kr = sum(r["remote"] > 0 for r in held)
        kl = sum(r["local"] > 0 for r in held)
        if n:
            print(f"\n  W1: remote loops {kr} of {n}; upper bound {upper95(kr, n):.1%} -> "
                  f"{'met' if upper95(kr, n) < 0.10 else 'not met'}")
            print(f"  W2: local loops {kl} of {n}; upper bound {upper95(kl, n):.1%} -> "
                  f"{'met' if upper95(kl, n) < 0.10 else 'not met'}")
        by = {(e.failure, e.trial): e for e in kept}
        _i = lambda v: int(float(v)) if v not in (None, "") else 0
        for arm, rs in (("delayed", held), ("control", ctrl)):
            caught = 0
            for r in rs:
                e = by[(r["failure"], r["trial"])]
                hit = sum(_i(g.get("probe_te_in_loop")) for g in e.segments if g.get("probe_runs") == "icmp6")
                if hit:
                    caught += 1
                    if arm == "delayed":
                        print(f"    caught, delayed: {e.failure} {e.trial:03d}: {hit} expired; loop left by "
                              f"the stamps {r['local']:.2f} local, {r['remote']:.2f} remote")
            pr = E.probes([by[(r["failure"], r["trial"])] for r in rs])["totals"] if rs else {}
            line = (f"  W3, {arm} ({len(rs)} episodes): episodes in which a would-be loop caught a probe "
                    f"{caught}; probes expired in a predicted cycle {pr.get('te_in_loop', 0)}, came back "
                    f"from one {pr.get('delivered_in_loop', 0)}, lost on a repair {pr.get('lost_repair', 0)}")
            if arm == "delayed":
                line += f" -> {'met' if caught <= 1 else 'not met'}"
            print(line)
        if n:
            print(f"  W4: {len(valid)} of {n} delayed episodes to time ({len(valid) / n:.0%}) -> "
                  f"{'met' if len(valid) >= 0.9 * n else 'not met'}")
    return buf.getvalue(), out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", action="store_true", help="write the predictions before the run")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--session", choices=("hold", "hold2", "hold2r", "wrap"), default="hold")
    ap.add_argument("--process", action="store_true",
                    help="first turn the session's captures into its events and timers files")
    a = ap.parse_args(argv)
    name = a.session
    if a.process:
        import glob
        import subprocess
        caps = sorted(glob.glob(str(C.ROOT / "capture" / name / "*")))
        if not caps:
            print(f"no captures under capture/{name}")
            return 2
        src = Path(__file__).resolve().parent
        for cmd in ([sys.executable, str(src / "episode_events.py"), *caps,
                     "--csv", str(OUT / f"{name}_events.csv"), "--brief"],
                    [sys.executable, str(src / "timer_check.py"), *caps,
                     "--log", str(OUT / f"episodes-{name}.csv"), "--csv", str(OUT / f"{name}_timers.csv")]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            print("\n".join(r.stdout.strip().splitlines()[-2:]))
            if r.returncode not in (0, 1):
                print(r.stderr[-2000:])
                return r.returncode
    if a.record:
        text = {"hold": record_text, "hold2": record2_text, "hold2r": record2r_text,
                "wrap": record_wrap_text}[name]()
        print(text, end="")
        if not a.no_write:
            P.write_text(OUT / f"{name}_record.txt", text, comment="#")
            print(f"\n  written  outputs/{name}_record.txt")
        return 0
    rec = OUT / f"{name}_record.txt"
    if not rec.exists():
        print(f"outputs/{name}_record.txt is missing: the predictions must be recorded before the run")
        return 2
    text, rows = (report_wrap if name == "wrap" else report)(OUT, name)
    print(text, end="")
    if not a.no_write:
        P.write_csv(OUT / f"{name}_results.csv", rows)
        P.write_text(OUT / f"{name}_report.txt", text, comment="#")
        print(f"\n  written  outputs/{name}_results.csv  outputs/{name}_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
