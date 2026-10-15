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
        print(f"\n  criterion 1: {k} of {len(lh)} held episodes at the three local-only failures "
              f"loop; upper bound {ub:.1%} -> {'met' if ub < 0.05 else 'not met'}")
        if lh and lc:
            red = reduction([r["any"] for r in lh], [r["any"] for r in lc], rng)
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
        both = [r for r in held if r["valid"] and r.get("hold1_ms", "") != ""]
        if both:
            h1 = sorted(r["hold1_ms"] for r in both)
            print(f"  the loopback's hold: median {np.median(h1):.2f} ms, range {h1[0]:.2f}-{h1[-1]:.2f}")
    return buf.getvalue(), out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", action="store_true", help="write the predictions before the run")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--session", choices=("hold", "hold2"), default="hold")
    a = ap.parse_args(argv)
    name = a.session
    if a.record:
        text = record_text() if name == "hold" else record2_text()
        print(text, end="")
        if not a.no_write:
            P.write_text(OUT / f"{name}_record.txt", text, comment="#")
            print(f"\n  written  outputs/{name}_record.txt")
        return 0
    rec = OUT / f"{name}_record.txt"
    if not rec.exists():
        print(f"outputs/{name}_record.txt is missing: the predictions must be recorded before the run")
        return 2
    text, rows = report(OUT, name)
    print(text, end="")
    if not a.no_write:
        P.write_csv(OUT / f"{name}_results.csv", rows)
        P.write_text(OUT / f"{name}_report.txt", text, comment="#")
        print(f"\n  written  outputs/{name}_results.csv  outputs/{name}_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
