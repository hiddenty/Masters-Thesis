"""
Step 9b of Objective 1: the evaluation. The predictions recorded before the
first evaluation episode (outputs/evaluation_record.txt, c457cae) against the
loop times of the evaluation campaign (346 episodes on 14 Oct 2026, 5c8971d),
compared as the record plans it:

- for each looping failure and kind (any; at DNVR-KSCY also local and
  remote), the evaluation's mean loop time with a 95% bootstrap interval,
  and whether each recorded prediction lies inside it;
- at DNVR-SNVA and the controls, the number of episodes with a chain loop
  (none predicted);
- kept episodes: status ok and no flag, as in calibration; the disturbed
  ones reported apart, and the comparison repeated without them.

Disturbed, as in calibration: a probe sent more than 5 ms late near the
failure, a stall-watch wait over 8 ms, or t0 within a minute of a Wi-Fi
change on the host (WIFI_CHANGES_S).

The record's files are checked against its checksums before anything is
compared, and nothing is fitted on evaluation episodes: the bootstrap
interval uses calibrate.mean_ci with 4000 resamples and the calibration's
seed, as the held-out check did. Beyond the record, and reported as such:
the comparison allowing for each prediction's own interval; the cycle of
every loop against the model's cycles; the probes against the predicted
loops (A9); the receipt clock's winner test (item 4) with the calibration's
hop and reflood, and with both forms simulated from the measured per-hop
delays; the evaluation's delays beside the calibration's, and each
changed router's; loop times before and after the change in the host's
behaviour after the VMware NAT service's restart at 18:39:55; and P1's error
split into steps, one assumption changed at a time.

    python src/evaluate.py     report; outputs/evaluation_results.csv, evaluation_report.txt
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy import stats

import calibrate as C
import episode_events as EE
import install_race as IR
import provenance as P
import topology as T

ROOT, OUT = C.ROOT, C.OUT
RECORD = "outputs/evaluation_record.txt"
SESSIONS = (("evaluation", 1, "episodes-evaluation.csv", "evaluation_events.csv",
             "evaluation_events_segments.csv", "evaluation_timers.csv"),)
PREDICTORS = ("P1 node", "P1 link", "P2g", "P2t")
COMPARED = (("LOSA-SNVA", "any"), ("DNVR-KSCY", "any"), ("DNVR-KSCY", "local"),
            ("DNVR-KSCY", "remote"), ("IPLS-KSCY", "any"), ("CHIN-IPLS", "any"))
NO_LOOP = ("DNVR-SNVA", "ATLA-WASH", "NYCM-WASH")
BOOT = 4000
Z95 = 1.959964
LADDER_DRAWS = 20000
CLOCK_SIM_EPISODES = 400
STEPS = ("information times", "delay law", "independence", "the rest")
# Wi-Fi changes on the host during the evaluation session, UTC epoch seconds:
# none. The host's log (WLAN-AutoConfig 8003 and 8001) has the Wi-Fi off from
# 17:18:30 to 19:33:35 WAT on 14 Oct, before the gate to after the last
# episode (t0 19:30:23).
WIFI_CHANGES_S: tuple = ()
# The VMware NAT Service terminated unexpectedly at 18:39:55 WAT (host clock;
# System log, Service Control Manager 7031) and was restarted a second later,
# during episode 207 (t0 18:39:54). From episode 208 the stall watch's sleeps
# ran finer (longest wait median 2.8 -> 1.3 ms) and the VM's CPU busy fell
# (11.6 -> 9.2%); from 209 the per-episode CPU benchmark slowed (10.1 -> 12.8
# ms). Calibration session 1 ran like the first part, session 2 like the
# second. Episodes are split by t0 against this time.
NAT_RESTART_S = 1791999595
WAT = ZoneInfo("Africa/Lagos")


# --- the episodes -------------------------------------------------------------------

@dataclass
class Episode(C.Episode):
    """An evaluation episode: disturbed by the evaluation session's own Wi-Fi
    changes, never by the calibration's."""

    @property
    def near_wifi(self) -> bool:
        t = self.t0_epoch_s
        return t is not None and any(abs(t - w) <= C.WIFI_WINDOW_S for w in WIFI_CHANGES_S)


def load(outputs: Path = OUT) -> list[Episode]:
    return [Episode(**vars(e)) for e in C.load(outputs, SESSIONS)]


def bench(outputs: Path, sessions) -> dict:
    """(session, failure, trial) -> the episode's CPU benchmark, ms. Trial
    numbers repeat between the phases, so the session is part of the key."""
    return {(s[0], r["failure"], int(r["trial"])): float(r["bench_ms"])
            for s in sessions for r in C._rows(outputs / s[2]) if r.get("bench_ms")}


def disturbance(episodes) -> Counter:
    c = Counter()
    for e in episodes:
        c["probe"] += (e.probe_late_ms or 0.0) > C.PROBE_LATE_MS
        c["stall"] += (e.stall_ms or 0.0) > C.STALL_DISTURBED_MS
        c["wifi"] += e.near_wifi
        c["any"] += e.disturbed
    return c


# --- the record ---------------------------------------------------------------------

def recorded_files(text: str) -> dict[str, str]:
    """The files the record names, each with the sha256 given under it."""
    return dict(re.findall(r"(outputs/[\w.\-]+)[^\n]*\n\s*sha256 ([0-9a-f]{64})", text))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_record(root: Path = ROOT) -> list[dict]:
    out = []
    for f, h in recorded_files((root / RECORD).read_text()).items():
        actual = sha256(root / f)
        out.append({"file": f, "recorded": h, "actual": actual, "ok": actual == h})
    return out


def _git(*args) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return None


def sessions_after_record(outputs: Path = OUT) -> dict:
    """The commit that added the record, when the record was written, and
    for each evaluation session header the code it ran and whether that code
    descends from the record's commit."""
    text = (ROOT / RECORD).read_text()
    written = dict(re.findall(r"^#+!(\w+)=(.*)$", text, re.M)).get("generated_utc")
    g = _git("log", "--diff-filter=A", "--format=%h", "--", RECORD)
    added = g.stdout.split()[-1] if g is not None and g.returncode == 0 and g.stdout.split() else None
    sessions = []
    for h in sorted(outputs.glob("session-evaluation-*.txt")):
        m = re.search(r"code_commit: (\S+)\s+dirty: (\S+)", h.read_text())
        commit, dirty = (m.group(1), m.group(2)) if m else (None, None)
        anc = None
        if added and commit:
            r = _git("merge-base", "--is-ancestor", added, commit)
            anc = None if r is None else r.returncode == 0
        sessions.append({"header": h.name, "commit": commit, "dirty": dirty,
                         "after_record": anc})
    return {"record_commit": added, "record_written": written, "sessions": sessions}


def predictions(outputs: Path = OUT) -> dict:
    """(failure, kind) -> the recorded row, numbers as floats (None if empty)."""
    out = {}
    for r in C._rows(outputs / "calibration_predictions.csv"):
        out[(r["failure"], r["kind"])] = {k: (float(v) if v != "" else None)
                                          for k, v in r.items() if k not in ("failure", "kind")}
    return out


# --- the comparison the record plans -----------------------------------------------------

def compare(episodes, preds: dict, seed: int = C.SEED, b: int = BOOT) -> list[dict]:
    """Each compared failure and kind: the mean loop time with a 95%
    bootstrap interval, and whether each prediction lies inside it."""
    rng = np.random.default_rng(seed)
    obs = C.observed(episodes)
    rows = []
    for f, k in COMPARED:
        x = obs[f][k]
        p = preds[(f, k)]
        row = {"failure": f, "kind": k, "n": len(x), "with_loop": int((x > 0).sum())}
        if len(x):
            m, lo, hi = C.mean_ci(x, rng, b)
        else:
            m = lo = hi = None
        row.update({"observed": m, "observed_lo": lo, "observed_hi": hi,
                    "calibration_mean": p["calibration_mean"],
                    "calibration_mean_inside": None if m is None
                    else bool(lo <= p["calibration_mean"] <= hi),
                    "calibration_mean z": _z(m, lo, hi, p["calibration_mean"],
                                             p["calibration_lo"], p["calibration_hi"])})
        for name in PREDICTORS:
            row[name] = p[name]
            row[f"{name} lo"], row[f"{name} hi"] = p[f"{name} lo"], p[f"{name} hi"]
            row[f"{name} inside"] = None if m is None else bool(lo <= p[name] <= hi)
            row[f"{name} z"] = _z(m, lo, hi, p[name], p[f"{name} lo"], p[f"{name} hi"])
        rows.append(row)
    return rows


def _z(m, lo, hi, v, vlo, vhi):
    """Beyond the record: prediction minus observed over the combined
    standard error, each read from its 95% interval (normal approximation),
    so that the prediction's own uncertainty counts too."""
    if m is None or vlo is None or vhi is None:
        return None
    se = math.hypot((hi - lo) / (2 * Z95), (vhi - vlo) / (2 * Z95))
    return (v - m) / se if se > 0 else None


def no_loop(episodes) -> list[dict]:
    """Episodes with a chain loop where none is predicted, and the one-sided
    95% upper bound on the loop probability (Clopper-Pearson)."""
    rows = []
    for f in NO_LOOP:
        xs = [e.exposure()["any"] for e in episodes if e.failure == f]
        n, k = len(xs), sum(1 for x in xs if x > 0)
        rows.append({"failure": f, "kind": "any", "n": n, "with_loop": k,
                     "observed": float(np.mean(xs)) if xs else None,
                     "loop_probability_95": float(stats.beta.ppf(0.95, k + 1, n - k))
                     if n > k else 1.0})
    return rows


def scores(rows) -> dict:
    """Per predictor: comparisons inside the interval, and the mean absolute
    and mean relative error (prediction minus observed)."""
    out = {}
    for name in ("calibration_mean",) + PREDICTORS:
        r = [x for x in rows if x["observed"] is not None]
        inside = sum(bool(x[f"{name}_inside" if name == "calibration_mean" else f"{name} inside"])
                     for x in r)
        err = [x[name] - x["observed"] for x in r]
        rel = [x[name] / x["observed"] - 1 for x in r if x["observed"] > 0]
        out[name] = {"inside": inside, "of": len(r), "mae": float(np.mean(np.abs(err))),
                     "bias": float(np.mean(err)), "rel": float(np.mean(rel))}
    return out


# --- beyond the record: cycles, probes, the clock, delays, the host -----------------------

@lru_cache(maxsize=None)
def model_cycles(failure: str) -> dict:
    """Every cycle the two-set model's chain can enter at a failure, over
    all installed subsets B of R*_f(C): routers -> local or remote."""
    s, t = sorted(failure.split("-"))
    f = (s, t)
    links = IR.spec_links(T.load_spec())
    pre, post = IR.own_tables(links), IR.own_tables(links, f)
    R = sorted(IR.chain_reach(pre, post, f)["reachable"])
    out = {}
    for a, d, _ in IR.chain_segments():
        pre_d = {u: IR.single(h) for u, h in pre[d].items()}
        post_d = {u: IR.single(h) for u, h in post[d].items()}
        plrs = {u for u, h in pre_d.items() if {u, h} == set(f)}
        for r in range(len(R) + 1):
            for B in itertools.combinations(R, r):
                res, _, cyc = IR.walk(a, d, frozenset(B), pre_d, post_d, f)
                if res == IR.LOOP:
                    out[frozenset(cyc)] = "local" if plrs & set(cyc) else "remote"
    return out


def observed_cycles(episodes) -> Counter:
    """(failure, segment, cycle) -> episodes with a loop on it, from the
    loop spans of the route events."""
    c = Counter()
    for e in episodes:
        for g in e.segments:
            seen = {frozenset(part.split()[1].split("-"))
                    for part in (g.get("spans") or "").split("; ")
                    if part.startswith("loop ")}
            for cyc in seen:
                c[(e.failure, g["segment"], cyc)] += 1
    return c


PROBE_KEYS = ("in_loop", "te_in_loop", "lost_in_loop", "delivered_in_loop", "te_elsewhere",
              "lost_detection", "lost_reply", "lost_repair", "lost", "unreachable", "errors")


def _int(v) -> int:
    return int(v) if v not in (None, "") else 0


def probes(episodes) -> dict:
    """episode_events.pooled's probe summary, from the segments CSV: loops
    predicted (from the probe's own routes), with a probe sent in them, with
    one expiring in the loop's cycle; and every other outcome."""
    segs = [(e, g) for e in episodes for g in e.segments if g.get("probe_runs") == "icmp6"]
    tot = {k: sum(_int(g[f"probe_{k}"]) for _, g in segs) for k in PROBE_KEYS}
    by = defaultdict(Counter)
    where = Counter()
    rare, elsewhere = [], []
    for e, g in segs:
        d = by[e.failure]
        if _int(g["probe_loop_us"]):
            d["loops"] += 1
            d["sent"] += bool(_int(g["probe_in_loop"]))
            d["caught"] += bool(_int(g["probe_te_in_loop"]))
        for k in ("in_loop", "te_in_loop", "delivered_in_loop", "te_elsewhere", "lost_detection",
                  "lost_reply", "lost_repair", "lost", "errors"):
            d[k] += _int(g[f"probe_{k}"])
        for item in (g.get("probe_delivered_in_loop_at") or "").split():
            off, length = (float(x) for x in item.split("/"))
            where["before" if off < 0 else "first" if off < 1 else
                  "last" if length - off < 1 else "inside"] += 1
        for ev in (g.get("probe_events") or "").split("; "):
            tag = f"{e.failure} {e.trial:03d} {g['segment']}: {ev}"
            if ev.startswith("lost ") and ("'s repair" in ev or len(ev.split()) == 2):
                rare.append(tag)
            elif ev.startswith("TE "):
                elsewhere.append(tag)
    return {"totals": tot, "by_failure": {f: dict(d) for f, d in sorted(by.items())},
            "where": dict(where), "rare": rare, "elsewhere": elsewhere}


def calibration_constants(outputs: Path = OUT) -> tuple[C.Fit, float]:
    """The calibration's hop and reflood medians, and its delta."""
    p = {r["estimate"]: r["value"] for r in C._rows(outputs / "calibration_parameters.csv")}
    return C.Fit(hop=float(p["hop_ms"]), reflood=float(p["reflood_ms"])), float(p["delta"])


def receipts(episodes) -> dict:
    """Receipt, and the last receipt, after the first origination (ms)."""
    each, last = [], []
    for ep in episodes:
        s, t = ep.endpoints
        o = [C._ms(ep.rows[e]["origination_us"]) for e in (s, t)]
        o = [x for x in o if x is not None]
        r = [C._ms(row["receipt_us"]) for v, row in ep.rows.items()
             if v not in (s, t) and row["receipt_us"]]
        if o and r:
            each += [x - min(o) for x in r]
            last.append(max(r) - min(o))
    return {"each": C.describe(each), "last": C.describe(last)}


def delays(episodes, c: C.Fit, delta: float) -> dict:
    """Descriptive: what the calibration fitted, measured again on a set of
    episodes with the calibration's constants. Not used in any prediction."""
    others = [(ep, d) for ep, _, d in C.install_delays(episodes, c, "others")]
    x = np.array([d for _, d in others])
    by_trial = defaultdict(list)
    for ep, d in others:
        by_trial[(ep.failure, ep.trial)].append(d - delta)
    ends = [d for _, _, d in C.install_delays(episodes, c, "endpoints")]
    r3 = {f: v["after the PLR's information"] for (f, _, _), v in C.item3(episodes, c).items()}
    return {"gamma": C.item1(episodes)["gamma, failing endpoint, after t0"],
            "receipts": receipts(episodes), "next_hop": r3,
            "others": C.describe(x), "excess_mean": float((x - delta).mean()),
            "below_delta": int((x < delta).sum()), "endpoints": C.describe(ends),
            "icc": C.icc_oneway(by_trial.values())}


def mover_delays(episodes, c: C.Fit) -> dict:
    """(failure, router) -> installation after information (ms) of every
    router whose next hop on the affected segment changes."""
    out = defaultdict(list)
    for f in C.LOOPING:
        movers = C.walk_for(f).movers
        for _, v, x in C.install_delays([e for e in episodes if e.failure == f], c, "all"):
            if v in movers:
                out[(f, v)].append(x)
    return out


def gap(episodes, c: C.Fit, failure: str, first: str, second: str) -> dict:
    """Mean information and installation of `second` after `first`, and how
    often `first` installs first."""
    di, dt = [], []
    for e in episodes:
        if e.failure != failure:
            continue
        info = C.information_times(e, c.hop)
        ta, tb = C._ms(e.rows[first]["theta_us"]), C._ms(e.rows[second]["theta_us"])
        if info is None or ta is None or tb is None:
            continue
        di.append(info[second] - info[first])
        dt.append(tb - ta)
    return {"n": len(di), "info": float(np.mean(di)), "install": float(np.mean(dt)),
            "first_first": float(np.mean(np.asarray(dt) > 0))}


def by_part(parts: dict, benches: dict) -> list[dict]:
    """Loop times and the host's measures in parts of the sessions, with a
    Kruskal-Wallis test across the parts for each looping failure."""
    rows = []
    for name, eps in parts.items():
        b = [benches[k] for e in eps if (k := (e.session, e.failure, e.trial)) in benches]
        s = [e.stall_ms for e in eps if e.stall_ms is not None]
        row = {"part": name, "n": len(eps), "bench_median": float(np.median(b)),
               "stall_median": float(np.median(s))}
        for f in C.LOOPING:
            x = [e.exposure()["any"] for e in eps if e.failure == f]
            row[f] = (float(np.mean(x)), len(x)) if x else (None, 0)
        rows.append(row)
    kw = {}
    for f in C.LOOPING:
        groups = [[e.exposure()["any"] for e in eps if e.failure == f] for eps in parts.values()]
        groups = [g for g in groups if g]
        kw[f] = float(stats.kruskal(*groups).pvalue) if len(groups) > 1 else None
    rows.append({"part": "Kruskal-Wallis p", **kw})
    return rows


def measured_flooding(eps, c: C.Fit) -> dict:
    """The measured pieces of flooding: router-to-router hop delays, first
    hops from an endpoint, reflood delays, and each failure's pairs of
    endpoint send times."""
    first, sends = [], defaultdict(list)
    for ep in eps:
        s, t = ep.endpoints
        src = C.sending_times(ep, c.hop, c.reflood)
        if src is None:
            continue
        sends[ep.failure].append((src[s], src[t]))
        for y, r in ep.rows.items():
            z = C.delivered_by(r) if y not in (s, t) and r["receipt_us"] else None
            if z in (s, t):
                first.append(C._ms(r["receipt_us"]) - src[z])
    return {"hop": np.array(C.hop_delays(eps)), "first": np.array(first),
            "reflood": np.array(C.reflood_delays(eps)), "sends": dict(sends)}


def simulate_flooding(failure: str, form: str, m: dict, rng, trial: int) -> C.Episode:
    """One episode's flooding under a receipt form, with every per-hop delay
    drawn from the measured ones (`m`, measured_flooding). Node form: a router
    is informed one delay after its first neighbour starts sending, by that
    neighbour's copy. Link form: every sending neighbour's copy has its own
    delay, and the first to arrive informs."""
    Gf, G = C.post_failure_graph(failure), C.graph()
    s, t = failure.split("-")
    pairs = m["sends"][failure]
    a, b = pairs[rng.integers(len(pairs))]
    send = {s: a, t: b}
    rec, src, by, heap, entry = {}, dict(send), {}, [], {}

    def draw(pool):
        return float(pool[rng.integers(len(pool))])

    def push(v, at):
        for y in Gf[v]:
            if y in send or y in rec:
                continue
            if form == "link" or y not in entry or at < entry[y]:
                entry[y] = at
                heapq.heappush(heap, (at + draw(m["first"] if v in send else m["hop"]), y, at, v))

    for e in (s, t):
        push(e, send[e])
    while heap:
        r, y, at, v = heapq.heappop(heap)
        if y in rec or (form == "node" and entry.get(y) != at):
            continue
        rec[y], by[y] = r, v
        src[y] = r + draw(m["reflood"])
        push(y, src[y])
    us = lambda x: "" if x is None else str(int(round(x * 1000)))
    rows = {v: {"router": v, "role": "failing endpoint" if v == s else
                "peer endpoint" if v == t else "router",
                "origination_us": us(send.get(v)), "receipt_us": us(rec.get(v)),
                "reflood_us": us(src[v]) if v in rec else "",
                "receipt_iface": EE.interface_to(G, v, by[v]) if v in by else "",
                "info_us": us(send.get(v)), "partner_relay_us": ""} for v in Gf}
    return C.Episode(session="simulated", position=trial, failure=failure, trial=trial,
                     status="ok", flags=(), stall_ms=None, probe_late_ms=None, t0_late_ms=0.0,
                     rows=rows)


def clock_by_simulation(eps, c: C.Fit, n: int = CLOCK_SIM_EPISODES, seed: int = C.SEED) -> dict:
    """Beyond the record: item 4 when per-hop delays are not memoryless.
    Each form is simulated with the measured delays and the endpoints'
    measured send times, n episodes per failure, and scored as the testbed
    is. For the testbed and each form: wins over the memoryless node-form
    expectation, by number of sending neighbours, and the share of informing
    copies that came from the first neighbour to send."""
    rng = np.random.default_rng(seed)
    m = measured_flooding(eps, c)

    def score(r):
        dv = r["deliverer"]
        tot = dv.get("first", 0) + dv.get("later", 0)
        return {"ratio": {k: v["won"] / v["node"] for k, v in r["by_degree"].items()},
                "first_share": dv.get("first", 0) / tot if tot else None}

    out = {"testbed": score(C.item4(eps, c))}
    for form in C.FORMS:
        sim = [simulate_flooding(f, form, m, rng, i) for f in sorted(m["sends"]) for i in range(n)]
        out[form] = score(C.item4(sim, c))
    return out


def ladder(cal, rows, draws: int = LADDER_DRAWS, seed: int = C.SEED) -> list[dict]:
    """Beyond the record: P1's error split by changing one assumption at a
    time, in the order the calibration defined its predictors, every one
    fitted to the calibration's kept episodes only. P1 (the chain) -> P2e
    (measured information times; exponential law) -> P2g (gamma law) -> P2t
    (shared trial factor) -> observed. Each step is the drop from one to the
    next; the last ("the rest") holds router- and role-specific delays, the
    evaluation's sampling error and anything else. `rows`: compare()'s."""
    c = C.constants(cal)
    p = C.parameters(cal, c)
    rng = np.random.default_rng(seed)
    sim = {}
    for law in ("exp", "gamma", "trial"):
        sim.update(C.simulate(cal, p, c, law, draws, rng))
    p1 = C.predict_chain(p)
    out = []
    for r in rows:
        f, k = r["failure"], r["kind"]
        v = [p1[(f, "P1 node")][k], sim[(f, "P2e")][k], sim[(f, "P2g")][k],
             sim[(f, "P2t")][k], r["observed"]]
        out.append({"failure": f, "kind": k, "P1": v[0], "P2e": v[1], "P2g": v[2], "P2t": v[3],
                    "observed": v[4], "half_width": (r["observed_hi"] - r["observed_lo"]) / 2,
                    **{name: v[i] - v[i + 1] for i, name in enumerate(STEPS)}})
    return out


# --- the report -----------------------------------------------------------------------

def _f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def _table(rows, out):
    names = ("calibration_mean",) + PREDICTORS
    heads = ("calib.", "P1 node", "P1 link", "P2g", "P2t")
    out.append(f"   {'failure':10s} {'kind':6s} {'n':>3s} {'loops':>5s}  {'observed (95%)':21s}"
               + "".join(f"{h:>10s}" for h in heads))
    for r in rows:
        cells = ""
        for n in names:
            inside = r["calibration_mean_inside"] if n == "calibration_mean" else r[f"{n} inside"]
            cells += f"{r[n]:9.3f}{'*' if inside else ' '}"
        out.append(f"   {r['failure']:10s} {r['kind']:6s} {r['n']:3d} {r['with_loop']:5d}  "
                   f"{_f(r['observed'])} ({_f(r['observed_lo'])}-{_f(r['observed_hi'])})  {cells}")
    out.append("   * inside the observed 95% interval; calib.: the calibration's own mean")


def _scores(rows, out):
    sc = scores(rows)
    out.append("   inside, of %d: " % next(iter(sc.values()))["of"] + ", ".join(
        f"{'calibration mean' if k == 'calibration_mean' else k} {v['inside']}"
        for k, v in sc.items()))
    out.append("   mean error, prediction minus observed (ms; relative): " + ", ".join(
        f"{'calib.' if k == 'calibration_mean' else k} {v['bias']:+.3f} ({v['rel']:+.0%})"
        for k, v in sc.items()))
    out.append("   mean absolute error (ms): " + ", ".join(
        f"{'calib.' if k == 'calibration_mean' else k} {v['mae']:.3f}" for k, v in sc.items()))


def report(eps, sets, cal, out) -> tuple[list[dict], list[dict]]:
    p = out.append
    rec = check_record()
    prov = sessions_after_record()
    p("Objective 1, step 9b: the evaluation against the predictions recorded before it")
    p("")
    p(f"Record: {RECORD}, added in {prov['record_commit']}, written {prov['record_written']}")
    for r in rec:
        p(f"   {r['file']:40s} sha256 {r['actual'][:16]}...  "
          f"{'matches the record' if r['ok'] else 'DIFFERS from the record ' + r['recorded'][:16]}")
    if not rec or not all(r["ok"] for r in rec):
        raise SystemExit("the recorded files differ from the record: no comparison")
    for s in prov["sessions"]:
        p(f"Session {s['header']}: code {s['commit']} (dirty: {s['dirty']}); descends from the "
          f"record's commit: {s['after_record']}")
    t0 = sorted(e.t0_epoch_s for e in eps if e.t0_epoch_s)
    if t0:
        fmt = lambda t: datetime.fromtimestamp(t, WAT).strftime("%Y-%m-%d %H:%M:%S WAT")
        p(f"   first episode's t0 {fmt(t0[0])}, last {fmt(t0[-1])}")
    kept = sets["kept"]
    flags = Counter(f for e in eps for f in e.flags)
    dist = disturbance(kept)
    p(f"Episodes: {len(eps)} run, {sum(e.status == 'ok' for e in eps)} completed, "
      f"{sum(bool(e.flags) for e in eps)} flagged ("
      + ", ".join(f"{k} {v}" for k, v in sorted(flags.items())) + f"), {len(kept)} kept")
    p(f"   disturbed among the kept: {dist['any']} (a probe over {C.PROBE_LATE_MS:g} ms late near "
      f"the failure {dist['probe']}, a stall-watch wait over {C.STALL_DISTURBED_MS:g} ms "
      f"{dist['stall']}, near a Wi-Fi change {dist['wifi']}; Wi-Fi changes listed: "
      f"{len(WIFI_CHANGES_S)})")
    p("   kept by failure: " + ", ".join(
        f"{f} {sum(e.failure == f for e in kept)}" for f in C.FAILURES))
    p("   t0 stamped late: " + str(sum(not e.t0_ok for e in eps))
      + "; without t0's clock time: " + str(sum(e.t0_epoch_s is None for e in eps)))

    preds = predictions()
    results = []
    for name in ("kept", "undisturbed", "disturbed", "with flagged"):
        group = sets[name]
        rows = compare(group, preds)
        nl = no_loop(group)
        results += [{"set": name, **r} for r in rows] + [{"set": name, **r} for r in nl]
        title = {"kept": "The comparison the record plans (kept episodes), ms",
                 "undisturbed": "Repeated without the disturbed episodes",
                 "disturbed": "The disturbed episodes alone",
                 "with flagged": "With the flagged episodes added"}[name]
        p("")
        p(f"{title}: {len(group)} episodes")
        _table(rows, out)
        if name != "disturbed":
            _scores(rows, out)
        p("   no loop predicted: " + "; ".join(
            f"{r['failure']} {r['with_loop']} of {r['n']} with a chain loop"
            + (f" (loop probability below {r['loop_probability_95']:.1%} at 95%)"
               if name == "kept" else "") for r in nl))

    p("")
    p("Beyond the record")
    p("")
    p("A  Allowing for the predictions' own uncertainty: prediction minus observed over the "
      "combined standard error, each read from its 95% interval (kept episodes; |z| > 1.96 marked)")
    kept_rows = compare(kept, preds)
    names = ("calibration_mean",) + PREDICTORS
    p(f"   {'failure':10s} {'kind':6s}" + "".join(
        f"{('calib.' if n == 'calibration_mean' else n):>10s}" for n in names))
    for r in kept_rows:
        p(f"   {r['failure']:10s} {r['kind']:6s}" + "".join(
            f"{r[n + ' z']:+9.2f}{'x' if abs(r[n + ' z']) > Z95 else ' '}" for n in names))
    p("   consistent, of 6: " + ", ".join(
        f"{'calibration mean' if n == 'calibration_mean' else n} "
        f"{sum(abs(r[n + ' z']) <= Z95 for r in kept_rows)}" for n in names))

    p("")
    p("B  Every loop's cycle against the model's cycles in R*_f(C) (all completed episodes)")
    oc = observed_cycles(eps)
    off = 0
    for (f, seg, cyc), n in sorted(oc.items(), key=lambda kv: (kv[0][0], kv[0][1], sorted(kv[0][2]))):
        kind = model_cycles(f).get(cyc)
        off += kind is None
        p(f"   {f:10s} {seg:9s} {'-'.join(sorted(cyc)):10s} {n:3d} episodes   "
          f"{kind or 'NOT A MODEL CYCLE'}")
    for f in C.FAILURES:
        if not any(k[0] == f for k in oc):
            mc = model_cycles(f)
            p(f"   {f:10s} no loop; model cycles: "
              + (", ".join(f"{'-'.join(sorted(c))} {k}" for c, k in mc.items()) or "none"))
    p(f"   loops on a cycle the model does not have: {off}")

    p("")
    p("C  Probes against the predicted loops (A9), kept episodes as in calibration")
    pr = probes(kept)
    t = pr["totals"]
    bf = pr["by_failure"]
    loops = sum(d.get("loops", 0) for d in bf.values())
    sent = sum(d.get("sent", 0) for d in bf.values())
    caught = sum(d.get("caught", 0) for d in bf.values())
    p(f"   loops predicted from the probe's routes {loops}; with a probe sent in them {sent}; "
      f"with one expiring in the loop's cycle {caught}")
    p(f"   probes sent in predicted loops {t['in_loop']}: expired in the cycle {t['te_in_loop']}, "
      f"lost {t['lost_in_loop']}, came back from the destination {t['delivered_in_loop']}")
    w = pr["where"]
    if t["delivered_in_loop"]:
        p(f"   came back, sent: before the window opened {w.get('before', 0)}, in its first ms "
          f"{w.get('first', 0)}, in its last ms {w.get('last', 0)}, further inside "
          f"{w.get('inside', 0)}")
    p(f"   other outcomes: expired outside a predicted cycle {t['te_elsewhere']}, lost before the "
      f"PLR detected the failure {t['lost_detection']}, lost on the way back {t['lost_reply']}, "
      f"lost on a repair {t['lost_repair']}, lost otherwise {t['lost']}, unreachable "
      f"{t['unreachable']}, not sent {t['errors']}")
    p("   by failure: predicted, probed, confirmed; not sent")
    for f, d in bf.items():
        p(f"     {f:10s} {d.get('loops', 0):4d} {d.get('sent', 0):4d} {d.get('caught', 0):4d}"
          f"   {d.get('errors', 0):4d}")
    for label, xs in (("expired outside a predicted cycle", pr["elsewhere"]),
                      ("lost on a repair or with no explanation", pr["rare"])):
        if xs:
            p(f"   {label} ({len(xs)}): " + "; ".join(xs))

    c, delta = calibration_constants()
    p("")
    p(f"D  The receipt clock's winner test on the kept evaluation episodes (item 4), with the "
      f"calibration's hop {c.hop:.3f} ms and reflood {c.reflood:.3f} ms")
    r4 = C.item4(kept, c)
    p(f"   {r4['steps']} receipts with two or more frontier routers ({r4['informative']} with "
      f"unequal sending neighbours); log-likelihood node {r4['ll']['node']:.1f}, link "
      f"{r4['ll']['link']:.1f}")
    for d, v in r4["by_degree"].items():
        p(f"     {d} sending neighbour(s): won {v['won']}, node form expects {v['node']:.1f}, "
          f"link form {v['link']:.1f}")
    for form in C.FORMS:
        x2, pv = r4["chi2"][form]
        p(f"     chi-square against the {form} form {x2:.1f}, p {pv:.2g}")
    dv = r4["deliverer"]
    p(f"   deliverer: the first sending neighbour {dv.get('first', 0)}, a later one "
      f"{dv.get('later', 0)}")
    p(f"   with the per-hop delays as measured (a floor near 0.15 ms and a long tail), each form "
      f"simulated ({CLOCK_SIM_EPISODES} episodes per failure) and scored the same way: wins over "
      f"the memoryless node-form expectation by sending neighbours (1 / 2 / 3), and the share of "
      f"informing copies from the first neighbour to send")
    for name, group in (("calibration", cal), ("evaluation", kept)):
        cs = clock_by_simulation(group, c)
        p(f"     {name:12s}" + "; ".join(
            f"{who} " + " / ".join(f"{cs[who]['ratio'].get(k, float('nan')):.2f}" for k in (1, 2, 3))
            + f", first {cs[who]['first_share']:.0%}" for who in ("testbed", "node", "link")))

    p("")
    p(f"E  The evaluation's delays beside the calibration's (kept episodes; descriptive, with "
      f"the calibration's constants and delta {delta:.2f} ms; not used in any prediction)")
    dc, de = delays(cal, c, delta), delays(kept, c, delta)
    p(f"   {'':52s} {'calibration':>24s} {'evaluation':>24s}")
    md = lambda d: f"{d['median']:.2f} ({d['q25']:.2f}-{d['q75']:.2f})" if d.get("n") else "-"
    mm = lambda d: f"{d['median']:.2f}, mean {d['mean']:.2f}, n={d['n']}" if d.get("n") else "-"
    p(f"   {'gamma, failing endpoint, after t0: median (IQR)':52s} {md(dc['gamma']):>24s} "
      f"{md(de['gamma']):>24s}")
    p(f"   {'receipt after the first origination':52s} {md(dc['receipts']['each']):>24s} "
      f"{md(de['receipts']['each']):>24s}")
    p(f"   {'last receipt after the first origination':52s} {md(dc['receipts']['last']):>24s} "
      f"{md(de['receipts']['last']):>24s}")
    for f in C.LOOPING:
        p(f"   {'PLR next hop receipt after PLR information, ' + f:52s} "
          f"{mm(dc['next_hop'].get(f, {})):>24s} {mm(de['next_hop'].get(f, {})):>24s}")
    p(f"   {'installation after information, outside endpoints':52s} {md(dc['others']):>24s} "
      f"{md(de['others']):>24s}")
    p(f"   {'  smallest; below the calibration delta':52s} "
      f"{'%.2f; %d' % (dc['others']['min'], dc['below_delta']):>24s} "
      f"{'%.2f; %d' % (de['others']['min'], de['below_delta']):>24s}")
    p(f"   {'  mean excess over delta':52s} {dc['excess_mean']:24.3f} {de['excess_mean']:24.3f}")
    p(f"   {'installation after information, endpoints':52s} {md(dc['endpoints']):>24s} "
      f"{md(de['endpoints']):>24s}")
    p(f"   {'A12: excess shared within a trial (ICC; p)':52s} "
      f"{'%.3f; %.2g' % (dc['icc']['icc'], dc['icc']['p']):>24s} "
      f"{'%.3f; %.2g' % (de['icc']['icc'], de['icc']['p']):>24s}")

    p("")
    p("F  Each changed router's installation after its information (ms, mean / median; "
      "kept episodes): the predictors give every one of them the same law")
    mc_, me_ = mover_delays(cal, c), mover_delays(kept, c)
    p(f"   {'failure':10s} {'router':7s} {'role':9s} {'calibration':>14s} {'evaluation':>14s}")
    for f in C.LOOPING:
        plr, _, nh = C.plr_and_next_hop(f)
        for v in C.walk_for(f).movers:
            role = "PLR" if v == plr else "next hop" if v == nh else ""
            a, b = mc_.get((f, v), []), me_.get((f, v), [])
            p(f"   {f:10s} {v:7s} {role:9s} "
              f"{'%.2f / %.2f' % (np.mean(a), np.median(a)) if a else '-':>14s} "
              f"{'%.2f / %.2f' % (np.mean(b), np.median(b)) if b else '-':>14s}")
    for f, a, b in (("DNVR-KSCY", "SNVA", "LOSA"), ("CHIN-IPLS", "IPLS", "ATLA")):
        gc, ge = gap(cal, c, f, a, b), gap(kept, c, f, a, b)
        p(f"   {f}: {b} after {a}, information {gc['info']:.3f} / {ge['info']:.3f} ms, "
          f"installation {gc['install']:.3f} / {ge['install']:.3f} ms; {a} installs first in "
          f"{gc['first_first']:.0%} / {ge['first_first']:.0%} (calibration / evaluation)")

    first = [e for e in kept if e.t0_epoch_s is not None and e.t0_epoch_s < NAT_RESTART_S]
    after = [e for e in kept if e.t0_epoch_s is not None and e.t0_epoch_s >= NAT_RESTART_S]
    span = lambda xs: f"{min(e.position for e in xs)}-{max(e.position for e in xs)}"
    when = datetime.fromtimestamp(NAT_RESTART_S, WAT).strftime("%H:%M:%S")
    p("")
    p(f"G  The host before and after the VMware NAT service's restart at {when} (host clock): "
      f"kept episodes of the evaluation by t0, and the calibration's sessions (mean loop time, "
      f"ms, and episodes)")
    benches = bench(OUT, SESSIONS + C.SESSIONS)
    parts = {f"evaluation {span(first)}": first, f"evaluation {span(after)}": after,
             "calibration session 1": [e for e in cal if e.session == 1],
             "calibration session 2": [e for e in cal if e.session == 2]}
    p(f"   {'part':24s} {'n':>4s} {'bench':>6s} {'stall':>6s}" + "".join(f"{f:>16s}" for f in C.LOOPING))
    for r in by_part(parts, benches):
        if r["part"] == "Kruskal-Wallis p":
            p(f"   {'Kruskal-Wallis p':24s} {'':18s}" + "".join(f"{_f(r[f], 2):>16s}" for f in C.LOOPING))
            continue
        p(f"   {r['part']:24s} {r['n']:4d} {r['bench_median']:6.2f} {r['stall_median']:6.2f}"
          + "".join(f"{_f(r[f][0]):>11s} ({r[f][1]:2d})" for f in C.LOOPING))
    p("   bench: the per-episode CPU benchmark (ms); stall: the stall watch's longest wait (ms); "
      "medians")

    p("")
    p(f"H  P1's error step by step, one assumption changed at a time (kept episodes; every "
      f"predictor fitted to the calibration only, {LADDER_DRAWS} simulated episodes each; ms; "
      f"a step is how much that assumption raises P1)")
    lad = ladder(cal, kept_rows)
    p(f"   {'failure':10s} {'kind':6s} {'P1':>6s} {'P2e':>6s} {'P2g':>6s} {'P2t':>6s} {'obs.':>6s}"
      f" {'(+-95%)':>8s} " + "".join(f"{n:>18s}" for n in STEPS))
    for r in lad:
        p(f"   {r['failure']:10s} {r['kind']:6s} {r['P1']:6.3f} {r['P2e']:6.3f} {r['P2g']:6.3f} "
          f"{r['P2t']:6.3f} {r['observed']:6.3f} {r['half_width']:8.3f} "
          + "".join(f"{r[n]:+18.3f}" for n in STEPS))
    p(f"   {'mean':17s} {'':41s}" + "".join(f"{np.mean([r[n] for r in lad]):+18.3f}" for n in STEPS))
    p("   P1 here is the recorded P1 node; P2g and P2t differ from the recorded ones by "
      "simulation noise only (more episodes, another stream)")
    return results, rec


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)

    eps = load()
    sets = C.subsets(eps)
    sets["disturbed"] = [e for e in sets["kept"] if e.disturbed]
    cal = C.subsets(C.load())["kept"]
    out: list[str] = []
    results, _ = report(eps, sets, cal, out)
    text = "\n".join(out) + "\n"
    print(text, end="")
    if not a.no_write:
        fields = list(dict.fromkeys(k for r in results for k in r))
        P.write_csv(OUT / "evaluation_results.csv", results, fieldnames=fields)
        P.write_text(OUT / "evaluation_report.txt", text, comment="#")
        print("\n  written  outputs/evaluation_results.csv  outputs/evaluation_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
