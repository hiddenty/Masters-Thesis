"""
The neighbour race: the analytic model of the thesis (Objectives 1 and 2),
the mitigation (Objective 3) and its comparison with existing ones on the
same races (Objective 4).

Structure (Objective 1). A microloop needs two neighbours u and v with
h+(u) = v and h-(v) = u. From u's installation to v's, u sends to v and v
sends back, so traffic that reaches the pair loops for max(θ_v - θ_u, 0).
On Abilene the pairs chain traffic can reach (both routers in R*_f(C)) are
one local pair at each of the four looping failures, the PLR and its new
next hop, and one remote pair, SNVA and LOSA, at DNVR-KSCY. A segment's loop
time is the sum over its pairs.

Timing (Objective 2; node clock, γ = δ = 0). θ_v = R_v + B_v with B_v ~
Exp(μ) the installation delay. A router hears of the failure Exp(λ) after its
first informed neighbour does; the failed link's endpoints know at 0.
κ = μ/λ. A mitigation that keeps u from switching to v for s longer (a shift
on u's side of the race) leaves, in units of 1/μ with s in units of 1/μ,

  local    [(1+κ)e^{-s} - 2κ³e^{-s/κ}] / (2(1-κ²))
           u the PLR (knows at 0), v one hop from it;
  remote   [(2+κ)e^{-s} - 3κ³e^{-s/κ}] / (4(1-κ²))
           u one hop from an endpoint, v hearing one hop after the first of
           u and another router one hop from an endpoint (half the time v
           hears through u, which is the local race; otherwise the race is
           between two Laplace differences).

At s = 0 these are 1.700 and 1.484 ms at the calibrated rates, and they equal
the two-set chain's local and remote exposure at every κ (tests/test_race.py).

The mitigations, each a shift on u's side of the pairs it acts on:
  rfc8333  local convergence delay η (RFC 8333): the PLR keeps its TI-LFA
           repair η after its own installation; the PLR's pairs, s = η;
  ofib     ordered FIB, MAX_FIB = M (RFC 6976): a router installs at
           T0 + H + rank·M; every pair, s = (rank_u - rank_v)·M, with H
           common and so out of every race;
  sr       SR micro-loop avoidance, C (draft-bashandy-rtgwg-segment-routing-
           uloop): a router whose next hop changes forwards on a loop-free
           segment list for C first; every pair, s = C.
  chained  chained delays, RFC 8333's delay carried to the remote pairs: each
           router in a loop pair delays its FIB update (the PLR on its repair)
           by η times the length of the longest chain of pairs below it, so
           that every pair's u installs η after its v; every pair, s = η.
           At DNVR-KSCY SNVA waits η and DNVR 2η (delays()).
  combined the thesis's mitigation (Objective 3): RFC 8333 at the PLR for
           the local pairs, and at the upstream router u of each remote pair
           an SR wrap for C from u's installation, so u leaves its old next
           hop on time but reaches v only C later; local s = η, remote s = C,
           one timer for both. The wrap is SR avoidance's temporary path at
           that router alone (wrap()).

Timer rules (κ < 1). For large s the slow term dominates, and the share of
the zero-shift loop time left is below c e^{-s}, with
  local   c   = (1+κ) / (1+κ-2κ³)    (1.084 at the calibrated κ)
  remote  c_r = (2+κ) / (2+κ-3κ³)    (1.072)
so a timer (1/μ) ln(c/ε) leaves at most a share ε (timer_rule()).

    python src/race.py    report; outputs/race_compare.csv, outputs/race_report.txt
"""

from __future__ import annotations

import io
import math
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

import numpy as np

import calibrate as C
import capture_parse as CP
import evaluate as E
import objective2_two_set as O2
import provenance as P
import two_set as TS

OUT = Path(__file__).resolve().parent.parent / "outputs"
ALGORITHMS = ("none", "rfc8333", "ofib", "sr", "chained", "combined")
NAMES = {"none": "no mitigation", "rfc8333": "RFC 8333 local delay",
         "ofib": "RFC 6976 oFIB", "sr": "SR avoidance (draft-bashandy)",
         "chained": "chained delays", "combined": "RFC 8333 + remote wrap"}
TIMERS_MS = (1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)
TARGET = 0.99
OCNOS_FIB_DELAY_MS = 1500.0       # OcNOS SR micro-loop avoidance, default fib-delay


# --- the two races -----------------------------------------------------------

def local(kappa: float, s: float = 0.0) -> float:
    """μE[max(θ_v - θ_u - s, 0)] for the local pair; s in units of 1/μ."""
    k = float(kappa)
    if abs(k - 1) < 1e-9:
        return math.exp(-s) * (1.25 + s / 2)
    return ((1 + k) * math.exp(-s) - 2 * k ** 3 * math.exp(-s / k)) / (2 * (1 - k * k))


def remote(kappa: float, s: float = 0.0) -> float:
    """μE[max(θ_v - θ_u - s, 0)] for the remote pair; s in units of 1/μ."""
    k = float(kappa)
    if abs(k - 1) < 1e-9:
        return math.exp(-s) * (1 + 3 * s / 8)
    return ((2 + k) * math.exp(-s) - 3 * k ** 3 * math.exp(-s / k)) / (4 * (1 - k * k))


def p_local(kappa: float) -> float:
    """P(the local pair loops) = P(θ_u < θ_v)."""
    return 1 - 1 / (2 * (1 + float(kappa)))


def p_remote(kappa: float) -> float:
    return (p_local(kappa) + 0.5) / 2


RACE = {"local": local, "remote": remote}


def rule_constant(kind: str, kappa: float) -> float:
    """c in the timer rule: for κ < 1 the share of the zero-shift loop time
    left at shift s is at most c e^{-μs} (the dropped term is negative)."""
    k = float(kappa)
    if not 0 < k < 1:
        raise ValueError("the rule's slow term is e^{-μs} only for κ < 1")
    if kind == "local":
        return (1 + k) / (1 + k - 2 * k ** 3)
    if kind == "remote":
        return (2 + k) / (2 + k - 3 * k ** 3)
    raise ValueError(kind)


def timer_rule(kind: str, kappa: float, mu: float, target: float = TARGET) -> float:
    """The timer (ms) that leaves at most 1 - target of the pair's loop time:
    (1/μ) ln(c / (1 - target))."""
    return math.log(rule_constant(kind, kappa) / (1 - target)) / mu


# --- the pairs on Abilene ----------------------------------------------------

@lru_cache(maxsize=None)
def pairs(failure: str) -> tuple:
    """(u, v, kind) for every pair chain traffic can reach."""
    w = C.walk_for(failure)
    if w is None:
        return ()
    R = TS.context(failure).R
    out = []
    for u in w.movers:
        v = w.post[u]
        if v in w.movers and w.pre[v] == u and {u, v} <= R:
            out.append((u, v, "local" if u in w.plrs else "remote"))
    return tuple(out)


@lru_cache(maxsize=None)
def ranks(failure: str) -> dict:
    """RFC 6976 ranks: in rSPT_old rooted at the far endpoint Y, the depth in
    hops of each router's branch below it, for the routers whose path to Y
    crosses the failed link from the PLR."""
    plr = C.plr_and_next_hop(failure)[0]
    s, t = failure.split("-")
    y = t if plr == s else s
    pre = CP.next_hops(C.graph(), y, "weight")

    def through(v):
        while v != y:
            if v == plr:
                return True
            v = pre[v]
        return False

    branch = {v for v in C.graph() if v != y and through(v)}
    kids = {v: [u for u in branch if pre[u] == v] for v in branch}

    def depth(v):
        return 1 + max(map(depth, kids[v])) if kids[v] else 0

    return {v: depth(v) for v in branch}


@lru_cache(maxsize=None)
def depths(failure: str) -> dict:
    """For chained delays: each router's longest chain of loop pairs below
    it (u -> v -> ...), 0 for a router that is never a pair's u."""
    down = {}
    for u, v, _ in pairs(failure):
        down.setdefault(u, []).append(v)

    def depth(x):
        return 1 + max(map(depth, down[x])) if x in down else 0

    nodes = {x for p in pairs(failure) for x in p[:2]}
    return {x: depth(x) for x in nodes}


def delays(failure: str, value_ms: float) -> dict:
    """Chained delays: each pair router's FIB delay, ms."""
    return {x: d * value_ms for x, d in depths(failure).items()}


def shift(failure: str, algorithm: str, value_ms: float, pair: tuple) -> float:
    """The shift (ms) an algorithm puts on u's side of a pair."""
    u, v, kind = pair
    if algorithm == "none":
        return 0.0
    if algorithm == "rfc8333":
        return value_ms if kind == "local" else 0.0
    if algorithm == "ofib":
        r = ranks(failure)
        return (r[u] - r[v]) * value_ms
    if algorithm in ("sr", "combined"):
        return value_ms
    if algorithm == "chained":
        D = delays(failure, value_ms)
        return D[u] - D[v]
    raise ValueError(algorithm)


# --- the analytic comparison -------------------------------------------------

def analytic(failure: str, algorithm: str, value_ms: float, kappa: float, mu: float) -> dict:
    """E[X] in ms, by kind and in all, under an algorithm."""
    out = {"local": 0.0, "remote": 0.0}
    for p in pairs(failure):
        out[p[2]] += RACE[p[2]](kappa, shift(failure, algorithm, value_ms, p) * mu) / mu
    out["any"] = out["local"] + out["remote"]
    return out


def design(algorithm: str, kappa: float, mu: float, target: float = TARGET) -> float:
    """The shortest network-wide timer (ms) that leaves at most 1 - target of
    the zero-timer exposure the algorithm acts on, at every looping failure."""
    def left(x, f):
        e0 = analytic(f, "none", 0, kappa, mu)
        acts = [p for p in pairs(f) if shift(f, algorithm, 1.0, p) > 0]
        base = sum(RACE[p[2]](kappa, 0) / mu for p in acts)
        now = sum(RACE[p[2]](kappa, shift(f, algorithm, x, p) * mu) / mu for p in acts)
        return now - (1 - target) * base if e0["any"] else 0.0
    worst = 0.0
    for f in C.LOOPING:
        lo, hi = 0.0, 1.0
        while left(hi, f) > 0:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if left(mid, f) > 0 else (lo, mid)
        worst = max(worst, hi)
    return worst


def costs(failure: str, algorithm: str, value_ms: float) -> dict:
    """What the algorithm costs at one failure: the PLR's extra time on its
    repair, how much later the last router reaches its final route, and the
    routers that must run it. ofib also waits a hold-down H, not counted."""
    plr = C.plr_and_next_hop(failure)[0]
    w = C.walk_for(failure)
    if algorithm == "none":
        return {"plr_extra_ms": 0.0, "final_later_ms": 0.0, "routers": 0}
    if algorithm == "rfc8333":
        return {"plr_extra_ms": value_ms, "final_later_ms": value_ms, "routers": 1}
    if algorithm == "ofib":
        r = ranks(failure)
        return {"plr_extra_ms": r[plr] * value_ms, "final_later_ms": max(r.values()) * value_ms,
                "routers": len(C.graph())}
    if algorithm == "chained":
        D = delays(failure, value_ms)
        return {"plr_extra_ms": D[plr], "final_later_ms": max(D.values()),
                "routers": sum(1 for x in D.values() if x > 0)}
    if algorithm == "combined":
        upstream = {u for u, _, kind in pairs(failure) if kind == "remote"}
        return {"plr_extra_ms": value_ms, "final_later_ms": value_ms, "routers": 1 + len(upstream)}
    return {"plr_extra_ms": value_ms, "final_later_ms": value_ms, "routers": len(w.movers)}


def wrap(failure: str, u: str) -> list[str]:
    """The combined algorithm's wrap at u, the upstream router of a remote
    pair: SR avoidance's temporary path at u (segment_list), less the
    destination when the last segment before it is a node, whose
    decapsulation SID (End.DT6) hands the packet back to the main table on
    a route the failure does not change."""
    segs = segment_list(failure, u)
    w = C.walk_for(failure)
    if len(segs) > 1 and segs[-1] == w.dst and ">" not in segs[-2]:
        return segs[:-1]
    return segs


# --- SR avoidance's temporary paths -----------------------------------------

def segment_list(failure: str, u: str) -> list[str]:
    """u's post-convergence path to the segment's destination as node
    segments whose routes are the same before and after the failure, so that
    no router's convergence changes where they lead; an adjacency segment
    'a>b' where no node segment covers a link. Greedy, longest stable reach."""
    w = C.walk_for(failure)
    G, Gf = C.graph(), C.post_failure_graph(failure)
    path, v = [u], u
    while v != w.dst:
        v = w.post[v]
        path.append(v)
    segs, i = [], 0
    while i < len(path) - 1:
        a, j = path[i], i
        for k in range(len(path) - 1, i, -1):
            q = path[k]
            old, new = CP.next_hops(G, q, "weight"), CP.next_hops(Gf, q, "weight")
            x, ok = a, True
            for z in path[i + 1:k + 1]:
                if old[x] != z or new[x] != z:
                    ok = False
                    break
                x = z
            if ok:
                j = k
                break
        if j == i:
            segs.append(f"{a}>{path[i + 1]}")
            i += 1
        else:
            segs.append(path[j])
            i = j
    return segs


# --- the replay on the testbed's episodes ------------------------------------

def thetas(episodes, failure: str) -> list[dict]:
    """Each mover's installation time, in ms, of its route to the segment's
    destination (the route the race is about), episode by episode."""
    w = C.walk_for(failure)
    out = []
    for e in episodes:
        if e.failure != failure:
            continue
        th = {v: C._ms(e.rows[v].get(f"install_{w.dst}_us")) if v in e.rows else None
              for v in w.movers}
        if all(x is not None for x in th.values()):
            out.append(th)
    return out


def episode_exposure(failure: str, algorithm: str, value_ms: float, th: dict) -> dict:
    out = {"local": 0.0, "remote": 0.0}
    for p in pairs(failure):
        u, v, kind = p
        out[kind] += max(th[v] - th[u] - shift(failure, algorithm, value_ms, p), 0.0)
    out["any"] = out["local"] + out["remote"]
    return out


def replay(episodes, failure: str, algorithm: str, value_ms: float, rng) -> dict:
    vals = [episode_exposure(failure, algorithm, value_ms, th) for th in thetas(episodes, failure)]
    row = {"episodes": len(vals)}
    for k in ("any", "local", "remote"):
        m, lo, hi = C.mean_ci([v[k] for v in vals], rng, 4000)
        row.update({f"{k}_ms": m, f"{k}_lo": lo, f"{k}_hi": hi})
    row["looping_share"] = float(np.mean([v["any"] > 0 for v in vals]))
    return row


def convergence_ms(episodes) -> float:
    """The longest time from detection to the last installation in any
    episode: RFC 8333's sizing ("the maximum IGP convergence time observed")."""
    return max(max(C._ms(r["theta_us"]) for r in e.rows.values() if r.get("theta_us") not in (None, ""))
               for e in episodes)


def fib_update_ms(episodes) -> float:
    """The longest time a router took from information to installation:
    RFC 6976's MAX_FIB."""
    return max(C._ms(r["theta_after_info_us"]) for e in episodes for r in e.rows.values()
               if r.get("theta_after_info_us") not in (None, ""))


# --- the report --------------------------------------------------------------

def report(par: dict, cal, ev) -> tuple[str, list[dict]]:
    mu, k = par["mu"], par["kappa_node"]
    rng = np.random.default_rng(C.SEED)
    rows = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"The neighbour race at mu {mu:.4f}/ms (1/mu {1 / mu:.2f} ms), kappa {k:.4f} (node clock)\n")
        print("A. The pairs, and the race against the two-set chain")
        for f in C.LOOPING:
            r = ranks(f)
            print(f"  {f:10s} " + "; ".join(f"{u}->{v} {kind} (oFIB ranks {r[u]}, {r[v]})"
                                            for u, v, kind in pairs(f)))
        worst = 0.0
        for kk in (0.1, 0.25, k, 0.5, 2.0, 5.0):
            for f in C.LOOPING:
                e = TS.exposure(TS.context(f), "node", kk)
                a = analytic(f, "none", 0, kk, 1.0)
                worst = max(worst, abs(float(e["local"]) - a["local"]), abs(float(e["remote"]) - a["remote"]))
        print(f"  largest difference from the chain over kappa 0.1-5 and the four failures: {worst:.1e} (units of 1/mu)")

        print("\nB. Exposure without mitigation: the race against the testbed (ms; 95% interval)")
        print(f"  race: local {local(k) / mu:.3f}, remote {remote(k) / mu:.3f}; "
              f"P(loop) local {p_local(k):.3f}, remote {p_remote(k):.3f}")
        for f in C.LOOPING:
            a = analytic(f, "none", 0, k, mu)
            line = f"  {f:10s} race {a['any']:.3f}"
            for name, eps in (("calibration", cal), ("evaluation", ev)):
                r = replay(eps, f, "none", 0, rng)
                line += (f" | {name} {r['any_ms']:.3f} ({r['any_lo']:.3f}-{r['any_hi']:.3f}), "
                         f"looped {r['looping_share']:.2f}, n={r['episodes']}")
            print(line)

        conv, maxfib = convergence_ms(cal), fib_update_ms(cal)
        sized = {a: design(a, k, mu) for a in ALGORITHMS[1:]}
        print(f"\nC. Each algorithm at its standard sizing and at the race's ({TARGET:.0%} of what it acts on)")
        print(f"  standard: RFC 8333 the longest convergence observed in calibration, {conv:.1f} ms; "
              f"RFC 6976 MAX_FIB the longest FIB update, {maxfib:.1f} ms; SR the OcNOS default "
              f"fib-delay, {OCNOS_FIB_DELAY_MS:.0f} ms")
        print("  race: " + ", ".join(f"{a} {x:.2f} ms" for a, x in sized.items()))
        std = {"rfc8333": conv, "ofib": maxfib, "sr": OCNOS_FIB_DELAY_MS}
        for label, setting in (("standard", std), ("race", sized)):
            for a in ALGORITHMS[1:]:
                if label == "standard" and a not in std:
                    continue        # no standard sizing: the race's only
                for f in C.LOOPING:
                    an, c = analytic(f, a, setting[a], k, mu), costs(f, a, setting[a])
                    e0 = analytic(f, "none", 0, k, mu)["any"]
                    rows.append({"table": "sized", "sizing": label, "algorithm": a, "timer_ms": setting[a],
                                 "failure": f, "race_ms": an["any"], "race_left": an["any"] / e0, **c})
        print(f"  {'algorithm':30s} {'sizing':8s} {'timer':>8s}  " + "  ".join(f"{f:>22s}" for f in C.LOOPING))
        for label in ("standard", "race"):
            for a in ALGORITHMS[1:]:
                if label == "standard" and a not in std:
                    continue
                rs = [r for r in rows if r["table"] == "sized" and r["sizing"] == label and r["algorithm"] == a]
                print(f"  {NAMES[a]:30s} {label:8s} {rs[0]['timer_ms']:7.2f}  " + "  ".join(
                    f"{r['race_left']:5.1%} left, PLR +{r['plr_extra_ms']:6.1f}" for r in rs))
        print("  (left: share of the zero-timer exposure; PLR +: its extra time on the repair, ms)")
        print("  routers that must run it: RFC 8333 the PLR; SR every router whose next hop changes "
              "(" + ", ".join(f"{f} {costs(f, 'sr', 1)['routers']}" for f in C.LOOPING)
              + "); oFIB all, with MAX_FIB agreed network-wide; RFC 8333 + remote wrap the PLR and "
              "the upstream router of each remote pair (" + ", ".join(
                  f"{f} {costs(f, 'combined', 1)['routers']}" for f in C.LOOPING) + "); chained delays the "
              "routers of the loop pairs (" + ", ".join(f"{f} {costs(f, 'chained', 1)['routers']}" for f in C.LOOPING) + ")")
        print(f"  timer rules: local c {rule_constant('local', k):.3f}, {timer_rule('local', k, mu):.2f} ms; "
              f"remote c_r {rule_constant('remote', k):.3f}, {timer_rule('remote', k, mu):.2f} ms "
              f"(for {TARGET:.0%})")
        print("  last router on its final route later by: RFC 8333 and SR the timer; oFIB "
              + ", ".join(f"{f} {max(ranks(f).values())}" for f in C.LOOPING) + " x MAX_FIB, plus H")

        print("\nD. SR avoidance's temporary paths (node segments stable through the convergence)")
        for f in C.LOOPING:
            w = C.walk_for(f)
            print(f"  {f:10s} " + "; ".join(f"{u}: {' '.join(segment_list(f, u))}" for u in w.movers))
        print("  the combined algorithm's wraps, at the upstream router of each remote pair:")
        for f in C.LOOPING:
            for u, v, kind in pairs(f):
                if kind == "remote":
                    print(f"  {f:10s} {u}: {' '.join(wrap(f, u))} (decapsulated there; remote pair {u}->{v})")

        print("\nE. The testbed replayed: each algorithm's shifts on the measured installation times")
        print("   (mean loop time, ms; share of the episodes that loop)")
        for name, eps in (("calibration", cal), ("evaluation", ev)):
            print(f"  {name}")
            for f in C.LOOPING:
                for a in ALGORITHMS:
                    vals = (0.0,) if a == "none" else TIMERS_MS + (sized[a],)
                    line = f"    {f:10s} {NAMES[a]:30s}"
                    for x in vals:
                        r = replay(eps, f, a, x, rng)
                        an = analytic(f, a, x, k, mu)
                        rows.append({"table": "replay", "set": name, "algorithm": a, "timer_ms": x,
                                     "failure": f, **r, "race_ms": an["any"], **costs(f, a, x)})
                        line += f"  {x:g}: {r['any_ms']:.3f} ({r['looping_share']:.2f})"
                    print(line)
        print("\n  at an equal extra time on the repair at the PLR, d (oFIB's MAX_FIB = d / rank of the PLR;"
              " chained delays' eta = d / the PLR's depth):")
        for d in (4.0, 8.0, 12.0):
            line = f"    d {d:4.1f} ms  "
            for f in C.LOOPING:
                plr = C.plr_and_next_hop(f)[0]
                per = {"ofib": ranks(f)[plr], "chained": depths(f)[plr]}
                vals = {a: replay(ev, f, a, d / per.get(a, 1), rng)["any_ms"]
                        for a in ALGORITHMS[1:]}
                line += f" {f}: " + "/".join(f"{vals[a]:.3f}" for a in ALGORITHMS[1:])
            print(line + "   (evaluation; " + " / ".join(NAMES[a] for a in ALGORITHMS[1:]) + ")")
    return buf.getvalue(), rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    cal, ev = C.subsets(C.load())["kept"], C.subsets(E.load())["kept"]
    text, rows = report(O2.calibrated(), cal, ev)
    print(text, end="")
    if not a.no_write:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        P.write_csv(OUT / "race_compare.csv", rows, fields)
        P.write_text(OUT / "race_report.txt", text, comment="#")
        print("\n  written  outputs/race_compare.csv  outputs/race_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
