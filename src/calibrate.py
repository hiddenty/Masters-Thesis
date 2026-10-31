"""
Step 9 of Objective 1: calibration of the two-set model on attempt 2 of the
calibration campaign (positions 1-360), in the order of the specification
(draft 3, section 5) and the trial protocol (claude/o1-trial-protocol.md).

  1  gamma at each endpoint, and the detection skew (A3)
  2  kappa = mu / lambda: lambda from receipt gaps scaled by the exit rate of
     the informed state they occur in (node and link forms); mu and delta
     from installation delays after information
  3  the receipt delay of each PLR's new next hop, on its own
  4  the receipt clock: which frontier router is informed next, and which
     neighbour's copy informs it
  5  the installation-delay law, and dependence within a trial (A12)
  6  delta by router, and the per-route test of atomic installation (A8, A10)
  7  exposure predicted on held-out calibration trials

Input: the campaign's episode logs and episode_events' CSVs, committed on the
VM (63e5696, c79202f). Choices fixed here before the estimates were made:

- Kept: status ok and no flag (the protocol).
- Disturbed: session 1's positions 29-35 and 70-71 (within about a minute of
  the host's Wi-Fi disconnecting at 00:09:08 and reconnecting at 00:22:19,
  placed by the session's pace), a probe more than 5 ms late near the
  failure, or a stall-watch wait over 8 ms. Every estimate is repeated
  without them, and with the flagged episodes added; a move larger than the
  half-width of the estimate's 95% interval is material (protocol, 13 Oct).
- Times measured from t0 leave out an episode whose t0 is stamped late.
- An endpoint's information time is the earlier of its own first
  transmission and the arrival of the other endpoint's LSP. The CSVs do not
  hold that arrival; it is bounded from the endpoint's neighbours: a
  neighbour first informed by the other endpoint's LSP relays it to the
  endpoint one hop after its reflood, and a neighbour that received the
  other endpoint's LSP from this endpoint got it one hop after the endpoint
  had it. The hop is the median receipt delay over a router-to-router hop.
- A router joins the sending set at its reflood (receipt when no reflood is
  logged); an endpoint at its own first transmission, or one median reflood
  delay after the other endpoint's LSP reached it, whichever is earlier.
- delta is the smallest installation delay of the routers outside the
  endpoints (whose information time is measured, not bounded), and mu the
  unbiased rate of their excess over it.
- Held-out prediction: trials with even numbers are fitted and odd ones
  predicted.
- Predictors: P1, the specification's chain at the fitted kappa, node and
  link forms, in units of 1/mu; P2, the measured information times of
  resampled fitted episodes with installation delays delta + an
  exponential (P2e) or a gamma (P2g) excess fitted to the same episodes;
  P3, the fitted episodes' own mean exposure.

All times in the CSVs are integer microseconds after t0; here milliseconds.

    python src/calibrate.py     report; outputs/calibration_*.csv, evaluation_plan.csv
"""

from __future__ import annotations

import csv
import re
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import stats

import capture_parse as CP
import episode_events as EE
import install_race as IR
import paths
import provenance as P
import testbed as TB
import topology as T
import two_set as TS

ROOT = Path(__file__).resolve().parent.parent
OUT = paths.OUT            # study/outputs under THESIS_DATA=study (src/paths.py)
CAPTURE = paths.CAPTURE

SESSIONS = (                # the pilot's calibration; the study's are found by phase_sessions()
    # (session, first position, episode log, events, segments, timers)
    (1, 1, "episodes-calibration.csv", "calibration_events.csv",
     "calibration_events_segments.csv", "calibration_timers.csv"),
    (2, 181, "episodes-calibration-from-181.csv", "calibration_events_from_181.csv",
     "calibration_events_from_181_segments.csv", "calibration_timers_from_181.csv"),
)
LOOPING = ("LOSA-SNVA", "DNVR-KSCY", "IPLS-KSCY", "CHIN-IPLS")
FAILURES = LOOPING + ("DNVR-SNVA", "ATLA-WASH", "NYCM-WASH")
KINDS = ("any", "local", "remote")
FORMS = ("node", "link")
T0_LATE_US = EE.T0_LATE_US
PROBE_LATE_MS = 5.0
STALL_DISTURBED_MS = 8.0
WIFI_POSITIONS = frozenset(range(29, 36)) | {70, 71}
if paths.STUDY:             # the pilot's Wi-Fi changes below are the pilot's own
    WIFI_POSITIONS = frozenset()
# The host's Wi-Fi changes during the calibration (WLAN-AutoConfig 8003 and
# 8001, 13 Oct 2026 00:09:08 and 00:22:19 WAT), in UTC epoch seconds; an
# episode whose t0 lies within WIFI_WINDOW_S of one is disturbed when the
# CSVs carry t0's clock time (t0_epoch_us), and by position otherwise.
WIFI_CHANGES_S = () if paths.STUDY else (1791846548, 1791847339)
WIFI_WINDOW_S = 60
EVAL_REL, EVAL_Z, EVAL_CAP, EVAL_OTHER = 0.25, 1.96, 100, 20
SEED = 20261014
PARAMS = ("lambda_node", "lambda_link", "delta", "mu", "kappa_node", "kappa_link",
          "gamma_shape", "gamma_scale", "icc", "trial_var", "trial_shape", "trial_scale")
LAWS = {"exp": "P2e", "gamma": "P2g", "trial": "P2t"}


def _rows(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#!")))


def _ms(v):
    return None if v in (None, "") else int(v) / 1000.0


# --- the episodes -------------------------------------------------------------------

@dataclass
class Episode:
    session: int
    position: int
    failure: str
    trial: int
    status: str
    flags: tuple
    stall_ms: float | None
    probe_late_ms: float | None
    t0_late_ms: float
    rows: dict = field(default_factory=dict)        # router -> episode_events row
    segments: list = field(default_factory=list)    # episode_events segment rows

    @property
    def kept(self) -> bool:
        return self.status == "ok" and not self.flags

    @property
    def t0_epoch_s(self) -> float | None:
        v = next(iter(self.rows.values()), {}).get("t0_epoch_us")
        return int(v) / 1e6 if v not in (None, "") else None

    @property
    def near_wifi(self) -> bool:
        t = self.t0_epoch_s
        if t is None:
            return self.session == 1 and self.position in WIFI_POSITIONS
        return any(abs(t - w) <= WIFI_WINDOW_S for w in WIFI_CHANGES_S)

    @property
    def disturbed(self) -> bool:
        return (self.near_wifi
                or (self.probe_late_ms or 0.0) > PROBE_LATE_MS
                or (self.stall_ms or 0.0) > STALL_DISTURBED_MS)

    @property
    def t0_ok(self) -> bool:
        return self.t0_late_ms * 1000 <= T0_LATE_US

    @property
    def endpoints(self) -> tuple[str, str]:
        s = next(v for v, r in self.rows.items() if r["role"] == "failing endpoint")
        t = next(v for v, r in self.rows.items() if r["role"] == "peer endpoint")
        return s, t

    def exposure(self) -> dict:
        """Chain loop time in ms (any, local, remote), summed over segments:
        no episode loops on two segments."""
        out = {k: 0.0 for k in KINDS}
        for g in self.segments:
            for k, col in (("any", "loop_us"), ("local", "local_us"), ("remote", "remote_us")):
                out[k] += _ms(g[col]) or 0.0
        return out


def phase_sessions(phase: str, outputs: Path = OUT) -> tuple:
    """A study phase's sessions in plan order: episodes-<phase>.csv, then each
    resumed run's episodes-<phase>-from-NNN.csv. They share the phase's events,
    segments and timers files, which are made from every capture of the phase
    and looked up by (failure, trial)."""
    found = []
    first = outputs / f"episodes-{phase}.csv"
    if first.exists():
        found.append((1, first.name))
    for path in outputs.glob(f"episodes-{phase}-from-*.csv"):
        m = re.fullmatch(rf"episodes-{re.escape(phase)}-from-(\d+)\.csv", path.name)
        if m:
            found.append((int(m.group(1)), path.name))
    return tuple((i, start, name, f"{phase}_events.csv", f"{phase}_events_segments.csv",
                  f"{phase}_timers.csv") for i, (start, name) in enumerate(sorted(found), 1))


def load(outputs: Path = OUT, sessions=None) -> list[Episode]:
    if sessions is None:
        sessions = phase_sessions("calibration", outputs) if paths.STUDY else SESSIONS
    episodes = []
    for session, first, ep_csv, ev_csv, sg_csv, tm_csv in sessions:
        timers = {(r["failure"], int(r["trial"])): r for r in _rows(outputs / tm_csv)}
        events = defaultdict(dict)
        for r in _rows(outputs / ev_csv):
            events[(r["failure"], int(r["trial"]))][r["router"]] = r
        segs = defaultdict(list)
        for r in _rows(outputs / sg_csv):
            segs[(r["failure"], int(r["trial"]))].append(r)
        for i, r in enumerate(_rows(outputs / ep_csv)):
            k = (r["failure"], int(r["trial"]))
            tm = timers.get(k, {})
            rows = events.get(k, {})
            any_row = next(iter(rows.values()), {})
            episodes.append(Episode(
                session=session, position=first + i, failure=k[0], trial=k[1],
                status=r["status"], flags=tuple(f for f in r["flags"].split(";") if f),
                stall_ms=float(r["stall_ms"]) if r.get("stall_ms") else None,
                probe_late_ms=(float(tm["probe_excess_max_near_ms"])
                               if tm.get("probe_excess_max_near_ms") else None),
                t0_late_ms=_ms(any_row.get("t0_late_us")) or 0.0,
                rows=rows, segments=segs.get(k, [])))
    return episodes


def subsets(episodes) -> dict[str, list[Episode]]:
    """The main set and the two the protocol's check compares it with."""
    done = [e for e in episodes if e.status == "ok" and e.rows]
    kept = [e for e in done if e.kept]
    return {"kept": kept, "undisturbed": [e for e in kept if not e.disturbed],
            "with flagged": done}


# --- summaries ------------------------------------------------------------------------

def describe(xs) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {"n": 0}
    q = lambda p: float(np.percentile(xs, p))
    return {"n": len(xs), "min": xs[0], "q25": q(25), "median": q(50), "q75": q(75),
            "max": xs[-1], "mean": float(np.mean(xs)),
            "sd": float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0}


def fmt(d: dict, digits: int = 2) -> str:
    if not d.get("n"):
        return "n=0"
    f = lambda x: f"{x:.{digits}f}"
    return (f"median {f(d['median'])} (IQR {f(d['q25'])}-{f(d['q75'])}, "
            f"range {f(d['min'])}-{f(d['max'])}), mean {f(d['mean'])}, n={d['n']}")


# --- topology helpers -------------------------------------------------------------------

@lru_cache(maxsize=None)
def graph() -> nx.Graph:
    return T.load_graph()


@lru_cache(maxsize=None)
def post_failure_graph(failure: str) -> nx.Graph:
    s, t = failure.split("-")
    return T.post_failure(graph(), s, t)


@lru_cache(maxsize=None)
def interface_map() -> dict:
    return TB.interface_map(graph())


def delivered_by(row: dict) -> str | None:
    """The neighbour whose copy first informed this router."""
    return interface_map()[row["router"]].get(row["receipt_iface"])


# --- information and sending times ----------------------------------------------------------

def hop_delays(episodes) -> list[float]:
    """Receipt minus the delivering neighbour's reflood, over router-to-router
    hops (neither end an endpoint)."""
    out = []
    for ep in episodes:
        s, t = ep.endpoints
        for y, r in ep.rows.items():
            if y in (s, t) or not r["receipt_us"]:
                continue
            z = delivered_by(r)
            if z is None or z in (s, t) or not ep.rows[z]["reflood_us"]:
                continue
            out.append(_ms(r["receipt_us"]) - _ms(ep.rows[z]["reflood_us"]))
    return out


def reflood_delays(episodes) -> list[float]:
    return [_ms(r["reflood_us"]) - _ms(r["receipt_us"])
            for ep in episodes for r in ep.rows.values()
            if r["receipt_us"] and r["reflood_us"]]


def partner_arrival(ep: Episode, e: str, hop: float) -> float | None:
    """Upper bound on when endpoint e had the other endpoint's LSP, from its
    neighbours in G' (see the module's docstring); None when no neighbour
    shows it."""
    s, t = ep.endpoints
    q = t if e == s else s
    best = None
    for z in post_failure_graph(ep.failure)[e]:
        r = ep.rows[z]
        if r["receipt_from"] != q:
            continue
        cands = []
        if r["reflood_us"]:
            cands.append(_ms(r["reflood_us"]) + hop)
        if delivered_by(r) == e and r["receipt_us"]:
            cands.append(_ms(r["receipt_us"]) - hop)
        for c in cands:
            best = c if best is None else min(best, c)
    return best


def information_times(ep: Episode, hop: float) -> dict[str, float] | None:
    """Each router's information time: receipt, or at an endpoint the earlier
    of its own first transmission and the other endpoint's LSP. None when a
    receipt or a transmission is missing."""
    s, t = ep.endpoints
    info = {}
    for v, r in ep.rows.items():
        if v in (s, t):
            o = _ms(r["origination_us"])
            if o is None:
                return None
            if "info_us" in r:              # read again with the partner's receipt (router_log)
                info[v] = _ms(r["info_us"]) if r["info_us"] else o
                continue
            a = partner_arrival(ep, v, hop)
            info[v] = o if a is None else min(o, a)
        else:
            x = _ms(r["receipt_us"])
            if x is None:
                return None
            info[v] = x
    return info


def sending_times(ep: Episode, hop: float, reflood: float) -> dict[str, float] | None:
    s, t = ep.endpoints
    src = {}
    for v, r in ep.rows.items():
        if v in (s, t):
            o = _ms(r["origination_us"])
            if o is None:
                return None
            if "partner_relay_us" in r:     # the endpoint's relay of the other's LSP, logged
                relay = _ms(r["partner_relay_us"])
                src[v] = o if relay is None else min(o, relay)
                continue
            a = partner_arrival(ep, v, hop)
            src[v] = o if a is None else min(o, a + reflood)
        else:
            x, y = _ms(r["receipt_us"]), _ms(r["reflood_us"])
            if x is None:
                return None
            src[v] = x if y is None else y
    return src


@dataclass
class Fit:
    """Constants the estimators share, from the fitting episodes."""
    hop: float
    reflood: float


def constants(episodes) -> Fit:
    return Fit(hop=float(np.median(hop_delays(episodes))),
               reflood=float(np.median(reflood_delays(episodes))))


# --- item 1: gamma and the detection skew ----------------------------------------------

def item1(episodes) -> dict:
    out = defaultdict(list)
    for ep in episodes:
        s, t = ep.endpoints
        rs, rt = ep.rows[s], ep.rows[t]
        o_s, o_t = _ms(rs["origination_us"]), _ms(rt["origination_us"])
        d_t = _ms(rt["detection_us"])
        if ep.t0_ok:
            out["gamma, failing endpoint, after t0"].append(o_s)
            out["gamma, peer endpoint, after t0"].append(o_t)
            out["skew: peer's detection after t0"].append(d_t)
        if o_t is not None and d_t is not None:
            out["gamma, peer endpoint, after its own detection"].append(o_t - d_t)
        if o_s is not None and o_t is not None:
            out["gap between the endpoints' transmissions"].append(abs(o_t - o_s))
        for r in (rs, rt):
            o, g = _ms(r["origination_us"]), _ms(r["regen_us"])
            if o is not None and g is not None:
                out["transmission after LSP regeneration"].append(o - g)
    return {k: describe(v) for k, v in out.items()}


# --- item 2: lambda, delta, mu, kappa ----------------------------------------------------

def receipt_process(ep: Episode, c: Fit):
    src = sending_times(ep, c.hop, c.reflood)
    if src is None:
        return None
    s, t = ep.endpoints
    rec = {v: _ms(r["receipt_us"]) for v, r in ep.rows.items() if v not in (s, t)}
    return {"G": post_failure_graph(ep.failure), "source": src, "receipt": rec}


def _frontier(G, src, rec, at, strict=False):
    live = {v for v, x in src.items() if (x < at if strict else x <= at)}
    informed = live | {v for v, x in rec.items() if (x < at if strict else x <= at)}
    frontier = [y for y in rec if y not in informed and any(z in live for z in G[y])]
    return live, frontier


def receipt_exposure(rp) -> tuple[int, float, float]:
    """Receipts, and the integrals of |F| (node form) and m (link form) from
    the first transmission to the last receipt."""
    G, src, rec = rp["G"], rp["source"], rp["receipt"]
    cuts = sorted(set(src.values()) | set(rec.values()))
    end = max(rec.values())
    node = link = 0.0
    for a, b in zip(cuts, cuts[1:]):
        if a >= end:
            break
        live, frontier = _frontier(G, src, rec, a)
        node += len(frontier) * (b - a)
        link += sum(sum(1 for z in G[y] if z in live) for y in frontier) * (b - a)
    return len(rec), node, link


def poisson_rate(n: float, exposure: float) -> tuple[float, float, float]:
    return (n / exposure, stats.chi2.ppf(0.025, 2 * n) / (2 * exposure),
            stats.chi2.ppf(0.975, 2 * n + 2) / (2 * exposure))


def fit_lambda(episodes, c: Fit) -> dict:
    n = node = link = 0.0
    for ep in episodes:
        rp = receipt_process(ep, c)
        if rp is None:
            continue
        k, a, b = receipt_exposure(rp)
        n, node, link = n + k, node + a, link + b
    return {"node": poisson_rate(n, node), "link": poisson_rate(n, link), "receipts": int(n)}


def rescaled_gaps(rp, lam: float, form: str) -> list[float]:
    """The compensator between successive receipts; iid Exp(1) when the form
    and the rate are right (time rescaling)."""
    G, src, rec = rp["G"], rp["source"], rp["receipt"]
    cuts = sorted(set(src.values()) | set(rec.values()))
    marks = sorted(rec.values())
    out, acc, k = [], 0.0, 0
    for a, b in zip(cuts, cuts[1:]):
        live, frontier = _frontier(G, src, rec, a)
        rate = (len(frontier) if form == "node"
                else sum(sum(1 for z in G[y] if z in live) for y in frontier))
        acc += lam * rate * (b - a)
        while k < len(marks) and marks[k] <= b:
            out.append(acc)
            acc, k = 0.0, k + 1
    return out


def install_delays(episodes, c: Fit, who: str = "others") -> list[tuple]:
    """(episode, router, installation minus information time, ms) for every
    router of R_f with an installation. who: others, endpoints or all."""
    out = []
    for ep in episodes:
        s, t = ep.endpoints
        info = information_times(ep, c.hop)
        if info is None:
            continue
        for v, r in ep.rows.items():
            th = _ms(r["theta_us"])
            if th is None:
                continue
            is_end = v in (s, t)
            if who == "all" or (who == "endpoints") == is_end:
                out.append((ep, v, th - info[v]))
    return out


def fit_installation(episodes, c: Fit) -> dict:
    """delta at the smallest delay of the routers outside the endpoints; mu
    the unbiased rate of their excess, with an exact 95% interval; a gamma
    law fitted to the same excess for the simulation predictor."""
    x = np.array([d for _, _, d in install_delays(episodes, c, "others")])
    delta = float(x.min())
    e = x - delta
    n, s = len(e), float(e.sum())
    shape, _, scale = stats.gamma.fit(e[e > 0], floc=0)
    out = {"delta": delta, "mu": (n - 1) / s, "mean_excess": s / (n - 1), "n": n,
           "mu_lo": stats.chi2.ppf(0.025, 2 * (n - 1)) / (2 * s),
           "mu_hi": stats.chi2.ppf(0.975, 2 * (n - 1)) / (2 * s),
           "gamma_shape": float(shape), "gamma_scale": float(scale)}
    out.update(trial_factor(episodes, c, delta))
    return out


def trial_factor(episodes, c: Fit, delta: float) -> dict:
    """A12's shared run effect as a model: in each trial every router's
    excess is s * g_v, with s ~ Gamma(1/v, v) (mean 1, variance v) shared by
    the trial and g_v ~ Gamma(k, theta) independent. Moments of the pooled
    excess (mean m, variance V) and the intra-class correlation r give
    v = r V / m^2, theta = (V - v m^2) / ((1 + v) m), k = m / theta."""
    by_trial = defaultdict(list)
    for ep, _, d in install_delays(episodes, c, "others"):
        by_trial[(ep.failure, ep.trial)].append(d - delta)
    x = np.concatenate([np.asarray(g) for g in by_trial.values()])
    m, V = float(x.mean()), float(x.var(ddof=1))
    r = max(0.0, float(icc_oneway(by_trial.values())["icc"]))
    v = r * V / m ** 2
    theta = (V - v * m ** 2) / ((1 + v) * m)
    return {"icc": r, "trial_var": v, "trial_shape": m / theta, "trial_scale": theta}


def parameters(episodes, c: Fit | None = None) -> dict:
    c = c or constants(episodes)
    lam = fit_lambda(episodes, c)
    ins = fit_installation(episodes, c)
    out = {"hop": c.hop, "reflood": c.reflood, "lambda_node": lam["node"][0],
           "lambda_link": lam["link"][0], "receipts": lam["receipts"],
           "lambda_node_ci": lam["node"][1:], "lambda_link_ci": lam["link"][1:], **ins}
    out["kappa_node"] = ins["mu"] / lam["node"][0]
    out["kappa_link"] = ins["mu"] / lam["link"][0]
    return out


# --- item 3: the receipt delay of the PLR's new next hop ------------------------------------

@lru_cache(maxsize=None)
def plr_and_next_hop(failure: str) -> tuple[str, str, str] | None:
    """(PLR in R*, protected destination, its post-failure next hop)."""
    ctx = TS.context(failure)
    if ctx.plr is None:
        return None
    w = walk_for(failure)
    r = next(r for (v, _), r in EE.chain_routes(graph(), failure).items()
             if v == ctx.plr and r["dest"] == w.dst)
    return ctx.plr, w.dst, r["post"]


def item3(episodes, c: Fit) -> dict:
    out = defaultdict(lambda: {"after the PLR's transmission": [],
                               "after the PLR's information": []})
    for ep in episodes:
        x = plr_and_next_hop(ep.failure)
        if x is None:
            continue
        plr, _, n = x
        info = information_times(ep, c.hop)
        tau = _ms(ep.rows[n]["receipt_us"])
        o = _ms(ep.rows[plr]["origination_us"])
        if tau is None or o is None or info is None:
            continue
        out[(ep.failure, plr, n)]["after the PLR's transmission"].append(tau - o)
        out[(ep.failure, plr, n)]["after the PLR's information"].append(tau - info[plr])
    return {k: {kk: describe(vv) for kk, vv in v.items()} for k, v in out.items()}


# --- item 4: the receipt clock -------------------------------------------------------------

def item4(episodes, c: Fit) -> dict:
    """Winner test: the router informed next, given the routers sending; the
    node form makes every frontier router equally likely, the link form
    weights each by its sending neighbours. Deliverer test: at a router with
    two or more sending neighbours when it was informed, whether the copy
    that informed it came from the first of them to send, as the node form's
    construction in Proposition 7 has it."""
    ll = {"node": 0.0, "link": 0.0}
    by_deg = defaultdict(lambda: {"won": 0, "node": 0.0, "link": 0.0})
    steps = informative = 0
    deliver = Counter()
    for ep in episodes:
        rp = receipt_process(ep, c)
        if rp is None:
            continue
        G, src, rec = rp["G"], rp["source"], rp["receipt"]
        for y, r in sorted(rec.items(), key=lambda kv: kv[1]):
            live, frontier = _frontier(G, src, rec, r, strict=True)
            sender = delivered_by(ep.rows[y])
            senders = sorted((src[w], w) for w in G[y] if w in live)
            if len(senders) >= 2 and sender is not None:
                deliver["first" if sender == senders[0][1] else "later"] += 1
            if y not in frontier or len(frontier) < 2:
                continue
            deg = {z: sum(1 for w in G[z] if w in live) for z in frontier}
            m = sum(deg.values())
            ll["node"] += math.log(1 / len(frontier))
            ll["link"] += math.log(deg[y] / m)
            steps += 1
            informative += len(set(deg.values())) > 1
            by_deg[deg[y]]["won"] += 1
            for z in frontier:
                by_deg[deg[z]]["node"] += 1 / len(frontier)
                by_deg[deg[z]]["link"] += deg[z] / m
    chi = {}
    for form in FORMS:
        o = np.array([v["won"] for v in by_deg.values()], float)
        e = np.array([v[form] for v in by_deg.values()])
        x2 = float(((o - e) ** 2 / e).sum())
        chi[form] = (x2, float(stats.chi2.sf(x2, len(o) - 1)))
    return {"ll": ll, "steps": steps, "informative": informative,
            "by_degree": {k: dict(v) for k, v in sorted(by_deg.items())},
            "chi2": chi, "deliverer": dict(deliver)}


# --- item 5: the installation-delay law, and A12 --------------------------------------------

def law_aic(e) -> dict:
    """Exponential, gamma, Weibull and lognormal fits to an excess (location
    fixed at 0): AIC and the KS p-value."""
    e = np.asarray(e, float)
    e = e[e > 0]
    out = {}
    for name, dist in (("exponential", stats.expon), ("gamma", stats.gamma),
                       ("weibull", stats.weibull_min), ("lognormal", stats.lognorm)):
        p = dist.fit(e, floc=0)
        ll = float(np.sum(dist.logpdf(e, *p)))
        out[name] = {"aic": 2 * (len(p) - 1) - 2 * ll,
                     "ks_p": float(stats.kstest(e, dist.cdf, args=p).pvalue),
                     "params": tuple(float(v) for v in p)}
    return out


def icc_oneway(groups) -> dict:
    """One-way random-effects intra-class correlation over trials: the share
    of the variance of a delay that the routers of one trial share."""
    groups = [np.asarray(g, float) for g in groups if len(g) >= 2]
    k = len(groups)
    n_i = np.array([len(g) for g in groups])
    N = n_i.sum()
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    f = msb / msw
    return {"icc": (msb - msw) / (msb + (n0 - 1) * msw), "F": f,
            "p": float(stats.f.sf(f, k - 1, N - k)), "trials": k, "delays": int(N)}


def item5(episodes, c: Fit, delta: float) -> dict:
    rows = install_delays(episodes, c, "others")
    by_router, by_failure, by_trial = defaultdict(list), defaultdict(list), defaultdict(list)
    for ep, v, d in rows:
        by_router[v].append(d)
        by_failure[ep.failure].append(d)
        by_trial[(ep.failure, ep.trial)].append(d - delta)
    ends = [d for _, _, d in install_delays(episodes, c, "endpoints")]
    others = [d for _, _, d in rows]
    stall = {(e.failure, e.trial): e.stall_ms for e in episodes}
    tm = [(np.mean(v), stall[k]) for k, v in by_trial.items() if stall.get(k) is not None]
    rho = stats.spearmanr([a for a, _ in tm], [b for _, b in tm])
    return {"laws": law_aic(np.asarray(others) - delta),
            "by_router": {v: describe(x) for v, x in sorted(by_router.items())},
            "by_failure": {f: describe(x) for f, x in sorted(by_failure.items())},
            "endpoints": describe(ends), "others": describe(others),
            "endpoints_vs_others_ks": float(stats.ks_2samp(ends, others).pvalue),
            "icc_excess": icc_oneway(by_trial.values()),
            "icc_log_excess": icc_oneway([np.log(np.asarray(v) + 1e-3)
                                          for v in by_trial.values()]),
            "trial_mean_vs_stall": (float(rho.statistic), float(rho.pvalue))}


# --- item 6: delta by router, and atomic installation --------------------------------------

def item6(episodes, c: Fit) -> dict:
    lows = defaultdict(list)
    for ep, v, d in install_delays(episodes, c, "others"):
        lows[v].append(d)
    spread = [_ms(r["spread_us"]) for ep in episodes for r in ep.rows.values()
              if r["spread_us"] not in ("", None) and int(r["routes_installed"] or 0) >= 2]
    differ = changed = 0
    deltas = []
    for ep in episodes:
        if ep.failure not in LOOPING:
            continue
        per_route, atomic = {}, {}
        for (v, p), r in EE.chain_routes(graph(), ep.failure).items():
            th_d = ep.rows[v].get(f"install_{r['dest']}_us")
            th = ep.rows[v].get("theta_us")
            per_route[(v, p)] = int(th_d) if th_d else None
            atomic[(v, p)] = int(th) if th else None
        a = sum(g["loop_us"] or 0 for g in EE.segment_exposure(graph(), ep.failure, per_route, 0))
        b = sum(g["loop_us"] or 0 for g in EE.segment_exposure(graph(), ep.failure, atomic, 0))
        differ += (a > 0) != (b > 0)
        changed += a != b
        deltas.append((b - a) / 1000)
    return {"delta_by_router": {v: {"min": min(x), "p5": float(np.percentile(x, 5)), "n": len(x)}
                                for v, x in sorted(lows.items())},
            "spread": describe(spread),
            "spread_over_0.1_ms": sum(1 for x in spread if x > 0.1),
            "spread_over_1_ms": sum(1 for x in spread if x > 1.0),
            "atomic_vs_per_route": {"episodes": len(deltas), "loop status differs": differ,
                                    "loop time differs": changed,
                                    "difference": describe(deltas)}}


# --- item 7: predictions ------------------------------------------------------------------

def predict_chain(params: dict, failures=LOOPING) -> dict:
    """P1: the specification's chain at the fitted kappa, in ms."""
    out = {}
    for f in failures:
        ctx = TS.context(f)
        for form in FORMS:
            e = TS.exposure(ctx, form, params[f"kappa_{form}"])
            out[(f, f"P1 {form}")] = {k: float(e[k]) / params["mu"] for k in KINDS}
    return out


@dataclass(frozen=True)
class Walk:
    """The affected segment of a failure, ready for the capture walk."""
    failure: str
    src: str
    dst: str
    pre: dict
    post: dict
    movers: tuple
    plrs: frozenset


@lru_cache(maxsize=None)
def walk_for(failure: str) -> Walk | None:
    """The chain segment whose pre-failure path crosses the failed link."""
    G = graph()
    s, t = failure.split("-")
    Gf = post_failure_graph(failure)
    plr_of = defaultdict(set)
    for (e, _), d in EE.plrs(G, failure).items():
        plr_of[d].add(e)
    for src, dst, _ in IR.chain_segments():
        pre, post = CP.next_hops(G, dst, "weight"), CP.next_hops(Gf, dst, "weight")
        path, v = [src], src
        while v != dst:
            v = pre[v]
            path.append(v)
        if any({a, b} == {s, t} for a, b in zip(path, path[1:])):
            movers = tuple(sorted(v for v in G if v != dst and pre[v] != post[v]))
            return Walk(failure, src, dst, pre, post, movers, frozenset(plr_of.get(dst, ())))
    return None


def walk_exposure(w: Walk, theta: dict) -> dict:
    """Loop time (any, local, remote) in ms on the affected segment, from
    installation times in ms of every router whose next hop changes."""
    t_us = {v: int(round(theta[v] * 1000)) for v in w.movers}
    lo = min(t_us.values()) - 1
    x = CP.segment_exposure(w.src, w.dst, w.pre, w.post, t_us, w.failure.split("-"),
                            lo, lo + EE.SEGMENT_HORIZON_US)
    local = sum(tb - ta for kind, cyc, ta, tb in x["spans"]
                if kind == "loop" and w.plrs & set(cyc))
    return {"any": x["loop_us"] / 1000, "local": local / 1000,
            "remote": (x["loop_us"] - local) / 1000}


def simulate(fit_eps, params: dict, c: Fit, law: str, draws: int, rng,
             hold: float = 0.0, failures=LOOPING) -> dict:
    """P2: resample fitted episodes of each looping failure, keep their
    information times, draw every changed router's installation delay as
    delta plus an exponential (law='exp') or gamma (law='gamma') excess, and
    walk the affected segment; with law='trial' the excesses of one draw
    share a trial factor (trial_factor). A hold delays the PLR's
    installation, and so the release of its repair, by `hold` ms."""
    out = {}
    by_f = defaultdict(list)
    for ep in fit_eps:
        if ep.failure in failures:
            info = information_times(ep, c.hop)
            if info is not None:
                by_f[ep.failure].append(info)
    for f, infos in by_f.items():
        w = walk_for(f)
        plr = plr_and_next_hop(f)[0]
        acc = {k: 0.0 for k in KINDS}
        for _ in range(draws):
            info = infos[rng.integers(len(infos))]
            if law == "exp":
                xi = rng.exponential(1 / params["mu"], len(w.movers))
            elif law == "gamma":
                xi = rng.gamma(params["gamma_shape"], params["gamma_scale"], len(w.movers))
            else:
                v = params["trial_var"]
                share = rng.gamma(1 / v, v) if v > 0 else 1.0
                xi = share * rng.gamma(params["trial_shape"], params["trial_scale"], len(w.movers))
            theta = {v: info[v] + params["delta"] + x for v, x in zip(w.movers, xi)}
            if hold and plr in theta:
                theta[plr] += hold
            e = walk_exposure(w, theta)
            for k in KINDS:
                acc[k] += e[k]
        out[(f, LAWS[law])] = {k: v / draws for k, v in acc.items()}
    return out


def observed(episodes, failures=LOOPING) -> dict:
    out = {}
    for f in failures:
        xs = [e.exposure() for e in episodes if e.failure == f]
        out[f] = {k: np.array([x[k] for x in xs]) for k in KINDS}
    return out


def mean_ci(x, rng, b: int = 4000) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    boots = rng.choice(x, (b, len(x))).mean(axis=1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def heldout(kept, draws: int = 4000, seed: int = SEED) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(seed)
    fit = [e for e in kept if e.trial % 2 == 0]
    test = [e for e in kept if e.trial % 2 == 1]
    c = constants(fit)
    params = parameters(fit, c)
    preds = predict_chain(params)
    preds.update(simulate(fit, params, c, "exp", draws, rng))
    preds.update(simulate(fit, params, c, "gamma", draws, rng))
    preds.update(simulate(fit, params, c, "trial", draws, rng))
    obs_fit, obs_test = observed(fit), observed(test)
    rows = []
    for f in LOOPING:
        for k in KINDS:
            if f != "DNVR-KSCY" and k == "remote":
                continue
            m, lo, hi = mean_ci(obs_test[f][k], rng)
            row = {"failure": f, "kind": k, "fit_trials": len(obs_fit[f][k]),
                   "test_trials": len(obs_test[f][k]),
                   "observed": m, "observed_lo": lo, "observed_hi": hi,
                   "P3": float(obs_fit[f][k].mean())}
            for name in ("P1 node", "P1 link", "P2e", "P2g", "P2t"):
                row[name] = preds[(f, name)][k]
            rows.append(row)
    return rows, params


# --- the evaluation's size ------------------------------------------------------------------

def evaluation_plan(kept) -> list[dict]:
    obs = observed(kept)
    rows = []
    for f in LOOPING:
        x = obs[f]["any"]
        cv = float(np.std(x, ddof=1) / np.mean(x))
        n = min(EVAL_CAP, math.ceil((EVAL_Z * cv / EVAL_REL) ** 2))
        rows.append({"failure": f, "role": "looping", "calibration_trials": len(x),
                     "mean_ms": float(np.mean(x)), "cv": cv, "trials": n})
    for f in ("DNVR-SNVA", "ATLA-WASH", "NYCM-WASH"):
        rows.append({"failure": f, "role": "no cycle" if f == "DNVR-SNVA" else "control",
                     "calibration_trials": sum(1 for e in kept if e.failure == f),
                     "mean_ms": 0.0, "cv": "", "trials": EVAL_OTHER})
    return rows


# --- bootstrap and the protocol's check -------------------------------------------------------

def estimates(eps, draws: int, rng) -> dict:
    """Every estimate the check compares: the parameters, P1's predictions
    and, with draws > 0, P2g's."""
    c = constants(eps)
    p = parameters(eps, c)
    vals = {k: p[k] for k in PARAMS}
    for (f, name), v in predict_chain(p).items():
        for kind, x in v.items():
            vals[f"{name} {f} {kind}"] = x
    if draws:
        for law in ("gamma", "trial"):
            for (f, name), v in simulate(eps, p, c, law, draws, rng).items():
                for kind, x in v.items():
                    vals[f"{name} {f} {kind}"] = x
    return vals


def bootstrap(kept, b: int, draws: int = 0, seed: int = SEED) -> dict:
    """Stratified (by failure) bootstrap 95% intervals of every estimate."""
    rng = np.random.default_rng(seed)
    by_f = defaultdict(list)
    for e in kept:
        by_f[e.failure].append(e)
    acc = defaultdict(list)
    for _ in range(b):
        sample = [eps[i] for eps in by_f.values() for i in rng.integers(len(eps), size=len(eps))]
        for k, v in estimates(sample, draws, rng).items():
            acc[k].append(v)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}


def check_subsets(sets: dict, ci: dict, draws: int, seed: int = SEED) -> list[dict]:
    """The protocol's rule: each estimate on the undisturbed and the
    with-flagged sets against the kept set; material when the move exceeds
    the half-width of the kept set's 95% interval."""
    rng = np.random.default_rng(seed)
    est = {name: estimates(eps, draws, rng) for name, eps in sets.items()}
    rows = []
    for k, v in est["kept"].items():
        if k not in ci:
            continue
        lo, hi = ci[k]
        half = (hi - lo) / 2
        for other in ("undisturbed", "with flagged"):
            d = est[other][k] - v
            rows.append({"estimate": k, "kept": v, "set": other, "value": est[other][k],
                         "move": d, "half_width": half,
                         "material": bool(abs(d) > half) if half > 0 else bool(d != 0)})
    return rows


# --- the hold at the PLR -----------------------------------------------------------------------

def hold_table(kept, params: dict, c: Fit, holds_ms, draws: int, seed: int = SEED) -> list[dict]:
    """Exposure left after a hold at the PLR: the chain at the fitted kappa
    (node form), and the simulation with the shared trial factor (P2t) on
    the kept episodes. `holds_ms` starts at 0."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in LOOPING:
        ctx = TS.context(f)
        rc = TS.RestChain(ctx, "node", params["kappa_node"], 0.0)
        base1 = TS.exposure_with_hold(ctx, "node", params["kappa_node"], 0.0, 0.0, rc)["any"]
        base2 = None
        for eta in holds_ms:
            p1 = TS.exposure_with_hold(ctx, "node", params["kappa_node"], 0.0,
                                       eta * params["mu"], rc)
            p2 = simulate([e for e in kept if e.failure == f], params, c, "trial", draws, rng,
                          hold=eta, failures=(f,))[(f, "P2t")]
            base2 = p2["any"] if base2 is None else base2
            rows.append({"failure": f, "hold_ms": eta,
                         "P1_any_ms": p1["any"] / params["mu"],
                         "P1_local_ms": p1["local"] / params["mu"],
                         "P1_left": p1["any"] / base1,
                         "P2t_any_ms": p2["any"], "P2t_local_ms": p2["local"],
                         "P2t_remote_ms": p2["remote"], "P2t_left": p2["any"] / base2})
    return rows


# --- the report and the artefacts --------------------------------------------------------------

def _p(*a):
    print(*a)


def _num(x, d=3):
    return "" if x is None else f"{x:.{d}f}"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--boot", type=int, default=200, help="bootstrap replicates")
    ap.add_argument("--draws", type=int, default=4000, help="simulated episodes per failure")
    ap.add_argument("--boot-draws", type=int, default=500,
                    help="simulated episodes per failure in each bootstrap replicate")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)

    episodes = load()
    sets = subsets(episodes)
    kept = sets["kept"]
    exact = all("info_us" in r for e in kept for r in e.rows.values())
    _p(f"{'Study calibration' if paths.STUDY else 'Calibration attempt 2'}: "
       f"{len(episodes)} episodes, {len(kept)} kept, "
       f"{len(sets['undisturbed'])} of them undisturbed; endpoint information times "
       f"{'logged' if exact else 'bounded from the neighbours'}")
    c = constants(kept)
    p = parameters(kept, c)

    _p("\n1  gamma and the detection skew (ms)")
    for k, v in item1(kept).items():
        _p(f"   {k:48s} {fmt(v)}")

    _p("\n2  receipt and installation")
    _p(f"   hop {c.hop:.3f} ms, reflood {c.reflood:.3f} ms (medians); {p['receipts']} receipts")
    for form in FORMS:
        lo, hi = p[f"lambda_{form}_ci"]
        _p(f"   lambda, {form} form  {p[f'lambda_{form}']:.3f}/ms (95% {lo:.3f}-{hi:.3f}); "
           f"1/lambda {1 / p[f'lambda_{form}']:.3f} ms")
    _p(f"   delta {p['delta']:.3f} ms; mu {p['mu']:.3f}/ms (95% {p['mu_lo']:.3f}-{p['mu_hi']:.3f}),"
       f" mean excess {p['mean_excess']:.3f} ms over {p['n']} delays")
    _p(f"   kappa = mu/lambda: node {p['kappa_node']:.3f}, link {p['kappa_link']:.3f}")
    gaps = {form: [g for e in kept for rp in [receipt_process(e, c)] if rp
                   for g in rescaled_gaps(rp, p[f"lambda_{form}"], form)] for form in FORMS}
    for form, g in gaps.items():
        ks = stats.kstest(g, "expon")
        _p(f"   rescaled receipt gaps, {form} form: mean {np.mean(g):.3f}, KS D {ks.statistic:.3f}")

    _p("\n3  receipt delay of the PLR's new next hop (ms)")
    r3 = item3(kept, c)
    for (f, plr, n), v in r3.items():
        for k, d in v.items():
            _p(f"   {f:10s} {plr}->{n:5s} {k:30s} {fmt(d)}")

    _p("\n4  receipt clock")
    r4 = item4(kept, c)
    _p(f"   winner: {r4['steps']} receipts with two or more frontier routers "
       f"({r4['informative']} with unequal sending neighbours); log-likelihood node "
       f"{r4['ll']['node']:.1f}, link {r4['ll']['link']:.1f}")
    for d, v in r4["by_degree"].items():
        _p(f"     {d} sending neighbour(s): won {v['won']}, node form expects {v['node']:.1f},"
           f" link form {v['link']:.1f}")
    for form in FORMS:
        x2, pv = r4["chi2"][form]
        _p(f"     chi-square against the {form} form {x2:.1f}, p {pv:.2g}")
    dv = r4["deliverer"]
    _p(f"   deliverer: informed by the first sending neighbour {dv.get('first', 0)}, "
       f"by a later one {dv.get('later', 0)}")

    _p("\n5  installation-delay law (routers outside the endpoints)")
    r5 = item5(kept, c, p["delta"])
    for k, v in r5["laws"].items():
        _p(f"   {k:12s} AIC {v['aic']:.1f}, KS p {v['ks_p']:.2g}, "
           f"params {tuple(round(x, 3) for x in v['params'])}")
    _p(f"   endpoints {fmt(r5['endpoints'])}; others {fmt(r5['others'])}; "
       f"KS p {r5['endpoints_vs_others_ks']:.2g}")
    ic = r5["icc_excess"]
    _p(f"   A12: intra-class correlation of the excess within a trial {ic['icc']:.3f} "
       f"(F {ic['F']:.2f}, p {ic['p']:.2g}, {ic['trials']} trials); trial mean against the "
       f"stall watch: Spearman {r5['trial_mean_vs_stall'][0]:.3f}, p {r5['trial_mean_vs_stall'][1]:.2g}")
    _p(f"   shared trial factor: variance {p['trial_var']:.3f}, within-trial gamma shape "
       f"{p['trial_shape']:.3f}, scale {p['trial_scale']:.3f} ms")
    for f, d in r5["by_failure"].items():
        _p(f"     {f:10s} {fmt(d)}")

    _p("\n6  delta by router, and atomic installation")
    r6 = item6(kept, c)
    _p("   " + "; ".join(f"{v} {x['min']:.2f}/{x['p5']:.2f}" for v, x in r6["delta_by_router"].items())
       + "  (smallest / 5th percentile, ms)")
    _p(f"   per-route spread {fmt(r6['spread'], 3)}; over 0.1 ms {r6['spread_over_0.1_ms']}, "
       f"over 1 ms {r6['spread_over_1_ms']}")
    av = r6["atomic_vs_per_route"]
    _p(f"   atomic against per-route installation, {av['episodes']} looping episodes: loop status"
       f" differs in {av['loop status differs']}, loop time in {av['loop time differs']}; "
       f"difference {fmt(av['difference'], 3)}")

    _p("\n7  held-out prediction (fitted on even trials, predicting odd ones), ms")
    held, pf = heldout(kept, a.draws)
    _p(f"   fitted half: kappa node {pf['kappa_node']:.3f}, link {pf['kappa_link']:.3f}, "
       f"mu {pf['mu']:.3f}, delta {pf['delta']:.2f}")
    names = ("P3", "P1 node", "P1 link", "P2e", "P2g", "P2t")
    _p("   " + f"{'failure':10s} {'kind':6s} {'observed (95%)':22s} " + " ".join(f"{n:>8s}" for n in names))
    for r in held:
        cells = " ".join(f"{r[n]:7.3f}{'*' if r['observed_lo'] <= r[n] <= r['observed_hi'] else ' '}"
                         for n in names)
        _p(f"   {r['failure']:10s} {r['kind']:6s} {r['observed']:6.3f} ({r['observed_lo']:.3f}-"
           f"{r['observed_hi']:.3f})  {cells}")
    _p("   * inside the observed 95% interval")

    _p(f"\n   bootstrap: {a.boot} replicates (simulation {a.boot_draws} episodes per failure each)")
    ci = bootstrap(kept, a.boot, a.boot_draws)
    check = check_subsets(sets, ci, a.draws)
    moved = [r for r in check if r["material"]]
    _p(f"   protocol check: {len(check)} comparisons, {len(moved)} material")
    for r in moved:
        _p(f"     {r['estimate']} {r['set']}: {r['kept']:.3f} -> {r['value']:.3f} "
           f"(half-width {r['half_width']:.3f})")

    rng = np.random.default_rng(SEED)
    pred = predict_chain(p)
    for law in ("gamma", "trial"):
        pred.update(simulate(kept, p, c, law, a.draws, rng))
    obs = observed(kept)
    _p("\n   predictions recorded for the evaluation (fitted on all kept trials), ms")
    pred_rows = []
    for f in LOOPING:
        for k in KINDS:
            if f != "DNVR-KSCY" and k == "remote":
                continue
            m, lo, hi = mean_ci(obs[f][k], rng)
            row = {"failure": f, "kind": k, "calibration_mean": m, "calibration_lo": lo,
                   "calibration_hi": hi}
            for n in ("P1 node", "P1 link", "P2g", "P2t"):
                key = f"{n} {f} {k}"
                row[n] = pred[(f, n)][k]
                row[f"{n} lo"], row[f"{n} hi"] = ci.get(key, (None, None))
            pred_rows.append(row)
            _p(f"   {f:10s} {k:6s} calibration {m:.3f} | " + " | ".join(
                f"{n} {row[n]:.3f} ({_num(row[n + ' lo'])}-{_num(row[n + ' hi'])})"
                for n in ("P1 node", "P1 link", "P2g", "P2t")))
    for f in ("DNVR-SNVA", "ATLA-WASH", "NYCM-WASH"):
        pred_rows.append({"failure": f, "kind": "any", "calibration_mean": 0.0,
                          "calibration_lo": 0.0, "calibration_hi": 0.0,
                          **{n: 0.0 for n in ("P1 node", "P1 link", "P2g", "P2t")}})

    plan = evaluation_plan(kept)
    _p("\n   evaluation " + ("sized by the pilot's rule (the study's counts are the protocol's): "
                            if paths.STUDY else "") + ", ".join(f"{r['failure']} {r['trials']}" for r in plan)
       + f"; {sum(r['trials'] for r in plan)} episodes")

    holds = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0)
    hold = hold_table(kept, p, c, holds, a.draws)
    _p("\n   exposure left after a hold at the PLR (P1 node form / P2t), share of zero hold")
    for f in LOOPING:
        rs = [r for r in hold if r["failure"] == f]
        _p(f"   {f:10s} " + "  ".join(f"{r['hold_ms']:.0f} ms {r['P1_left']:.2f}/{r['P2t_left']:.2f}"
                                    for r in rs))

    if not a.no_write:
        par = [{"estimate": k, "value": p[k], "lo": ci.get(k, (None, None))[0],
                "hi": ci.get(k, (None, None))[1]} for k in PARAMS]
        par += [{"estimate": "hop_ms", "value": c.hop}, {"estimate": "reflood_ms", "value": c.reflood},
                {"estimate": "information_times", "value": "logged" if exact else "bounded"}]
        P.write_csv(OUT / "calibration_parameters.csv", par)
        P.write_csv(OUT / "calibration_clock.csv",
                    [{"sending_neighbours": d, **v} for d, v in r4["by_degree"].items()]
                    + [{"sending_neighbours": "loglik", "node": r4["ll"]["node"],
                        "link": r4["ll"]["link"], "won": r4["steps"]},
                       {"sending_neighbours": "deliverer first/later",
                        "node": dv.get("first", 0), "link": dv.get("later", 0), "won": ""}])
        P.write_csv(OUT / "calibration_heldout.csv", held)
        P.write_csv(OUT / "calibration_check.csv", check)
        P.write_csv(OUT / "calibration_predictions.csv", pred_rows)
        P.write_csv(OUT / "evaluation_plan.csv", plan)
        P.write_csv(OUT / "calibration_hold.csv", hold)
        _p("\n  written  outputs/calibration_{parameters,clock,heldout,check,predictions,hold}.csv"
           "  outputs/evaluation_plan.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
