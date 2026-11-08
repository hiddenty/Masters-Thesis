"""
Analysis G (study/protocol.md, Section 8.3): installation timelines for a
network the testbed never ran, generated from campaign 1's fit.

The refit, from campaign 1's kept episodes (timelines_installs.csv and
timelines_receipts.csv, phase calibration):

  lags      origination after detection at each end of the failed link, and
            the peer end's detection after the failure: empirical, resampled
  lambda    the node clock of Section 5 (calibration_parameters.csv), with its
            reflood delay
  delta     Section 5's floor on installation after the information time
  mu        installation after the information time, less delta: exponential
            (its mean) and gamma (by moments, once the shared factor's share of
            the variance is taken out)
  factor    one per episode, lognormal with mean 1; its variance is the
            within-episode covariance of the excess over its squared mean

A generated episode: both ends originate; each LSP floods the post-failure
graph under the node clock (a router hears it an Exp(lambda) wait after its
first neighbour has relayed it, and relays it reflood later); a router's
information time is its first receipt of either LSP (at an end, the earlier
of its own origination and the other's LSP); every router installs every
changed destination at information + delta + factor x a draw from mu.

    python analysis/geant/generator.py --fit       the fit, printed
    python analysis/geant/generator.py --gate3     Gate 3 on Abilene
"""

from __future__ import annotations

import csv
import heapq
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis" / "load"))

import numpy as np  # noqa: E402

import routing as RT  # noqa: E402
import topology as T  # noqa: E402

DATA = ROOT / ("study" if os.environ.get("THESIS_DATA") == "study" else "")
OUT = DATA / "outputs"
SEED_PREFIX = "study:geant:"


def read_rows(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


@dataclass
class Fit:
    lag_fail: np.ndarray       # ms, the failing end's origination after its detection
    lag_peer: np.ndarray       # ms, the peer end's
    det_peer: np.ndarray       # ms, the peer end's detection after the failure
    lam: float                 # per ms
    reflood: float             # ms
    delta: float               # ms
    mean: float                # ms, the excess's mean
    var_factor: float          # the shared factor's variance
    shape: float               # gamma, after the factor
    scale: float
    n_routers: int
    n_episodes: int


def kept(phase: str) -> set:
    out = set()
    for p in sorted(OUT.glob(f"episodes-{phase}*.csv")):
        for r in read_rows(p):
            if r["status"] == "ok" and not r["flags"]:
                out.add((r["failure"], int(r["trial"])))
    return out


@lru_cache(maxsize=None)
def fit(phase: str = "calibration") -> Fit:
    par = {}
    for r in read_rows(OUT / "calibration_parameters.csv"):
        try:
            par[r["estimate"]] = float(r["value"])
        except ValueError:
            pass
    keep = kept(phase)
    inst = defaultdict(dict)
    for r in read_rows(OUT / "timelines_installs.csv"):
        if r["phase"] == phase and r["status"] == "ok":
            k = (r["failure"], int(r["trial"]))
            if k in keep:
                t = int(r["install_us"]) / 1000
                inst[k][r["router"]] = min(t, inst[k].get(r["router"], t))
    lag_f, lag_p, det_p = [], [], []
    excess = defaultdict(list)
    for r in read_rows(OUT / "timelines_receipts.csv"):
        if r["phase"] != phase:
            continue
        k = (r["failure"], int(r["trial"]))
        if k not in keep:
            continue
        s, t = r["failure"].split("-")
        v = r["router"]
        if r["role"] == "endpoint" and r["detection_us"] and r["origination_us"]:
            lag = (int(r["origination_us"]) - int(r["detection_us"])) / 1000
            (lag_f if v == s else lag_p).append(lag)
            if v == t:
                det_p.append(int(r["detection_us"]) / 1000)
        if v in inst[k] and r["first_us"] and r["second_us"]:
            info = min(int(r["first_us"]), int(r["second_us"])) / 1000
            excess[k].append(inst[k][v] - info - par["delta"])
    X = np.concatenate([np.asarray(x) for x in excess.values()])
    m = float(X.mean())
    num = den = 0.0
    for x in excess.values():
        e = np.asarray(x) - m
        if len(e) > 1:
            num += e.sum() ** 2 - (e ** 2).sum()
            den += len(e) * (len(e) - 1)
    v = max(num / den, 0.0) / m ** 2 if den else 0.0
    var_y = (X.var() - v * m ** 2) / (1 + v)
    return Fit(np.asarray(lag_f), np.asarray(lag_p), np.asarray(det_p), par["lambda_node"],
               par["reflood_ms"], par["delta"], m, v, m ** 2 / var_y, var_y / m,
               len(X), len(excess))


# --- generating episodes ---------------------------------------------------------------

def flood(G, origin: str, t0: float, lam: float, reflood: float, rng) -> dict:
    """Receipt time at every router of an LSP sent by origin at t0, under the
    node clock: a router hears it Exp(lam) after its first neighbour relays it."""
    wait = {v: rng.exponential(1 / lam) for v in G}
    send = {origin: t0}
    recv = {origin: t0}
    heap = [(t0, origin)]
    done = set()
    while heap:
        ts, z = heapq.heappop(heap)
        if z in done:
            continue
        done.add(z)
        for y in G[z]:
            if y in done:
                continue
            r = ts + wait[y]
            if r < recv.get(y, math.inf):
                recv[y] = r
                heapq.heappush(heap, (r + reflood, y))
    return recv


def episode(net: RT.Net, failure: str, law: str, f: Fit, rng, trial: int) -> dict:
    s, t = failure.split("-")
    Gf = T.post_failure(net.G, s, t)
    det = {s: 0.0, t: float(rng.choice(f.det_peer))}
    org = {s: det[s] + float(rng.choice(f.lag_fail)), t: det[t] + float(rng.choice(f.lag_peer))}
    a = flood(Gf, s, org[s], f.lam, f.reflood, rng)
    b = flood(Gf, t, org[t], f.lam, f.reflood, rng)
    info = {v: min(a.get(v, math.inf), b.get(v, math.inf)) for v in Gf}
    sig2 = math.log(1 + f.var_factor)
    factor = rng.lognormal(-sig2 / 2, math.sqrt(sig2)) if f.var_factor > 0 else 1.0
    if law == "gamma":
        y = rng.gamma(f.shape, f.scale, size=len(info))
    elif law == "exp":
        y = rng.exponential(f.mean, size=len(info))
    else:
        raise ValueError(law)
    theta_v = {v: info[v] + f.delta + factor * yy for v, yy in zip(sorted(info), y)}
    ctx = RT.context(failure, net)
    theta = {(v, d): theta_v[v] for d, D in ctx.items() for v in D.movers}
    return {"failure": failure, "trial": trial, "theta": theta, "det": det, "info": info,
            "generated": law}


def generate(net: RT.Net, failure: str, law: str, n: int = 200) -> list[dict]:
    from config import rng_for
    rng = rng_for(f"{SEED_PREFIX}{failure}:episodes" + ("" if law == "gamma" else f":{law}"))
    f = fit()
    return [episode(net, failure, law, f, rng, k) for k in range(n)]


def print_fit(f: Fit) -> None:
    q = lambda x: ", ".join(f"{v:.2f}" for v in np.percentile(x, [5, 50, 95]))
    print(f"  campaign 1: {f.n_episodes} episodes, {f.n_routers} installing routers")
    print(f"  origination after detection, failing end (5/50/95%): {q(f.lag_fail)} ms; "
          f"peer end: {q(f.lag_peer)} ms; peer detection {q(f.det_peer)} ms")
    print(f"  node clock {f.lam:.4f}/ms, reflood {f.reflood:.3f} ms, delta {f.delta:.2f} ms")
    print(f"  excess over information + delta: mean {f.mean:.3f} ms (mu {1 / f.mean:.4f}/ms); "
          f"shared factor variance {f.var_factor:.4f}; gamma after it shape {f.shape:.3f}, scale {f.scale:.3f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fit"]:
        print_fit(fit())
        sys.exit(0)
    if sys.argv[1:2] == ["--gate3"]:
        import gate3
        sys.exit(gate3.main(sys.argv[2:]))
    print(__doc__.split("\n\n")[-1])
    sys.exit(2)
