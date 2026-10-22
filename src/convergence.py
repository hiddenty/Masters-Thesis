"""
Objective 1: the convergence of an SRv6 network as a Markov chain, from state
0 (only the origin of a change knows of it) to state N (every router that must
change has installed its new route).

The event. In SRv6 a router's SIDs live inside its locator, fc00:0:i::/48,
which IS-IS advertises as a prefix (RFC 9352); transit routers forward a
packet on their route to the locator that holds its active SID (RFC 8986).
So a new SID inside an existing locator needs no IGP convergence at all, and
what converges is the route to a locator. O1's event is router d advertising
its locator (the origin o = d). A failure (Objective 2) is the same process
started by the failed link's two endpoints, S = {s, t}.

Timing (Chapter 1's T1-T3). Under the node clock a router is informed Exp(λ)
after its first informed neighbour, and installs Exp(μ) after being informed.
The origination lag and the installation floor δ are common offsets and are
left out. Units: μ = 1, λ = 1/κ, times in 1/μ.

Two chains.

  path      the N routers that carry traffic from a source s to d, taken in
            the order the news reaches them, each converging in turn:
            0 -> 1 -> ... -> N, each step Exp(λ) + Exp(μ). A hypoexponential
            chain with E[T] = N(1 + κ)/μ and Var[T] = N(1 + κ²)/μ². Each
            router's receipt is at most the sum of the hop clocks before it,
            and the routers install in parallel, so the path really converges
            no later than this chain says (path_bound_holds).

  network   the exact chain over (I, A), the informed routers and the
            installed members of M, the routers that must install:
              receipt  (I, A) -> (I + y, A)  λ for each uninformed y with an
                                             informed neighbour (node clock)
              install  (I, A) -> (I, A + v)  μ for each v in (I ∩ M) \\ A
            State 0: I = S, A = {}. Absorbing when A = M. The expected time
            to absorption follows by first-step analysis, state by state
            from the absorbing end (every move adds a router to I or A).

    python src/convergence.py     report; outputs/convergence.csv, outputs/convergence_report.txt
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import networkx as nx
import numpy as np

import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
CHAIN = (("LOSA", "SNVA"), ("SNVA", "KSCY"), ("KSCY", "CHIN"))   # tenant A's segments (source, destination)
DELTA_MS = 10.76        # the installation floor (Chapter 4's calibration)


# --- the path chain ----------------------------------------------------------

def path_routers(G: nx.Graph, s: str, d: str) -> list[str]:
    """The routers that forward traffic from s to d (s included, d not)."""
    return nx.shortest_path(G, s, d, weight="weight")[:-1]


def linear_chain(n: int, kappa: float) -> dict:
    """The path chain 0 -> ... -> n, each step Exp(1/κ) + Exp(1): mean and
    variance in units of 1/μ, and the step rates in order."""
    k = float(kappa)
    return {"states": n + 1, "mean": n * (1 + k), "var": n * (1 + k * k),
            "rates": [1 / k, 1.0] * n}


# --- the network chain -------------------------------------------------------

def network_time(G: nx.Graph, S, M, kappa: float) -> dict:
    """E[time from state 0 to state N] on the exact chain, in units of 1/μ,
    and the number of transient states it visits."""
    lam = 1.0 / float(kappa)
    S, M = frozenset(S), frozenset(M)
    nbrs = {v: frozenset(G.neighbors(v)) for v in G}
    memo: dict = {}

    def t(I: frozenset, A: frozenset) -> float:
        if A == M:
            return 0.0
        key = (I, A)
        if key in memo:
            return memo[key]
        moves = [(lam, I | {y}, A) for y in G if y not in I and nbrs[y] & I]
        moves += [(1.0, I, A | {v}) for v in (I & M) - A]
        q = sum(r for r, _, _ in moves)
        val = (1.0 + sum(r * t(i, a) for r, i, a in moves)) / q
        memo[key] = val
        return val

    sys.setrecursionlimit(max(1000, 4 * len(G) + 100))
    mean = t(S, frozenset())
    return {"mean": mean, "states": len(memo) + 1}


def simulate(G: nx.Graph, S, M, kappa: float, n: int, rng) -> np.ndarray:
    """Draws of the convergence time under T1 and T2 (units of 1/μ): each
    router's receipt is its first informed neighbour's plus its own Exp(λ)."""
    nodes = sorted(G)
    idx = {v: i for i, v in enumerate(nodes)}
    F = rng.exponential(float(kappa), (n, len(nodes)))
    B = rng.exponential(1.0, (n, len(nodes)))
    R = np.full((n, len(nodes)), np.inf)
    for v in S:
        R[:, idx[v]] = 0.0
    # node-weighted shortest paths: R_v = min over neighbours u of R_u + F_v
    for _ in range(len(nodes)):
        for v in nodes:
            if v in S:
                continue
            best = np.min(np.stack([R[:, idx[u]] for u in G.neighbors(v)]), axis=0)
            R[:, idx[v]] = np.minimum(R[:, idx[v]], best + F[:, idx[v]])
    cols = [idx[v] for v in M]
    return np.max(R[:, cols] + B[:, cols], axis=1)


def path_bound_holds(G: nx.Graph, s: str, d: str, kappa: float, n: int, rng) -> bool:
    """On common draws, the path's convergence time never exceeds the sum of
    the path chain's steps."""
    path = path_routers(G, s, d)
    nodes = sorted(G)
    idx = {v: i for i, v in enumerate(nodes)}
    F = rng.exponential(float(kappa), (n, len(nodes)))
    B = rng.exponential(1.0, (n, len(nodes)))
    R = np.full((n, len(nodes)), np.inf)
    R[:, idx[d]] = 0.0
    for _ in range(len(nodes)):
        for v in nodes:
            if v == d:
                continue
            best = np.min(np.stack([R[:, idx[u]] for u in G.neighbors(v)]), axis=0)
            R[:, idx[v]] = np.minimum(R[:, idx[v]], best + F[:, idx[v]])
    actual = np.max(np.stack([R[:, idx[v]] + B[:, idx[v]] for v in path]), axis=0)
    chain = sum(F[:, idx[v]] + B[:, idx[v]] for v in path)
    return bool(np.all(actual <= chain + 1e-12))


# --- against the testbed ----------------------------------------------------------

def measured(episodes, failure: str) -> list[float]:
    """Each episode's convergence time for the segment's destination: from
    the earlier endpoint's origination to the last mover's installation,
    less the installation floor, in ms."""
    import calibrate as C
    w = C.walk_for(failure)
    s, t = failure.split("-")
    out = []
    for e in episodes:
        if e.failure != failure:
            continue
        th = [C._ms(e.rows[v].get(f"install_{w.dst}_us")) if v in e.rows else None for v in w.movers]
        orig = [C._ms(e.rows[x].get("origination_us")) for x in (s, t) if x in e.rows]
        orig = [o for o in orig if o is not None]
        if orig and all(x is not None for x in th):
            out.append(max(th) - min(orig) - DELTA_MS)
    return out


def predicted(failure: str, kappa: float) -> float:
    """The network chain for a failure: both endpoints informed at 0, the
    segment destination's movers to install (units of 1/μ)."""
    import calibrate as C
    w = C.walk_for(failure)
    s, t = failure.split("-")
    return network_time(C.post_failure_graph(failure), {s, t}, set(w.movers), kappa)["mean"]


# --- the report ----------------------------------------------------------------

def report(kappa: float, mu: float, cal=None, ev=None) -> tuple[str, list[dict]]:
    G = T.load_graph()
    rows = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Convergence of a locator on Abilene, node clock, kappa {kappa:.4f}, "
              f"mu {mu:.4f}/ms (1/mu {1 / mu:.2f} ms); times exclude the origination lag and delta\n")
        print("A. The network chain: d advertises its locator; every other router installs")
        for d in sorted(G):
            r = network_time(G, {d}, set(G) - {d}, kappa)
            rows.append({"table": "network", "destination": d, "mean_mu": r["mean"],
                         "mean_ms": r["mean"] / mu, "states": r["states"]})
            print(f"  {d:5s} E[T] {r['mean']:.3f}/mu = {r['mean'] / mu:5.2f} ms  ({r['states']} states)")
        print("\nB. The chain's segments, and Abilene's longest path: the path chain against the exact time of the path's routers")
        for s, d in CHAIN + (("CHIN", "LOSA"),):
            path = path_routers(G, s, d)
            lin = linear_chain(len(path), kappa)
            ex = network_time(G, {d}, set(path), kappa)
            rows.append({"table": "path", "source": s, "destination": d, "path": " ".join(path),
                         "n": len(path), "linear_mean_mu": lin["mean"], "linear_sd_mu": lin["var"] ** 0.5,
                         "exact_mean_mu": ex["mean"], "linear_mean_ms": lin["mean"] / mu,
                         "exact_mean_ms": ex["mean"] / mu})
            print(f"  {s}->{d}: path {' '.join(path)} (N = {len(path)}); path chain "
                  f"{lin['mean']:.3f}/mu = {lin['mean'] / mu:.2f} ms (sd {lin['var'] ** 0.5 / mu:.2f}); "
                  f"exact {ex['mean']:.3f}/mu = {ex['mean'] / mu:.2f} ms")
        if cal is not None:
            import calibrate as C
            print("\nC. After a failure (both endpoints originate): the network chain against the testbed")
            print("   (ms from the earlier origination to the last mover's installation, less delta; mean, median)")
            for f in sorted({e.failure for e in cal} | {e.failure for e in ev}):
                if C.walk_for(f) is None:
                    continue
                m = predicted(f, kappa) / mu
                line = f"  {f:10s} model {m:.2f}"
                for name, eps in (("calibration", cal), ("evaluation", ev)):
                    x = measured(eps, f)
                    rows.append({"table": "testbed", "failure": f, "set": name, "episodes": len(x),
                                 "model_ms": m, "measured_ms": float(np.mean(x)),
                                 "measured_median_ms": float(np.median(x))})
                    line += f" | {name} {np.mean(x):.2f} ({np.median(x):.2f}), n={len(x)}"
                print(line)
    return buf.getvalue(), rows


def main(argv=None) -> int:
    import argparse
    import objective2_two_set as O2
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    import calibrate as C
    import evaluate as E
    par = O2.calibrated()
    cal, ev = C.subsets(C.load())["kept"], C.subsets(E.load())["kept"]
    text, rows = report(par["kappa_node"], par["mu"], cal, ev)
    print(text, end="")
    if not a.no_write:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        P.write_csv(OUT / "convergence.csv", rows, fields)
        P.write_text(OUT / "convergence_report.txt", text, comment="#")
        print("\n  written  outputs/convergence.csv  outputs/convergence_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
