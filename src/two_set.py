"""
Objective 1, the two-set model: the lumped chain and the exposure it hands to
Objective 2 (specification draft 3, approved 10 October 2026).

The state is x = (I, B): I the routers informed of the failure, B = A ∩ R*
the installed members of the chain-reachable subset R*_f(C) (Proposition 6;
`U_f_chain` in install_race.csv). From the origination lag γ onwards, with
δ = 0 and exponential installation delays,

    receipt   (I, B) -> (I ∪ {y}, B)   λ per frontier router (node form, the
                                       baseline) or λ·deg_I(y) (link form)
    install   (I, B) -> (I, B ∪ {v})   μ per v in (I ∩ R*) \\ B

and on [0, γ) only endpoints in R* install. Units: μ = 1, λ = 1/κ, times in
1/μ. The receipt clock is an argument everywhere (decision of 10 October).

Chain traffic loops in state x when a segment's forwarding walk (installed
routers on h+, the rest on h-, an uninstalled PLR a sink: TI-LFA repair)
returns to a router. A loop is local when it passes through the segment's PLR
and remote otherwise.

Exposure with a hold. Objective 3 releases the PLR's repair at θ_PLR + η. The
PLR is an endpoint, informed at 0, and its installation clock is independent
of every other router's, so with g_p(t) the loop probability of the other
routers' state at t with the PLR on repair (p = 0) or released (p = 1),

    E[X(η)] = ∫_0^η g_0 + ∫_η^∞ g_1 + ∫_η^∞ e^{-μ(t-η)} (g_0 - g_1) dt.

At η = 0 this is the zero-hold exposure of the full chain, which the tests
check exactly.

    python src/two_set.py    writes outputs/two_set_exposure.csv and
                             outputs/clock_check4.csv
"""

from __future__ import annotations

import itertools
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Fr
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np

import install_race as IR
import orderings as O
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
KERNELS = ("node", "link")
KINDS = ("local", "remote", "any")
KAPPAS = (Fr(1, 10), Fr(1), Fr(10))


# --- the chain for one failure ---------------------------------------------

@dataclass(frozen=True)
class Context:
    failure: str
    Gf: nx.Graph
    S: frozenset
    R: frozenset                    # R*_f(C)
    plr: str | None                 # the PLR in R*, if chain traffic reaches one
    loops: dict                     # B ⊆ R* -> {"local": 0/1, "remote": 0/1, "any": 0/1}


def _subsets(items):
    items = sorted(items)
    for r in range(len(items) + 1):
        for c in itertools.combinations(items, r):
            yield frozenset(c)


def loop_kinds(f: tuple[str, str], pre, post, B: frozenset) -> dict:
    local = remote = 0
    for a, d, _ in IR.chain_segments():
        pre_d = {u: IR.single(h) for u, h in pre[d].items()}
        post_d = {u: IR.single(h) for u, h in post[d].items()}
        plrs = {u for u, h in pre_d.items() if {u, h} == set(f)}
        out, _, cyc = IR.walk(a, d, B, pre_d, post_d, f)
        if out == IR.LOOP:
            if plrs & set(cyc):
                local = 1
            else:
                remote = 1
    return {"local": local, "remote": remote, "any": int(local or remote)}


@lru_cache(maxsize=None)
def context(failure: str) -> Context:
    s, t = sorted(failure.upper().split("-"))
    f = (s, t)
    links = IR.spec_links(T.load_spec())
    pre, post = IR.own_tables(links), IR.own_tables(links, f)
    reach = IR.chain_reach(pre, post, f)
    plrs = reach["plrs"]
    if len(plrs) > 1:
        raise ValueError(f"{s}-{t}: {len(plrs)} PLRs in R*, the hold needs one")
    R = reach["reachable"]
    return Context(failure=f"{s}-{t}", Gf=T.post_failure(T.load_graph(), s, t),
                   S=frozenset(f), R=R, plr=next(iter(plrs), None),
                   loops={B: loop_kinds(f, pre, post, B) for B in _subsets(R)})


def chain_failures() -> tuple[str, ...]:
    """The failures at which chain traffic can reach a changed route."""
    G = T.load_graph()
    return tuple(f"{s}-{t}" for s, t in T.failure_locations(G)
                 if context(f"{s}-{t}").R)


def receipt_moves(Gf, I: frozenset, kernel: str, lam):
    out = []
    for y in O.frontier(Gf, I):
        rate = lam if kernel == "node" else lam * sum(1 for z in Gf.neighbors(y) if z in I)
        out.append((y, rate))
    return out


# --- the zero-hold exposure, exact where it can be -------------------------

def _numbers(kappa, gamma):
    exact = gamma == 0 and isinstance(kappa, (int, Fr))
    if exact:
        return True, Fr(1), Fr(1) / Fr(kappa)
    return False, 1.0, 1.0 / float(kappa)


def window_start(ctx: Context, gamma, R=None) -> dict:
    """The state at γ: only endpoints in R install on [0, γ), each
    independently with probability 1 - e^{-γ}."""
    R = ctx.R if R is None else R
    W = sorted(ctx.S & R)
    if gamma == 0:
        return {(ctx.S, frozenset()): Fr(1)}
    q = 1.0 - math.exp(-gamma)
    return {(ctx.S, B): q ** len(B) * (1.0 - q) ** (len(W) - len(B))
            for B in _subsets(W)}


def window_occupation(ctx: Context, gamma, R=None) -> dict:
    """Expected time on [0, γ) in each endpoint-only installed set."""
    R = ctx.R if R is None else R
    W = sorted(ctx.S & R)
    out = {}
    for B in _subsets(W):
        k, m = len(B), len(W) - len(B)
        # ∫_0^γ (1 - e^{-u})^k e^{-m u} du, expanded binomially
        out[B] = sum(math.comb(k, j) * (-1) ** j *
                     (gamma if j + m == 0 else (1 - math.exp(-(j + m) * gamma)) / (j + m))
                     for j in range(k + 1)) if gamma else 0.0
    return out


def forward(ctx: Context, kernel: str, kappa, gamma=0, R=None) -> dict:
    """Visit probability p(x) and exit rate q(x) of every non-absorbing state
    of the chain from γ on, with installation restricted to R (R* by
    default). The chain is acyclic, each move raising |I| + |B| by one."""
    exact, one, lam = _numbers(kappa, gamma)
    R = ctx.R if R is None else R
    mu = one
    p = defaultdict(lambda: 0 * one)
    layers = defaultdict(list)
    for x, w in window_start(ctx, gamma, R).items():
        p[x] += w if exact else float(w)
        layers[len(x[0]) + len(x[1])].append(x)
    seen = set(p)
    out = {}
    for lvl in range(min(layers), ctx.Gf.number_of_nodes() + len(R) + 1):
        for x in layers.get(lvl, []):
            I, B = x
            moves = [((I | {y}, B), r) for y, r in receipt_moves(ctx.Gf, I, kernel, lam)]
            moves += [((I, B | {v}), mu) for v in sorted((I & R) - B)]
            q = sum(r for _, r in moves)
            if q == 0:
                continue                         # absorbing: no time spent
            out[x] = (p[x], q)
            for nxt, r in moves:
                p[nxt] += p[x] * r / q
                if nxt not in seen:
                    seen.add(nxt)
                    layers[len(nxt[0]) + len(nxt[1])].append(nxt)
    return out


def exposure(ctx: Context, kernel: str, kappa, gamma=0) -> dict:
    """Expected time chain traffic loops at zero hold: local, remote, any.
    Exact rationals when γ = 0 and κ is rational."""
    exact, one, _ = _numbers(kappa, gamma)
    tot = {k: 0 * one for k in KINDS}
    if gamma:                       # the window is empty at γ = 0, keep it exact
        for B, occ in window_occupation(ctx, gamma).items():
            for k in KINDS:
                tot[k] += occ * ctx.loops[B][k]
    for (I, B), (px, qx) in forward(ctx, kernel, kappa, gamma).items():
        for k in KINDS:
            if ctx.loops[B][k]:
                tot[k] += px / qx
    return tot


def hold_closed_form(kappa, eta) -> float:
    """Local exposure left after a hold η at the four looping failures, node
    form, γ = δ = 0, units of 1/μ (specification, Section 7.2)."""
    k, e = float(kappa), float(eta)
    if abs(k - 1) < 1e-12:
        return math.exp(-e) * (1.25 + e / 2)
    return (math.exp(-e) / 2 - k ** 3 * math.exp(-e / k) / (1 + k)) / (1 - k)


# --- the hold: the other routers' chain, numerically ------------------------

class RestChain:
    """The chain of every router but the PLR (whose installation is
    independent of the rest), from γ on, as a generator over its states."""

    def __init__(self, ctx: Context, kernel: str, kappa, gamma: float):
        self.ctx, self.gamma = ctx, float(gamma)
        self.mu, lam = 1.0, 1.0 / float(kappa)
        self.R = ctx.R - {ctx.plr}
        start = {x: float(w) for x, w in window_start(ctx, self.gamma, self.R).items()}
        states, index, edges = list(start), {x: i for i, x in enumerate(start)}, []
        i = 0
        while i < len(states):
            I, B = states[i]
            moves = [((I | {y}, B), r) for y, r in receipt_moves(ctx.Gf, I, kernel, lam)]
            moves += [((I, B | {v}), self.mu) for v in sorted((I & self.R) - B)]
            for nxt, r in moves:
                if nxt not in index:
                    index[nxt] = len(states)
                    states.append(nxt)
                edges.append((i, index[nxt], r))
            i += 1
        n = len(states)
        Q = np.zeros((n, n))
        for a, b, r in edges:
            Q[a, b] += r
            Q[a, a] -= r
        self.states, self.Q = states, Q
        self.pi0 = np.zeros(n)
        for x, w in start.items():
            self.pi0[index[x]] = w
        self.transient = np.array([Q[i, i] < 0 for i in range(n)])
        self.Lam = max(-Q[i, i] for i in range(n)) * 1.02 + 1e-9
        self.Pu = np.eye(n) + Q / self.Lam

    def reward(self, released: bool, kind: str) -> np.ndarray:
        plr = {self.ctx.plr} if released else set()
        return np.array([self.ctx.loops[B | plr][kind] for _, B in self.states], float)

    def at(self, tau: float) -> np.ndarray:
        """The distribution a time τ ≥ 0 after γ, by uniformisation."""
        return self._uniformise(tau, integrate=False)

    def integral(self, tau: float) -> np.ndarray:
        """∫_0^τ of the distribution after γ."""
        return self._uniformise(tau, integrate=True)

    def _uniformise(self, tau: float, integrate: bool) -> np.ndarray:
        if tau <= 0:
            return np.zeros_like(self.pi0) if integrate else self.pi0.copy()
        m = self.Lam * tau
        K = int(m + 12 * math.sqrt(m) + 60)
        logw = [-m + k * math.log(m) - math.lgamma(k + 1) for k in range(K + 1)]
        w = np.exp(np.array(logw))
        tail = 1.0 - np.cumsum(w)                    # P(N >= k + 1)
        v, acc = self.pi0.copy(), np.zeros_like(self.pi0)
        for k in range(K + 1):
            acc += (np.clip(tail[k], 0, 1) / self.Lam if integrate else w[k]) * v
            v = v @ self.Pu
        return acc

    def total(self, reward: np.ndarray) -> np.ndarray:
        """x with x_i = ∫_0^∞ E_i[reward] dt; the reward must vanish where the
        chain stops."""
        T_ = self.transient
        if np.any(reward[~T_] != 0):
            raise ValueError("reward on an absorbing state: the integral diverges")
        x = np.zeros_like(reward)
        x[T_] = np.linalg.solve(-self.Q[np.ix_(T_, T_)], reward[T_])
        return x

    def discounted(self, reward: np.ndarray) -> np.ndarray:
        """y with y_i = ∫_0^∞ e^{-μt} E_i[reward] dt."""
        return np.linalg.solve(self.mu * np.eye(len(reward)) - self.Q, reward)

    # the window [0, γ): only the other endpoint, if it is in R*, installs
    def _window(self, released: bool, kind: str):
        W = sorted(self.ctx.S & self.R)
        plr = {self.ctx.plr} if released else set()
        L = lambda B: self.ctx.loops[frozenset(B) | plr][kind]
        if not W:
            return L(()), L(())
        return L(()), L(W)                        # not installed, installed

    def window_integral(self, released, kind, a, b, discount_from=None) -> float:
        """∫_a^b g(t) dt on the window, or ∫_a^b e^{-μ(t - η)} g(t) dt when
        discount_from = η. g(t) = L0 e^{-t} + L1 (1 - e^{-t})."""
        if b <= a:
            return 0.0
        L0, L1 = self._window(released, kind)
        ea, eb = math.exp(-a), math.exp(-b)
        if discount_from is None:
            return L0 * (ea - eb) + L1 * ((b - a) - (ea - eb))
        e2 = (ea * ea - eb * eb) / 2
        return math.exp(discount_from) * (L0 * e2 + L1 * ((ea - eb) - e2))


def exposure_with_hold(ctx: Context, kernel: str, kappa, gamma: float, eta: float,
                       chain: RestChain | None = None) -> dict:
    """E[X(η)] for a release at θ_PLR + η: local, remote and any."""
    if ctx.plr is None:
        return {k: float(v) for k, v in exposure(ctx, kernel, kappa, gamma).items()}
    rc = chain or RestChain(ctx, kernel, kappa, gamma)
    g, mu = rc.gamma, rc.mu
    out = {}
    for kind in KINDS:
        L0, L1 = rc.reward(False, kind), rc.reward(True, kind)
        x1, y0, y1 = rc.total(L1), rc.discounted(L0), rc.discounted(L1)
        if eta >= g:
            A0 = rc.window_integral(False, kind, 0, g) + rc.integral(eta - g) @ L0
            pi = rc.at(eta - g)
            G1, H0, H1 = pi @ x1, pi @ y0, pi @ y1
        else:
            A0 = rc.window_integral(False, kind, 0, eta)
            G1 = rc.window_integral(True, kind, eta, g) + rc.pi0 @ x1
            d = math.exp(-mu * (g - eta))
            H0 = rc.window_integral(False, kind, eta, g, eta) + d * (rc.pi0 @ y0)
            H1 = rc.window_integral(True, kind, eta, g, eta) + d * (rc.pi0 @ y1)
        out[kind] = float(A0 + G1 + H0 - H1)
    return out


def floor(ctx: Context, kernel: str, kappa, gamma: float, kind: str = "any",
          chain: RestChain | None = None) -> float:
    """lim η -> ∞ of E[X(η)]: the exposure no hold at the PLR removes."""
    if ctx.plr is None:
        return float(exposure(ctx, kernel, kappa, gamma)[kind])
    rc = chain or RestChain(ctx, kernel, kappa, gamma)
    L0 = rc.reward(False, kind)
    return float(rc.window_integral(False, kind, 0, rc.gamma) + rc.pi0 @ rc.total(L0))


# --- the receipt layer (Proposition 1) and the clock comparison --------------

def receipt_law(Gf, S: frozenset, kernel: str) -> dict:
    """P(the informed set passes through I), receipt chain alone, exact."""
    p = defaultdict(Fr)
    p[S] = Fr(1)
    by = defaultdict(list)
    for I in O.seed_connected_sets(Gf, S):
        by[len(I)].append(I)
    for k in sorted(by):
        for I in by[k]:
            moves = receipt_moves(Gf, I, kernel, Fr(1))
            tot = sum(r for _, r in moves)
            for y, r in moves:
                p[I | {y}] += p[I] * r / tot
    return dict(p)


def receipt_entry(ctx: Context, kernel: str, kappa) -> dict:
    """P(the two-set chain enters each informed set), from the forward pass."""
    enter = defaultdict(Fr)
    enter[ctx.S] = Fr(1)
    _, _, lam = _numbers(kappa, 0)
    for (I, B), (px, qx) in forward(ctx, kernel, kappa).items():
        for y, r in receipt_moves(ctx.Gf, I, kernel, lam):
            enter[I | {y}] += px * r / qx
    return dict(enter)


def ordering_summary(failure: str) -> dict:
    """Ordering-level law under both clocks: total-variation distance from
    uniform and max/min P(σ) (the earlier document's Verification Check 4)."""
    s, t = sorted(failure.split("-"))
    Gf = T.post_failure(T.load_graph(), s, t)
    S = frozenset((s, t))
    pn, pl = [], []
    for sigma in O.enumerate_orderings(Gf, S):
        A, a, b = set(S), Fr(1), Fr(1)
        for v in sigma:
            F = O.frontier(Gf, frozenset(A))
            deg = {y: sum(1 for x in Gf.neighbors(y) if x in A) for y in F}
            a *= Fr(1, len(F))
            b *= Fr(deg[v], sum(deg.values()))
            A.add(v)
        pn.append(a)
        pl.append(b)
    n = len(pn)
    u = Fr(1, n)
    assert sum(pn) == 1 and sum(pl) == 1
    return {"failure": f"{s}-{t}", "orderings": n,
            "tv_node": float(sum(abs(x - u) for x in pn) / 2),
            "tv_link": float(sum(abs(x - u) for x in pl) / 2),
            "maxmin_node": float(max(pn) / min(pn)),
            "maxmin_link": float(max(pl) / min(pl))}


# --- report --------------------------------------------------------------------

HOLDS = (1.0, 3.0, 5.0)


def exposure_rows() -> list[dict]:
    rows = []
    for failure in chain_failures():
        ctx = context(failure)
        for kernel in KERNELS:
            for kappa in KAPPAS:
                for gamma in (0, 1):
                    zero = exposure(ctx, kernel, kappa, gamma)
                    row = {"failure": failure, "plr": ctx.plr or "",
                           "kernel": kernel, "kappa": str(kappa), "gamma": gamma}
                    for k in KINDS:
                        row[f"E_{k}"] = f"{float(zero[k]):.6f}"
                    if ctx.plr:
                        rc = RestChain(ctx, kernel, kappa, gamma)
                        fl = floor(ctx, kernel, kappa, gamma, "any", rc)
                        row["floor_any"] = f"{fl:.6f}"
                        tot = float(zero["any"])
                        row["removable_share"] = f"{(tot - fl) / tot:.6f}" if tot else ""
                        for eta in HOLDS:
                            h = exposure_with_hold(ctx, kernel, kappa, gamma, eta, rc)
                            row[f"E_any_hold{eta:g}"] = f"{h['any']:.6f}"
                    rows.append(row)
    return rows


def main() -> int:
    rows = exposure_rows()
    P.write_csv(OUT / "two_set_exposure.csv", rows)
    print(f"\n  two-set exposure, zero hold and holds {HOLDS}, units of 1/mu\n")
    print(f"  {'failure':11}{'clock':6}{'kappa':7}{'gamma':7}{'local':>9}{'remote':>9}"
          f"{'any':>9}{'floor':>9}{'share':>8}")
    for r in rows:
        print(f"  {r['failure']:11}{r['kernel']:6}{r['kappa']:7}{r['gamma']!s:7}"
              f"{float(r['E_local']):9.3f}{float(r['E_remote']):9.3f}{float(r['E_any']):9.3f}"
              f"{float(r.get('floor_any') or 0):9.3f}"
              + (f"{100 * float(r['removable_share']):7.1f}%"
                 if r.get("removable_share") else f"{'-':>8}"))
    check = [ordering_summary(f"{s}-{t}") for s, t in T.failure_locations(T.load_graph())]
    P.write_csv(OUT / "clock_check4.csv", check)
    print(f"\n  written  outputs/two_set_exposure.csv  outputs/clock_check4.csv\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
