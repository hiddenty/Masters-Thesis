"""
Analysis L's fluid model (study/protocol.md, Section 8.2).

Time runs from the failure (0) to the end of the window in intervals over
which every router's state for every destination is fixed (routing.py).
Within an interval each flow follows a fixed list of directed links, or
loops, or is lost at a PLR that has not yet detected the failure.

Links are FIFO queues with no propagation delay. A link is busy while its
queue holds anything or its input exceeds its capacity C; a busy link sends
C, an idle one sends what arrives. Every flow through a link leaves it at
the same fraction s = output / input of what it brought, and while the
buffer is full the overflow, input - C, is lost in proportion to each
flow's input. A busy period with no input drains its backlog at C, counted
as delivered. Between changes of mode (a queue filling, filling up, or
emptying) every rate is constant, so the model steps from one change to the
next exactly, solving the fractions s as a fixed point over the links.

A flow that reaches a forwarding loop is lost from then on; each link of a
cycle of k links carries the flow's arriving rate times (64 - hops already
taken) / k as circulating load, which takes capacity but delivers nothing.

Bytes are counted twice: on the wire, with (S + 48 + 16n) / S times a
flow's bytes on a stretch where it carries n SIDs, and as the flow's own
("inner") bytes, in which offered equals delivered plus lost plus queued
(Gate 2, G2b).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import routing as RT

QEPS = 1e-9         # bytes: a queue this close to 0 or B is at it
STREAM_PPS = 2000.0
STREAM_BYTES = 112  # IPv6 40 + UDP 8 + 64 bytes of payload


@dataclass
class Struct:
    """One interval's forwarding, as arrays over flows (F) and hops (K)."""
    P: np.ndarray          # (F, K) link index, -1 past the flow's last link
    NS: np.ndarray         # (F, K) SIDs carried on that hop, 0 native
    end: np.ndarray        # (F,) 0 delivered, 1 dead, 2 loop
    PH: np.ndarray         # (F, L) circulating load per unit of arriving rate

    @property
    def valid(self):
        return self.P >= 0


def build(traces: list, L: int) -> Struct:
    F = len(traces)
    K = max(1, max(len(t.links) for t in traces))
    P = -np.ones((F, K), int)
    NS = np.zeros((F, K), int)
    end = np.zeros(F, int)
    PH = np.zeros((F, L))
    for f, t in enumerate(traces):
        n = len(t.links)
        P[f, :n] = t.links
        NS[f, :n] = t.sids
        end[f] = {"delivered": 0, "dead": 1, "loop": 2}[t.end]
        if t.end == "loop" and t.cycle:
            share = max(RT.HOP_LIMIT - t.hops, 0) / len(t.cycle)
            for l in t.cycle:
                PH[f, l] += share
    return Struct(P, NS, end, PH)


def wire(S: Struct, size: np.ndarray) -> np.ndarray:
    """(F, K) wire bytes per inner byte; size: (F,) inner packet size."""
    W = np.where(S.NS > 0, (size[:, None] + 48 + 16 * S.NS) / size[:, None], 1.0)
    return np.where(S.valid, W, 0.0)


class Tally:
    def __init__(self, F: int, L: int):
        self.delivered = np.zeros(F)
        self.instant = np.zeros(F)
        self.loop = np.zeros(F)
        self.cong = np.zeros(F)
        self.sent = np.zeros(L)        # wire bytes sent per link
        self.encap = np.zeros(L)       # of which in encapsulated packets
        self.header = np.zeros(L)      # of which outer headers
        self.peak = np.zeros(L)        # bytes queued, highest
        self.loop_s = np.zeros(F)      # seconds each flow spent looping


def run(intervals, r: np.ndarray, size: np.ndarray, C: np.ndarray, B: np.ndarray,
        init: Struct, failed: tuple, t_end_s: float) -> dict:
    """intervals: [(t0_s, t1_s, Struct)] covering 0..t_end_s; r: (F,) inner
    bytes/s; C, B: (L,) bytes/s and bytes; init: the forwarding before the
    failure, whose overloaded links start with a full buffer; failed: the
    failed link's two directions, whose queues are lost at 0."""
    F, L = len(r), len(C)
    T = Tally(F, L)
    Q = np.zeros(L)
    Qw = np.zeros((F, L))
    Qi = np.zeros((F, L))
    Qph = np.zeros(L)

    # the queues the failure finds: full where the old routing overloaded a link
    W0 = wire(init, size)
    fin = r[:, None] * W0
    lin = np.bincount(init.P[init.valid], fin[init.valid], minlength=L)
    over = lin > C * (1 + 1e-12)
    q0 = np.zeros(F)
    if over.any():
        for l in np.flatnonzero(over):
            on = init.P == l
            share = (fin * on).sum(axis=1) / lin[l]
            wf = np.where(on, W0, 0).sum(axis=1) / np.maximum(on.sum(axis=1), 1)
            Qw[:, l] = B[l] * share
            Qi[:, l] = np.where(wf > 0, Qw[:, l] / np.where(wf > 0, wf, 1), 0)
            Q[l] = B[l]
        q0 = Qi.sum(axis=1)
        T.peak = Q.copy()
    for l in failed:
        T.instant += Qi[:, l]
        Qw[:, l] = 0
        Qi[:, l] = 0
        Q[l] = 0
        Qph[l] = 0

    for t0, t1, S in intervals:
        W = wire(S, size)
        valid = S.valid
        Pc = np.where(valid, S.P, 0)
        dur = t1 - t0
        t = 0.0
        guard = 0
        while dur - t > 1e-15:
            guard += 1
            if guard > 100_000:
                raise RuntimeError("the queue model is not progressing")
            rest = dur - t
            # --- idle interval: no queue, no overload -> one step to its end
            if not (Q > QEPS).any():
                fin = r[:, None] * W
                lin = np.bincount(S.P[valid], fin[valid], minlength=L) + r @ S.PH
                if (lin <= C * (1 + 1e-12)).all():
                    _account(T, S, W, fin, np.ones(L), lin, r, r @ S.PH, np.zeros(L, bool), rest, valid, Pc)
                    T.loop_s += np.where(S.end == 2, rest, 0)
                    t = dur
                    break
            # --- busy: the fractions s as a fixed point
            s = np.ones(L)
            for _ in range(200):
                sg = np.where(valid, s[Pc], 1.0)
                cp = np.cumprod(sg, axis=1)
                thr = np.concatenate([np.ones((F, 1)), cp[:, :-1]], axis=1)
                fin = r[:, None] * W * thr
                arrive = r * cp[:, -1]
                ph = arrive @ S.PH
                lin = np.bincount(S.P[valid], fin[valid], minlength=L) + ph
                busy = (Q > QEPS) | (lin > C * (1 + 1e-12))
                s_new = np.where(busy & (lin > 0), C / np.where(lin > 0, lin, 1), 1.0)
                if np.abs(s_new - s).max() <= 1e-15 * max(1.0, np.abs(s).max()):
                    s = s_new
                    break
                s = s_new
            else:
                raise RuntimeError("the link fractions did not converge")
            sg = np.where(valid, s[Pc], 1.0)
            cp = np.cumprod(sg, axis=1)
            thr = np.concatenate([np.ones((F, 1)), cp[:, :-1]], axis=1)
            fin = r[:, None] * W * thr
            arrive = r * cp[:, -1]
            ph = arrive @ S.PH
            lin = np.bincount(S.P[valid], fin[valid], minlength=L) + ph
            busy = (Q > QEPS) | (lin > C * (1 + 1e-12))
            full = busy & (Q >= B - QEPS) & (lin > C)
            # --- the next change of mode
            tau = rest
            fill = busy & ~full & (lin > C)
            if fill.any():
                tau = min(tau, ((B[fill] - Q[fill]) / (lin[fill] - C[fill])).min())
            drain = (Q > QEPS) & (lin < C)
            if drain.any():
                tau = min(tau, (Q[drain] / (C[drain] - lin[drain])).min())
            tau = max(tau, 0.0)
            _account(T, S, W, fin, s, lin, arrive, ph, full, tau, valid, Pc)
            T.loop_s += np.where(S.end == 2, tau, 0)
            # queue contents: what came in and did not leave, where not lost
            d = fin * (1 - sg)
            keep = valid & ~full[Pc]
            if keep.any():
                np.add.at(Qw, (np.nonzero(keep)[0], S.P[keep]), (d * tau)[keep])
                np.add.at(Qi, (np.nonzero(keep)[0], S.P[keep]), (d / np.where(W > 0, W, 1) * tau)[keep])
            Qph += np.where(full, 0.0, ph * (1 - s) * tau)
            # a backlog with nothing arriving drains at C, delivered
            empty_in = (Q > QEPS) & (lin <= 0)
            for l in np.flatnonzero(empty_in):
                out = min(C[l] * tau, Q[l])
                frac = out / Q[l]
                T.delivered += Qi[:, l] * frac
                T.sent[l] += out
                Qw[:, l] *= 1 - frac
                Qi[:, l] *= 1 - frac
                Qph[l] *= 1 - frac
            Q = np.where(busy & ~full, Q + (lin - C) * tau, Q)
            Q = np.where(np.abs(Q - B) <= QEPS, B, Q)
            Q = np.where(Q <= QEPS, 0.0, Q)
            Q = np.minimum(Q, B)
            T.peak = np.maximum(T.peak, Q)
            t += tau
            if tau <= 1e-15 and not (fill.any() or drain.any()):
                t = dur

    queued = Qi.sum(axis=1)
    offered = r * t_end_s
    return {"tally": T, "queued": queued, "offered": offered, "initial": q0, "Q": Q}


def _account(T: Tally, S: Struct, W, fin, s, lin, arrive, ph, full, tau, valid, Pc):
    """Add one step of constant rates to the tallies."""
    if tau <= 0:
        return
    sg = np.where(valid, s[Pc], 1.0)
    out = fin * sg
    lost = np.where(valid & full[Pc], fin - out, 0.0)
    Winv = np.where(W > 0, 1 / np.where(W > 0, W, 1), 0)
    T.cong += (lost * Winv).sum(axis=1) * tau
    T.delivered += np.where(S.end == 0, arrive, 0.0) * tau
    T.instant += np.where(S.end == 1, arrive, 0.0) * tau
    T.loop += np.where(S.end == 2, arrive, 0.0) * tau
    sent = np.bincount(S.P[valid], out[valid], minlength=len(lin)) + ph * s
    T.sent += sent * tau
    enc = valid & (S.NS > 0)
    T.encap += np.bincount(S.P[enc], out[enc], minlength=len(lin)) * tau
    T.header += np.bincount(S.P[enc], (out * (1 - Winv))[enc], minlength=len(lin)) * tau
