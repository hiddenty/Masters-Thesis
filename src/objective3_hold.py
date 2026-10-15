"""
Objective 3: the hold at the PLR, designed on the two-set chain (P1, node
form; the link form as sensitivity) at the calibrated rates, and checked by
replaying the testbed's measured episodes.

The action (specification, Section 7.2): the PLR keeps traffic for the
protected destination on its TI-LFA repair until theta_PLR + eta, eta after
its own installation, as RFC 8333's local convergence delay does. The repair
reaches the destination whatever has installed (Proposition 8), so the hold
costs only eta more on the repair path. A hold acts on the cycle through the
PLR; a remote cycle is entered before traffic reaches the PLR, so E[X_rem]
is a floor no hold at the PLR removes.

- E[X(eta)], local, remote and any, from the chain (two_set.exposure_with_hold)
  on a grid of eta, in ms, with the specification's closed form for the local
  part as a check;
- the design: the shortest eta that removes 90, 95 and 99% of the exposure a
  hold can remove, and the residual floor; its range over the bootstrap
  intervals of kappa and mu;
- the replay: every kept calibration and evaluation episode at a looping
  failure walked again, on each mover's installation of its route to the
  segment's destination, with the PLR's moved eta later
  and every other router's measured installation as it was (a hold at the
  PLR changes no other router's convergence), giving the testbed's own E[X(eta)].

    python src/objective3_hold.py   report; outputs/o3_hold_curve.csv, o3_hold_design.csv
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

import calibrate as C
import evaluate as E
import objective2_two_set as O2
import provenance as P
import two_set as TS

OUT = Path(__file__).resolve().parent.parent / "outputs"
ETAS_MS = tuple(x / 2 for x in range(0, 31))          # 0 to 15 ms
TARGETS = (0.90, 0.95, 0.99)
REPLAY_ETAS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)


def chain_curve(failure: str, form: str, kappa: float, mu: float, etas_ms=ETAS_MS) -> list[dict]:
    """E[X(eta)] in ms on the chain, local, remote and any."""
    ctx = TS.context(failure)
    rc = TS.RestChain(ctx, form, kappa, 0.0)
    rows = []
    for eta in etas_ms:
        h = TS.exposure_with_hold(ctx, form, kappa, 0.0, eta * mu, rc)
        row = {"failure": ctx.failure, "form": form, "eta_ms": eta,
               **{f"{k}_ms": h[k] / mu for k in ("local", "remote", "any")}}
        if form == "node":
            row["local_closed_ms"] = TS.hold_closed_form(kappa, eta * mu) / mu
        rows.append(row)
    return rows


def design_hold(failure: str, form: str, kappa: float, mu: float, target: float) -> dict:
    """The shortest eta (ms) leaving at most (1 - target) of the exposure a
    hold can remove, by bisection on the chain (E[X(eta)] decreases in eta)."""
    ctx = TS.context(failure)
    rc = TS.RestChain(ctx, form, kappa, 0.0)
    e0 = TS.exposure_with_hold(ctx, form, kappa, 0.0, 0.0, rc)["any"]
    fl = TS.floor(ctx, form, kappa, 0.0, "any", rc)
    goal = fl + (1 - target) * (e0 - fl)
    f = lambda x: TS.exposure_with_hold(ctx, form, kappa, 0.0, x, rc)["any"] - goal
    lo, hi = 0.0, 1.0
    while f(hi) > 0:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return {"failure": ctx.failure, "form": form, "target": target, "eta_ms": hi / mu,
            "eta_mu": hi, "zero_hold_ms": e0 / mu, "floor_ms": fl / mu,
            "left_ms": (fl + (1 - target) * (e0 - fl)) / mu,
            "left_share_of_total": (fl + (1 - target) * (e0 - fl)) / e0}


def closed_form_eta(kappa: float, target: float) -> float:
    """mu * eta that leaves (1 - target) of the zero-hold local exposure,
    from the closed form (node form, gamma = delta = 0)."""
    e0 = TS.hold_closed_form(kappa, 0.0)
    lo, hi = 0.0, 1.0
    while TS.hold_closed_form(kappa, hi) > (1 - target) * e0:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if TS.hold_closed_form(kappa, mid) > (1 - target) * e0 else (lo, mid)
    return hi


def asymptotic_eta(kappa: float, target: float) -> float:
    """mu * eta from the slow term alone (kappa < 1): the residual is
    e^{-mu eta} / (2 (1 - kappa)) over the zero-hold value, so
    mu eta = ln(c / (1 - target)) with c = 1 / (2 (1 - kappa) E0)."""
    c = 1.0 / (2 * (1 - kappa) * TS.hold_closed_form(kappa, 0.0))
    return math.log(c / (1 - target))


def replay(episodes, etas_ms=REPLAY_ETAS, seed: int = C.SEED) -> list[dict]:
    """The testbed's E[X(eta)]: each episode at a looping failure walked with
    the PLR's measured installation moved eta later."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in C.LOOPING:
        w = C.walk_for(f)
        plr = C.plr_and_next_hop(f)[0]
        thetas = []
        for e in episodes:
            if e.failure != f:
                continue
            th = {v: C._ms(e.rows[v].get(f"install_{w.dst}_us")) if v in e.rows else None
                  for v in w.movers}
            if all(x is not None for x in th.values()):
                thetas.append(th)
        if not thetas:
            continue
        base = None
        for eta in etas_ms:
            vals = []
            for th in thetas:
                t = dict(th)
                t[plr] += eta
                vals.append(C.walk_exposure(w, t))
            row = {"failure": f, "eta_ms": eta, "episodes": len(vals)}
            for k in ("any", "local", "remote"):
                m, lo, hi = C.mean_ci([v[k] for v in vals], rng, 4000)
                row.update({f"{k}_ms": m, f"{k}_lo": lo, f"{k}_hi": hi})
            row["looping_share"] = float(np.mean([v["any"] > 0 for v in vals]))
            base = row["any_ms"] if base is None else base
            row["any_left"] = row["any_ms"] / base if base else None
            rows.append(row)
    return rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    par = O2.calibrated()
    mu, kn, kl = par["mu"], par["kappa_node"], par["kappa_link"]
    print(f"Objective 3, the hold at the PLR: chain P1 at mu {mu:.4f}/ms, kappa node {kn:.4f}, "
          f"link {kl:.4f}; gamma = delta = 0\n")

    curves = []
    for f in C.LOOPING:
        for form, k in (("node", kn), ("link", kl)):
            curves += chain_curve(f, form, k, mu)
    worst = max(abs(r["local_ms"] - r["local_closed_ms"]) for r in curves if r["form"] == "node")
    print(f"  chain against the closed form for the local part, node form: largest difference "
          f"{worst:.2e} ms over {len(ETAS_MS)} holds and four failures")
    print("\n  E[X(eta)], any, ms (node form; link form in brackets)")
    show = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0)
    print(f"  {'failure':10s}" + "".join(f"{('eta ' + format(e, 'g')):>16s}" for e in show))
    for f in C.LOOPING:
        n = {r["eta_ms"]: r for r in curves if r["failure"] == f and r["form"] == "node"}
        l = {r["eta_ms"]: r for r in curves if r["failure"] == f and r["form"] == "link"}
        print(f"  {f:10s}" + "".join(f"{n[e]['any_ms']:8.3f} ({l[e]['any_ms']:.3f})" for e in show))

    design = []
    for f in C.LOOPING:
        for form, k in (("node", kn), ("link", kl)):
            for t in TARGETS:
                design.append(design_hold(f, form, k, mu, t))
    print("\n  the shortest hold removing 90 / 95 / 99% of what a hold can remove (ms), and what is left")
    for f in C.LOOPING:
        for form in C.FORMS:
            d = [x for x in design if x["failure"] == f and x["form"] == form]
            print(f"  {f:10s} {form:5s} " + " / ".join(f"{x['eta_ms']:5.2f}" for x in d)
                  + f"   floor {d[0]['floor_ms']:.3f} ms of {d[0]['zero_hold_ms']:.3f}; left at 95%: "
                    f"{d[1]['left_ms']:.3f} ms ({d[1]['left_share_of_total']:.0%} of the zero-hold total)")
    for t in TARGETS:
        x = closed_form_eta(kn, t)
        print(f"  closed form, local, node: {t:.0%} needs mu eta = {x:.3f}, eta = {x / mu:.2f} ms "
              f"(slow-term rule ln(c/(1-target)): {asymptotic_eta(kn, t) / mu:.2f} ms)")
    corners = [(k, m) for k in (par["kappa_node_lo"], par["kappa_node_hi"])
               for m in (par["mu_lo"], par["mu_hi"])]
    e95 = [closed_form_eta(k, 0.95) / m for k, m in corners]
    print(f"  over the bootstrap intervals of kappa ({par['kappa_node_lo']:.3f}-{par['kappa_node_hi']:.3f}) "
          f"and mu ({par['mu_lo']:.3f}-{par['mu_hi']:.3f}/ms), the 95% hold runs {min(e95):.2f}-{max(e95):.2f} ms")

    print("\n  the testbed replayed: kept episodes, the PLR's installation moved eta later (ms)")
    held = tuple(round(closed_form_eta(kn, t) / mu, 2) for t in TARGETS)
    grid = tuple(sorted(set(REPLAY_ETAS) | set(held)))
    print(f"  the chain's design holds {', '.join(format(h, 'g') for h in held)} ms are in the grid")
    reps = []
    for name, eps in (("calibration", C.subsets(C.load())["kept"]),
                      ("evaluation", C.subsets(E.load())["kept"])):
        rr = replay(eps, grid)
        reps += [{"set": name, **r} for r in rr]
        print(f"  {name}")
        for f in C.LOOPING:
            rs = [r for r in rr if r["failure"] == f]
            p1 = {round(e, 2): v for e, v in zip(grid, (TS.exposure_with_hold(
                TS.context(f), "node", kn, 0.0, e * mu)["any"] / mu for e in grid))}
            for r in rs:
                r["P1_any_ms"] = p1[round(r["eta_ms"], 2)]
            print(f"    {f:10s} n={rs[0]['episodes']:3d}  " + "  ".join(
                f"{r['eta_ms']:g}: {r['any_ms']:.3f} ({r['any_left']:.0%}; P1 {r['P1_any_ms']:.3f})"
                for r in rs))
    if not a.no_write:
        P.write_csv(OUT / "o3_hold_curve.csv", curves)
        P.write_csv(OUT / "o3_hold_design.csv", design)
        P.write_csv(OUT / "o3_hold_replay.csv", reps)
        print("\n  written  outputs/o3_hold_curve.csv  outputs/o3_hold_design.csv  outputs/o3_hold_replay.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
