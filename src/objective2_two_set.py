"""
Objective 2, recomputed from the two-set chain (decided 10 Oct 2026) at the
rates calibrated in step 9 (Femi's decision of 15 Oct 2026: P1, the
specification's analytic chain with the node receipt clock, is the model;
the link form is the sensitivity case).

For each of the fourteen failures, both receipt clocks, at the calibrated
kappa and mu (outputs/calibration_parameters.csv), with gamma = delta = 0:

- expected chain loop time at zero hold, local, remote and any, in units of
  1/mu and in ms (specification, Section 7);
- the probability that chain traffic loops at all;
- the time the PLR's repair carries the protected destination, E[theta_PLR];
- the factorisation of E[X] by level l = |I| - |S| + |B| of the lumped
  chain, E[X] = sum_l pi_l E[G_l] + sum_l Cov_l, with pi_l the probability
  that the state at level l loops, G_l its holding time and Cov_l = E[L G]_l
  - pi_l E[G_l] (the earlier Objective 2's formula, on the new chain).

gamma = 0 because a router's installation clock starts at its own
information (step 9, item 2: every endpoint installs at least 10.78 ms after
its own transmission, as other routers do after receipt), so the
specification's origination window is empty in the testbed's terms. delta
drops out of loop exposure (Proposition 4).

    python src/objective2_two_set.py   report; outputs/o2_exposure.csv, o2_levels.csv
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import calibrate as C
import provenance as P
import topology as T
import two_set as TS

OUT = Path(__file__).resolve().parent.parent / "outputs"
KINDS = ("local", "remote", "any")


def calibrated(outputs: Path = OUT) -> dict:
    """mu (per ms) and kappa by form, with their bootstrap 95% intervals."""
    rows = {r["estimate"]: r for r in C._rows(outputs / "calibration_parameters.csv")}
    f = lambda k, c: float(rows[k][c]) if rows[k][c] != "" else None
    return {"mu": f("mu", "value"), "mu_lo": f("mu", "lo"), "mu_hi": f("mu", "hi"),
            **{f"kappa_{form}": f(f"kappa_{form}", "value") for form in C.FORMS},
            **{f"kappa_{form}_lo": f(f"kappa_{form}", "lo") for form in C.FORMS},
            **{f"kappa_{form}_hi": f(f"kappa_{form}", "hi") for form in C.FORMS}}


def failures() -> list[str]:
    G = T.load_graph()
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


def loop_probability(ctx: TS.Context, kernel: str, kappa, kind: str = "any") -> float:
    """Probability that the chain ever enters a state whose walk loops: the
    mass that reaches a loop state before having visited one."""
    _, _, lam = TS._numbers(float(kappa), 1.0)
    clean = defaultdict(float)
    clean[(ctx.S, frozenset())] = 1.0
    hit = 0.0
    start = (ctx.S, frozenset())
    if ctx.loops[start[1]][kind]:
        return 1.0
    frontier = {0: [start]}
    seen = {start}
    for lvl in range(ctx.Gf.number_of_nodes() + len(ctx.R) + 1):
        for x in frontier.get(lvl, []):
            I, B = x
            moves = [((I | {y}, B), r) for y, r in TS.receipt_moves(ctx.Gf, I, kernel, lam)]
            moves += [((I, B | {v}), 1.0) for v in sorted((I & ctx.R) - B)]
            q = sum(r for _, r in moves)
            if q == 0:
                continue
            for nxt, r in moves:
                w = clean[x] * r / q
                if ctx.loops[nxt[1]][kind]:
                    hit += w
                    continue
                clean[nxt] += w
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.setdefault(lvl + 1, []).append(nxt)
    return hit


def levels(ctx: TS.Context, kernel: str, kappa, kind: str = "any") -> list[dict]:
    """E[X] by level of the lumped chain (units of 1/mu): pi_l, E[G_l],
    E[L G]_l and Cov_l. Each sample path visits one state per level."""
    acc = defaultdict(lambda: {"mass": 0.0, "pi": 0.0, "G": 0.0, "LG": 0.0})
    for (I, B), (px, qx) in TS.forward(ctx, kernel, float(kappa), 0).items():
        l = len(I) - len(ctx.S) + len(B)
        L = ctx.loops[B][kind]
        a = acc[l]
        a["mass"] += float(px)
        a["pi"] += float(px) * L
        a["G"] += float(px) / float(qx)
        a["LG"] += float(px) * L / float(qx)
    out = []
    for l in sorted(acc):
        a = acc[l]
        out.append({"level": l, "mass": a["mass"], "pi": a["pi"], "E_G": a["G"],
                    "E_LG": a["LG"], "cov": a["LG"] - a["pi"] * a["G"]})
    return out


def exposure_table(par: dict) -> list[dict]:
    rows = []
    for f in failures():
        ctx = TS.context(f)
        for form in C.FORMS:
            k = par[f"kappa_{form}"]
            row = {"failure": ctx.failure, "form": form, "kappa": k, "mu_per_ms": par["mu"],
                   "plr": ctx.plr or "", "R_star": " ".join(sorted(ctx.R)),
                   "cycles": "; ".join(sorted({kd for B, v in ctx.loops.items()
                                               for kd in ("local", "remote") if v[kd]}))}
            if ctx.R:
                e = TS.exposure(ctx, form, k)
                for kind in KINDS:
                    row[f"E_{kind}_mu"] = float(e[kind])
                    row[f"E_{kind}_ms"] = float(e[kind]) / par["mu"]
                row["P_loop"] = loop_probability(ctx, form, k, "any")
                row["P_loop_local"] = loop_probability(ctx, form, k, "local")
                row["P_loop_remote"] = loop_probability(ctx, form, k, "remote")
            else:
                for kind in KINDS:
                    row[f"E_{kind}_mu"] = row[f"E_{kind}_ms"] = 0.0
                row["P_loop"] = row["P_loop_local"] = row["P_loop_remote"] = 0.0
            # the PLR's repair carries the protected destination until theta_PLR
            row["repair_ms"] = 1.0 / par["mu"] if ctx.plr else 0.0
            rows.append(row)
    return rows


def local_closed_form(kappa: float) -> float:
    """mu E[X_loc] at zero hold, node form, gamma = 0 (specification 7.1):
    kappa + 1 / (2 (1 + kappa)), the same at all four looping failures."""
    return kappa + 1.0 / (2.0 * (1.0 + kappa))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    par = calibrated()
    rows = exposure_table(par)
    print(f"Objective 2 from the two-set chain at the calibrated rates: mu {par['mu']:.4f}/ms "
          f"(1/mu {1 / par['mu']:.2f} ms), kappa node {par['kappa_node']:.4f}, link "
          f"{par['kappa_link']:.4f}; gamma = delta = 0\n")
    print(f"  {'failure':10s} {'form':5s} {'local':>7s} {'remote':>7s} {'any':>7s}   (ms)"
          f"  {'P(loop)':>8s} {'local':>6s} {'remote':>6s}  {'repair':>7s}  R*")
    for r in rows:
        if not r["R_star"] and r["form"] == "link":
            continue
        print(f"  {r['failure']:10s} {r['form']:5s} {r['E_local_ms']:7.3f} {r['E_remote_ms']:7.3f} "
              f"{r['E_any_ms']:7.3f}        {r['P_loop']:8.3f} {r['P_loop_local']:6.3f} "
              f"{r['P_loop_remote']:6.3f}  {r['repair_ms']:7.2f}  {r['R_star'] or '(none)'}")
    k = par["kappa_node"]
    print(f"\n  local exposure at the four looping failures, node form: (kappa + 1/(2(1+kappa)))/mu "
          f"= {local_closed_form(k) / par['mu']:.3f} ms; over the bootstrap intervals of kappa and "
          f"mu {local_closed_form(par['kappa_node_lo']) / par['mu_hi']:.3f}-"
          f"{local_closed_form(par['kappa_node_hi']) / par['mu_lo']:.3f} ms")

    lv_rows = []
    print("\n  E[X] by level, node form (ms): pi_l, E[G_l], E[L G]_l, Cov_l; levels with pi_l > 0")
    for f in failures():
        ctx = TS.context(f)
        if not any(v["any"] for v in ctx.loops.values()):
            continue
        for kind in ("any", "local", "remote"):
            if not any(v[kind] for v in ctx.loops.values()):
                continue
            lv = levels(ctx, "node", k, kind)
            tot = sum(x["E_LG"] for x in lv)
            fac = sum(x["pi"] * x["E_G"] for x in lv)
            cov = sum(x["cov"] for x in lv)
            for x in lv:
                lv_rows.append({"failure": ctx.failure, "kind": kind, "form": "node", **x,
                                "E_G_ms": x["E_G"] / par["mu"], "E_LG_ms": x["E_LG"] / par["mu"],
                                "cov_ms": x["cov"] / par["mu"]})
            if kind == "any":
                top = sorted(lv, key=lambda x: -x["E_LG"])[:3]
                print(f"  {ctx.failure:10s} E[X] {tot / par['mu']:.3f} = sum pi E[G] "
                      f"{fac / par['mu']:.3f} + sum Cov {cov / par['mu']:+.3f}; largest levels "
                      + ", ".join(f"l={x['level']} ({x['E_LG'] / par['mu']:.3f}, pi {x['pi']:.2f})"
                                  for x in top))
    if not a.no_write:
        P.write_csv(OUT / "o2_exposure.csv", rows)
        P.write_csv(OUT / "o2_levels.csv", lv_rows)
        print("\n  written  outputs/o2_exposure.csv  outputs/o2_levels.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
