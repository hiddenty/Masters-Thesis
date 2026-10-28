"""
Chapter 4, Section 4.2: every check of Chapter 3's convergence and
reconvergence results on the testbed, in one report (work plan, step 7,
28 October 2026). Kept episodes throughout; the failure campaigns are the
calibration (fitted) and the evaluation (held out, predictions recorded
before it, c457cae).

  R. The rates Algorithm 3.4 takes, and the timer, with a stratified
     bootstrap of the calibration episodes for their joint uncertainty.
  P. Proposition 3.1 and 3.2. Reconvergence after each failure against the
     network chain started at both endpoints; the locator campaign against
     its record (outputs/locator_report.txt) and, descriptively, where its
     error lies (outputs/locator_explain.txt).
  D. The drop without TI-LFA (Section 3.2.2): the PLR's installation after
     its own detection, against l + delta + 1/mu.
  L. Loops under TI-LFA: every loop on a pair of Table 3.4 (Algorithm 3.1);
     how often each pair loops against Propositions 3.3 and 3.4; its mean
     loop time; and the mean length of a loop that forms, E[X]/P (Eq. 3.8).

    python src/section42.py [--boot 2000] -> outputs/section42_report.txt, section42.csv
"""

from __future__ import annotations

import io
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy import stats

import calibrate as C
import convergence as CV
import evaluate as E
import locator as L
import objective2_two_set as O2
import provenance as P
import race as RC
import topology as T

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
BOOT = 2000
RESOLUTION_MS = 1.0         # a router's timer resolution (work plan, decision D2)
CHAIN_FAILURES = C.LOOPING + ("DNVR-SNVA",)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mean_ci(x, rng, b: int = 4000) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    return C.mean_ci(list(x), rng, b)


# --- R. rates and the timer ------------------------------------------------------------------

def timer(kappa: float, mu: float) -> dict:
    """Algorithm 3.4 at epsilon = 1%: the local and remote rules (kappa < 1)
    and the configured timer at a 1 ms resolution."""
    loc, rem = RC.timer_rule("local", kappa, mu), RC.timer_rule("remote", kappa, mu)
    eta = max(loc, rem)
    return {"local_ms": loc, "remote_ms": rem, "eta_ms": eta,
            "configured_ms": RESOLUTION_MS * math.ceil(eta / RESOLUTION_MS - 1e-12)}


def origination_lag(episodes) -> list[float]:
    """Each looping failure's PLR: its first transmission after its own
    detection (l of T3), ms."""
    out = []
    for e in episodes:
        w = C.walk_for(e.failure)
        if w is None or e.failure not in C.LOOPING:
            continue
        for plr in w.plrs:
            r = e.rows.get(plr, {})
            o, d = C._ms(r.get("origination_us")), C._ms(r.get("detection_us"))
            if o is not None and d is not None:
                out.append(o - d)
    return out


def rates(cal, boot: int, seed: int = C.SEED) -> dict:
    p = C.parameters(cal)
    k, mu = p["kappa_node"], p["mu"]
    rng = np.random.default_rng(seed)
    by_f: dict = {}
    for e in cal:
        by_f.setdefault(e.failure, []).append(e)
    acc = {"mu": [], "kappa": [], "lambda": [], "eta": []}
    for _ in range(boot):
        sample = [eps[i] for eps in by_f.values() for i in rng.integers(len(eps), size=len(eps))]
        q = C.parameters(sample)
        acc["mu"].append(q["mu"])
        acc["kappa"].append(q["kappa_node"])
        acc["lambda"].append(q["lambda_node"])
        acc["eta"].append(timer(q["kappa_node"], q["mu"])["eta_ms"])
    ci = {key: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for key, v in acc.items()}
    lag = origination_lag(cal)
    return {"params": p, "timer": timer(k, mu), "ci": ci, "boot": boot,
            "lag_mean": float(np.mean(lag)), "lag_median": float(np.median(lag)), "lag_n": len(lag)}


# --- P. convergence ----------------------------------------------------------------------------

def failure_convergence(sets: dict, kappa: float, mu: float, rng) -> list[dict]:
    rows = []
    for f in CHAIN_FAILURES:
        model = CV.predicted(f, kappa) / mu
        for name, eps in sets.items():
            x = CV.measured(eps, f)
            m, lo, hi = mean_ci(x, rng)
            rows.append({"failure": f, "set": name, "n": len(x), "model_ms": model, "mean_ms": m,
                         "lo_ms": lo, "hi_ms": hi, "median_ms": float(np.median(x)),
                         "inside": lo <= model <= hi})
    return rows


# --- D. the drop without TI-LFA ------------------------------------------------------------------

def drop(eps, f: str) -> dict:
    """The PLR's installation of its new route after its own detection, and
    the traffic through the PLR lost without TI-LFA: that drop plus the
    local loop that follows it (ms)."""
    w = C.walk_for(f)
    plr = next(iter(w.plrs))
    dr, lost = [], []
    for e in eps:
        if e.failure != f or plr not in e.rows:
            continue
        r = e.rows[plr]
        th, d = C._ms(r.get(f"install_{w.dst}_us")), C._ms(r.get("detection_us"))
        if th is None or d is None:
            continue
        dr.append(th - d)
        lost.append(th - d + e.exposure()["local"])
    return {"plr": plr, "n": len(dr), "drop": dr, "lost": lost}


# --- L. loops ----------------------------------------------------------------------------------

def loop_rows(sets: dict, kappa: float, mu: float, rng) -> list[dict]:
    rows = []
    for f in C.LOOPING:
        kinds = sorted({p[2] for p in RC.pairs(f)})
        a = RC.analytic(f, "none", 0, kappa, mu)
        for kind in kinds:
            p_model = RC.p_local(kappa) if kind == "local" else RC.p_remote(kappa)
            for name, eps in sets.items():
                xs = [e.exposure()[kind] for e in eps if e.failure == f]
                n, k = len(xs), sum(x > 0 for x in xs)
                lo, hi = wilson(k, n)
                m, mlo, mhi = mean_ci(xs, rng)
                pos = [x for x in xs if x > 0]
                g, glo, ghi = mean_ci(pos, rng)
                rows.append({"failure": f, "kind": kind, "set": name, "n": n, "looped": k,
                             "p": k / n if n else float("nan"), "p_lo": lo, "p_hi": hi,
                             "p_model": p_model, "p_inside": lo <= p_model <= hi,
                             "x_ms": m, "x_lo": mlo, "x_hi": mhi, "x_model": a[kind],
                             "x_inside": mlo <= a[kind] <= mhi,
                             "len_ms": g, "len_lo": glo, "len_hi": ghi, "len_model": a[kind] / p_model,
                             "len_inside": glo <= a[kind] / p_model <= ghi})
    return rows


def pooled_local(sets: dict, kappa: float) -> list[dict]:
    rows = []
    for name, eps in sets.items():
        xs = [e.exposure()["local"] for e in eps if e.failure in C.LOOPING]
        n, k = len(xs), sum(x > 0 for x in xs)
        lo, hi = wilson(k, n)
        rows.append({"set": name, "n": n, "looped": k, "p": k / n, "p_lo": lo, "p_hi": hi,
                     "p_model": RC.p_local(kappa)})
    return rows


def lemma_check(eps) -> dict:
    """Lemma 3.1 on the testbed: each episode's loop time from the forwarding
    walk over the route events, against max(theta_v - theta_u, 0) summed over
    the pairs, from the movers' installation times alone."""
    diffs, n = [], 0
    for f in C.LOOPING:
        w = C.walk_for(f)
        for e in eps:
            if e.failure != f:
                continue
            th = {v: C._ms(e.rows[v].get(f"install_{w.dst}_us")) if v in e.rows else None for v in w.movers}
            if any(x is None for x in th.values()):
                continue
            race = RC.episode_exposure(f, "none", 0, th)
            walk = e.exposure()
            n += 1
            diffs.append(max(abs(race[k] - walk[k]) for k in ("local", "remote", "any")))
    d = np.array(diffs)
    return {"n": n, "max_ms": float(d.max()) if n else float("nan"),
            "within_1us": int((d <= 0.001).sum())}


def cycles(sets: dict) -> dict:
    """Every loop's cycle against the cycles Algorithm 3.1 allows; and the
    failures with no pair, with the one-sided 95% bound on a loop there."""
    out = {}
    for name, eps in sets.items():
        seen = E.observed_cycles(eps)
        on = {}
        off = 0
        for (f, seg, cyc), n in seen.items():
            kind = E.model_cycles(f).get(cyc)
            if kind is None:
                off += n
            else:
                on[(f, "-".join(sorted(cyc)), kind)] = on.get((f, "-".join(sorted(cyc)), kind), 0) + n
        out[name] = {"on": on, "off": off, "none": E.no_loop(eps)}
    return out


# --- the report ----------------------------------------------------------------------------------

def report(boot: int = BOOT) -> tuple[str, list[dict]]:
    import locator_explain as X
    G = T.load_graph()
    cal, ev = C.subsets(C.load())["kept"], C.subsets(E.load())["kept"]
    sets = {"calibration": cal, "evaluation": ev}
    rng = np.random.default_rng(C.SEED)
    R = rates(cal, boot)
    p, tm, ci = R["params"], R["timer"], R["ci"]
    k, mu, lam, delta = p["kappa_node"], p["mu"], p["lambda_node"], p["delta"]
    csv = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("Section 4.2: Chapter 3's convergence and reconvergence results on the testbed "
              f"(kept episodes: calibration {len(cal)}, evaluation {len(ev)})\n")

        rec = {r["estimate"]: r for r in C._rows(OUT / "calibration_parameters.csv")}
        iv = lambda key: f"{float(rec[key]['lo']):.3f}-{float(rec[key]['hi']):.3f}"
        print("R. The rates (calibration) and the timer Algorithm 3.4 takes (epsilon 1%)")
        print(f"  lambda {lam:.3f}/ms ({iv('lambda_node')}), mean hop {1 / lam:.2f} ms;"
              f" mu {mu:.3f}/ms ({iv('mu')}), 1/mu {1 / mu:.2f} ms; kappa {k:.3f} ({iv('kappa_node')})"
              f"  [intervals as recorded, outputs/calibration_parameters.csv]")
        print(f"  delta {delta:.2f} ms; l (PLR's origination after its detection) mean {R['lag_mean']:.2f} ms, "
              f"median {R['lag_median']:.2f} ms (n={R['lag_n']})")
        print(f"  installation excess: gamma shape {p['gamma_shape']:.2f}, scale {p['gamma_scale']:.2f} ms "
              f"(cv {1 / math.sqrt(p['gamma_shape']):.2f}); within-episode ICC {float(p['icc']):.3f}")
        print(f"  timer: local rule {tm['local_ms']:.2f} ms, remote rule {tm['remote_ms']:.2f} ms; eta {tm['eta_ms']:.2f} ms "
              f"({ci['eta'][0]:.2f}-{ci['eta'][1]:.2f}), configured at 1 ms resolution {tm['configured_ms']:.0f} ms")
        print(f"  (eta's 95% interval: stratified bootstrap of the calibration episodes by failure, {R['boot']} draws,"
              f" each re-fitting lambda and mu; their kappa {ci['kappa'][0]:.3f}-{ci['kappa'][1]:.3f},"
              f" mu {ci['mu'][0]:.3f}-{ci['mu'][1]:.3f})")
        csv += [{"part": "R", "item": key, "value": v} for key, v in
                (("lambda", lam), ("mu", mu), ("kappa", k), ("delta", delta), ("l_mean", R["lag_mean"]),
                 ("eta", tm["eta_ms"]), ("eta_lo", ci["eta"][0]), ("eta_hi", ci["eta"][1]))]

        print("\nP. Convergence")
        print("  P1. Reconvergence after each failure that changes the chain, against the network chain started at"
              " both endpoints")
        print("      (ms from the earlier origination to the last mover's installation, less delta; mean (95%), median)")
        fc = failure_convergence(sets, k, mu, rng)
        for f in CHAIN_FAILURES:
            r = [x for x in fc if x["failure"] == f]
            line = f"    {f:10s} model {r[0]['model_ms']:.2f}"
            for x in r:
                line += (f" | {x['set']} {x['mean_ms']:.2f} ({x['lo_ms']:.2f}-{x['hi_ms']:.2f}) {x['median_ms']:.2f},"
                         f" n={x['n']}{' *' if x['inside'] else ''}")
            print(line)
        d = [x["model_ms"] - x["mean_ms"] for x in fc]
        print(f"      model minus mean: {min(d):+.2f} to {max(d):+.2f} ms; above the mean in "
              f"{sum(v > 0 for v in d)} of {len(d)}; inside the interval (*) in {sum(x['inside'] for x in fc)} of {len(fc)}")
        csv += [{"part": "P1", **x} for x in fc]

        _, lrows = P.read_csv(OUT / "locator_events.csv")
        for r in lrows:
            r["kept"] = str(r["kept"]) == "True"
            r["trial"] = int(r["trial"])
        text, res = L.report(G, lrows, O2.calibrated())
        print("\n  P2. The locator campaign against its record (outputs/locator_record.txt; Propositions 3.1 and 3.2)")
        for line in text.splitlines():
            if line.strip().startswith(("every other", "segment", "path chain", "completeness",
                                        "L1 ", "SNVA adv", "KSCY adv", "CHIN adv")):
                print("    " + line.strip())
        print("    (per-router receipts and installations: outputs/locator_report.txt)")

        kr = X.kept_rows(lrows)
        exc = X.locator_excess(kr)
        hop = X.receipts_by_hop(G, kr, k, mu)
        tot = sum(o["measured"] * o["n"] for o in hop.values()) / sum(o["model"] * o["n"] for o in hop.values())
        print("\n  P3. Where the locator's error lies (descriptive; outputs/locator_explain.txt)")
        print(f"    receipts {tot:.2f} of the model's E[R_v] (1 hop {hop[1]['measured']:.2f} against "
              f"{hop[1]['model']:.2f} ms)")
        print(f"    installation after receipt, less delta: mean {exc.mean():.2f} ms against 1/mu = {1 / mu:.2f}")
        for name in ("calibration", "evaluation"):
            fe = X.failure_excess(OUT / f"{name}_events.csv")
            print(f"      after failures ({name}): mean {fe.mean():.2f} ms, cv {fe.std(ddof=1) / fe.mean():.2f}"
                  f" (locator cv {exc.std(ddof=1) / exc.mean():.2f})")
        rf = X.refit(G, lam, float(exc.mean()))
        print("    the network chain with the locator's own installation mean: " + "; ".join(
            f"{dd} T_all {x['t_all_ms']:.2f}, T_seg {x['t_seg_ms']:.2f}" for dd, x in rf["by"].items()))
        print("    the receipt clock (T1) on the locator campaign, and the second endpoint's LSP after a failure:"
              " outputs/locator_explain.txt, parts E and F")

        print("\nD. The drop without TI-LFA: the PLR's installation after its own detection, ms, mean (95%), median")
        model_drop = R["lag_mean"] + delta + 1 / mu
        print(f"   model l + delta + 1/mu = {R['lag_mean']:.2f} + {delta:.2f} + {1 / mu:.2f} = {model_drop:.2f} ms")
        for f in C.LOOPING:
            line = f"   {f:10s}"
            for name, eps in sets.items():
                dd = drop(eps, f)
                m, lo, hi = mean_ci(dd["drop"], rng)
                lm = float(np.mean(dd["lost"]))
                line += (f" | {name} PLR {dd['plr']} {m:.1f} ({lo:.1f}-{hi:.1f}) {np.median(dd['drop']):.1f};"
                         f" lost with the loop {lm:.1f}, n={dd['n']}")
                csv.append({"part": "D", "failure": f, "set": name, "plr": dd["plr"], "n": dd["n"],
                            "mean_ms": m, "lo_ms": lo, "hi_ms": hi, "model_ms": model_drop, "lost_ms": lm})
            print(line)

        print("\nL. Loops under TI-LFA")
        cy = cycles(sets)
        for name, c in cy.items():
            print(f"  L1. {name}: loops on a pair of Table 3.4: " + ", ".join(
                f"{f} {pair} ({kind}) {n}" for (f, pair, kind), n in sorted(c["on"].items()))
                  + f"; on any other cycle: {c['off']}")
            print("      failures with no pair: " + ", ".join(
                f"{x['failure']} {x['with_loop']} of {x['n']} (bound {x['loop_probability_95']:.1%})" for x in c["none"]))
        for name, eps in sets.items():
            lc = lemma_check(eps)
            print(f"      Lemma 3.1, {name}: the walk's loop time equals the pairs' max(theta_v - theta_u, 0) within "
                  f"1 us in {lc['within_1us']} of {lc['n']} episodes (largest difference {lc['max_ms'] * 1000:.1f} us)")
        lr = loop_rows(sets, k, mu, rng)
        print(f"  L2. How often a pair loops (Wilson 95%), against P_loc {RC.p_local(k):.3f} and P_rem "
              f"{RC.p_remote(k):.3f}; * model inside")
        for x in lr:
            print(f"      {x['failure']:10s} {x['kind']:6s} {x['set']:11s} {x['looped']:3d} of {x['n']:3d}  "
                  f"{x['p']:.3f} ({x['p_lo']:.3f}-{x['p_hi']:.3f}){' *' if x['p_inside'] else ''}")
        for x in pooled_local(sets, k):
            print(f"      four local pairs, {x['set']}: {x['looped']} of {x['n']}, {x['p']:.3f} "
                  f"({x['p_lo']:.3f}-{x['p_hi']:.3f}), model {x['p_model']:.3f}")
        print("  L3. Mean loop time, ms (95%), against E[X]; * model inside")
        for x in lr:
            print(f"      {x['failure']:10s} {x['kind']:6s} {x['set']:11s} {x['x_ms']:.3f} ({x['x_lo']:.3f}-{x['x_hi']:.3f}) "
                  f"model {x['x_model']:.3f}{' *' if x['x_inside'] else ''}")
        print("  L4. Mean length of a loop that forms, ms (95%), against E[X]/P (Eq. 3.8); * model inside")
        for x in lr:
            print(f"      {x['failure']:10s} {x['kind']:6s} {x['set']:11s} {x['len_ms']:.3f} ({x['len_lo']:.3f}-{x['len_hi']:.3f}) "
                  f"model {x['len_model']:.3f}{' *' if x['len_inside'] else ''}")
        csv += [{"part": "L", **x} for x in lr]
        pr = E.probes(ev)
        bf = pr["by_failure"]
        tot = {key: sum(v.get(key, 0) for v in bf.values()) for key in ("loops", "sent", "caught")}
        t2 = pr["totals"]
        print(f"  L5. Probes, evaluation: predicted loops {tot['loops']}, a probe sent into {tot['sent']}, one expired "
              f"in the cycle in {tot['caught']}; probes in predicted loops {t2.get('in_loop', 0)}: expired in the cycle "
              f"{t2.get('te_in_loop', 0)}, came back {t2.get('delivered_in_loop', 0)}; expired outside a predicted "
              f"cycle {t2.get('te_elsewhere', 0)}")
    return buf.getvalue(), csv


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    text, rows = report(a.boot)
    print(text, end="")
    if not a.no_write:
        P.write_text(OUT / "section42_report.txt", text, comment="#")
        P.write_csv(OUT / "section42.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))
        print("\n  written  outputs/section42_report.txt  outputs/section42.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
