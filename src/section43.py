"""
Chapter 4, Section 4.3: the mitigation on the testbed, every number in one
report (work plan, step 7, 28 October 2026). Local loops first, then local
and remote together.

  T. The timer: Algorithm 3.4's rules at the calibrated rates, eta's 95%
     interval (outputs/section42.csv), and what the race leaves at each timer
     (Propositions 3.5 to 3.7, Eq. 3.13).
  G. The gap a timer must cover: every measured race, theta_v - theta_u, in
     every campaign at the looping failures, and how many exceed each timer.
     A delay at the PLR changes no installation time, so the live runs' held
     episodes are races too.
  R. The replay: each mitigation's shift applied to the measured installation
     times. At the three local-only failures, the delay at the PLR; at
     DNVR-KSCY, the delay alone (RFC 8333) and with the wrap (Algorithm 3.3).
     Timers 0, 2, 4, the 5% timer, eta's interval ends, eta, 11 ms (eta at a
     1 ms resolution) and 12 ms.
  L. The live runs against the criteria recorded before them (runs 1, 2, 2r
     and 3; outputs/hold_report.txt, hold2_report.txt, hold2r_report.txt,
     wrap_report.txt), recomputed here.

    python src/section43.py -> outputs/section43_report.txt, outputs/section43.csv
"""

from __future__ import annotations

import io
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import calibrate as C
import evaluate as E
import hold_eval as HE
import objective2_two_set as O2
import provenance as P
import race as RC

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
LOCAL_ONLY = ("LOSA-SNVA", "IPLS-KSCY", "CHIN-IPLS")
LIVE = (("run 1", "hold"), ("run 2", "hold2"), ("run 2r", "hold2r"), ("run 3", "wrap"))


def eta_interval(outputs: Path = OUT) -> tuple[float, float, float]:
    _, rows = P.read_csv(outputs / "section42.csv")
    v = {r["item"]: float(r["value"]) for r in rows if r.get("part") == "R"}
    return v["eta"], v["eta_lo"], v["eta_hi"]


def timers(kappa: float, mu: float, outputs: Path = OUT) -> list[tuple[str, float]]:
    eta, lo, hi = eta_interval(outputs)
    five = RC.timer_rule("local", kappa, mu, target=0.95)
    return [("0", 0.0), ("2", 2.0), ("4", 4.0), ("5% rule", five), ("eta, lower 95%", lo),
            ("eta", eta), ("11 (1 ms resolution)", 11.0), ("eta, upper 95%", hi), ("12", 12.0)]


# --- T. the model at each timer --------------------------------------------------------------

def p_loop_after(kappa: float, mu: float, eta_ms: float) -> float:
    """Eq. 3.13: the chance a local loop still forms after a shift eta."""
    x = mu * eta_ms
    return math.exp(-x) / (2 * (1 - kappa)) - kappa ** 2 * math.exp(-x / kappa) / (1 - kappa ** 2)


def model_left(kappa: float, mu: float, s_ms: float) -> dict:
    s = mu * s_ms
    loc0, rem0 = RC.local(kappa), RC.remote(kappa)
    loc, rem = RC.local(kappa, s), RC.remote(kappa, s)
    return {"local_share": loc / loc0, "local_ms": loc / mu, "p_loop": p_loop_after(kappa, mu, s_ms),
            "remote_share": rem / rem0,
            "dnvr_rfc8333_share": (loc + rem0) / (loc0 + rem0),
            "dnvr_combined_share": (loc + rem) / (loc0 + rem0),
            "bound_share": RC.rule_constant("local", kappa) * math.exp(-s)}


# --- the episodes ----------------------------------------------------------------------------

def campaigns(outputs: Path = OUT) -> dict:
    """Every campaign's kept episodes: the two failure campaigns and the four
    live runs (held episodes and controls alike: the delay changes no
    installation time)."""
    out = {"calibration": C.subsets(C.load(outputs))["kept"],
           "evaluation": C.subsets(E.load(outputs))["kept"]}
    for label, name in LIVE:
        eps, _ = HE.load(outputs, name)
        out[label] = C.subsets(eps)["kept"]
    return out


def gaps(eps, failure: str) -> dict[str, list[float]]:
    """theta_v - theta_u for each of the failure's pairs, episode by episode."""
    out = {}
    for th in RC.thetas(eps, failure):
        for u, v, kind in RC.pairs(failure):
            out.setdefault(f"{u}->{v} ({kind})", []).append(th[v] - th[u])
    return out


def replay_share(eps, failures, algorithm: str, s_ms: float) -> dict:
    """Loop time left over the failures' episodes, as a share of the loop
    time at no shift; and the episodes with any loop left."""
    zero = left = 0.0
    n = looping = 0
    for f in failures:
        for th in RC.thetas(eps, f):
            z = RC.episode_exposure(f, "none", 0, th)["any"]
            x = RC.episode_exposure(f, algorithm, s_ms, th)["any"]
            zero += z
            left += x
            n += 1
            looping += x > 0
    return {"n": n, "zero_ms": zero / n if n else float("nan"), "left_ms": left / n if n else float("nan"),
            "share": left / zero if zero else float("nan"), "looping": looping}


# --- the report ----------------------------------------------------------------------------

def report(outputs: Path = OUT) -> tuple[str, list[dict]]:
    par = O2.calibrated(outputs)
    k, mu = par["kappa_node"], par["mu"]
    T = timers(k, mu, outputs)
    camp = campaigns(outputs)
    rows = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Section 4.3: the mitigation on the testbed (kappa {k:.4f}, mu {mu:.4f}/ms; kept episodes: "
              + ", ".join(f"{name} {len(e)}" for name, e in camp.items()) + ")\n")

        eta, lo, hi = eta_interval(outputs)
        print("T. The timer and what the race leaves (Propositions 3.5-3.7, Eq. 3.13)")
        print(f"  rules: local c {RC.rule_constant('local', k):.4f}, {RC.timer_rule('local', k, mu):.2f} ms; "
              f"remote c_r {RC.rule_constant('remote', k):.4f}, {RC.timer_rule('remote', k, mu):.2f} ms; "
              f"eta {eta:.2f} ms ({lo:.2f}-{hi:.2f}, outputs/section42.csv)")
        print(f"  {'timer, ms':>28s} {'local left':>11s} {'bound':>7s} {'E[X_loc]':>9s} {'P(loop)':>8s}"
              f" {'remote left':>12s} {'DNVR-KSCY: RFC 8333':>20s} {'with wrap':>10s}")
        for label, s in T:
            m = model_left(k, mu, s)
            rows.append({"part": "T", "timer": label, "s_ms": s, **m})
            print(f"  {label + f' ({s:.2f})':>28s} {m['local_share']:10.2%} {m['bound_share']:7.2%} "
                  f"{m['local_ms']:9.3f} {m['p_loop']:8.2%} {m['remote_share']:11.2%} "
                  f"{m['dnvr_rfc8333_share']:20.2%} {m['dnvr_combined_share']:10.2%}")

        print("\nG. The gap a timer must cover: theta_v - theta_u, ms, every kept episode")
        th_list = [s for _, s in T if s > 0]
        print(f"  {'campaign':12s} {'pair':28s} {'n':>4s} {'looped':>6s} {'largest':>8s}  "
              + "  ".join(f"> {s:.2f}" for s in th_list))
        for name, eps in camp.items():
            for f in C.LOOPING:
                for pair, g in gaps(eps, f).items():
                    if not g:
                        continue
                    a = np.array(g)
                    over = [int((a > s).sum()) for s in th_list]
                    rows.append({"part": "G", "campaign": name, "failure": f, "pair": pair, "n": len(a),
                                 "looped": int((a > 0).sum()), "largest_ms": float(a.max()),
                                 **{f"over_{s:.2f}": o for s, o in zip(th_list, over)}})
                    print(f"  {name:12s} {f + ' ' + pair:28s} {len(a):4d} {int((a > 0).sum()):6d} {a.max():8.2f}  "
                          + "  ".join(f"{o:>6d}" for o in over))

        print("  Local races pooled, against Eq. 3.13's chance that a loop survives the timer:")
        for group, names in (("normal-speed campaigns", [n for n in camp if n != "run 2"]),
                             ("run 2 (slow VM, benchmark 15.5 ms)", ["run 2"])):
            g = np.array([x for n in names for f in C.LOOPING
                          for pair, xs in gaps(camp[n], f).items() if "(local)" in pair for x in xs])
            cells = "; ".join(f"> {s:.2f}: {int((g > s).sum())} ({(g > s).mean():.2%}, model "
                              f"{p_loop_after(k, mu, s):.2%})" for s in th_list if s >= 7)
            print(f"    {group}: {len(g)} races, largest {g.max():.2f} ms; {cells}")
            rows.append({"part": "G pooled", "campaign": group, "n": len(g), "largest_ms": float(g.max()),
                         **{f"over_{s:.2f}": int((g > s).sum()) for s in th_list}})

        print("\nR. The replay: loop time left as a share of the loop time with no delay (episodes still looping)")
        sets = [(n, e) for n, e in camp.items()]
        print("  R1. The three local-only failures, the delay at the PLR")
        print(f"  {'timer, ms':>28s}  " + "  ".join(f"{n:>17s}" for n, _ in sets))
        for label, s in T:
            cells = []
            for name, eps in sets:
                r = replay_share(eps, LOCAL_ONLY, "rfc8333", s)
                rows.append({"part": "R1", "timer": label, "s_ms": s, "campaign": name, **r})
                cells.append("-" if not r["n"] else f"{r['share']:7.1%} ({r['looping']:3d}/{r['n']:3d})")
            print(f"  {label + f' ({s:.2f})':>28s}  " + "  ".join(f"{c:>17s}" for c in cells))
        print("  R2. DNVR-KSCY, local and remote together: the delay alone (RFC 8333) | with the wrap (Algorithm 3.3)")
        d_sets = [(n, e) for n, e in sets if any(x.failure == "DNVR-KSCY" for x in e)]
        print(f"  {'timer, ms':>28s}  " + "  ".join(f"{n:>31s}" for n, _ in d_sets))
        for label, s in T:
            cells = []
            for name, eps in d_sets:
                a = replay_share(eps, ("DNVR-KSCY",), "rfc8333", s)
                b = replay_share(eps, ("DNVR-KSCY",), "combined", s)
                rows.append({"part": "R2", "timer": label, "s_ms": s, "campaign": name,
                             "rfc8333_share": a["share"], "rfc8333_looping": a["looping"],
                             "combined_share": b["share"], "combined_looping": b["looping"], "n": a["n"]})
                cells.append(f"{a['share']:6.1%} ({a['looping']:2d}) | {b['share']:6.1%} ({b['looping']:2d}) /{a['n']:2d}")
            print(f"  {label + f' ({s:.2f})':>28s}  " + "  ".join(f"{c:>31s}" for c in cells))

        print("\nL. The live runs against their records (recomputed)")
        for label, name in LIVE:
            text, _ = (HE.report_wrap if name == "wrap" else HE.report)(outputs, name)
            keep = [ln.strip() for ln in text.splitlines()
                    if ln.strip().startswith(("Objective 3", "the hold", "the PLR's rule", "the wrap",
                                              "criterion 1", "criterion 2", "criterion 3", "criterion 5",
                                              "A'", "B:", "C:", "W1", "W2", "W3", "W4", "the loopback"))]
            print(f"  {label} ({name}):")
            for ln in keep:
                print(f"    {ln}")
    return buf.getvalue(), rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    text, rows = report()
    print(text, end="")
    if not a.no_write:
        P.write_text(OUT / "section43_report.txt", text, comment="#")
        P.write_csv(OUT / "section43.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))
        print("\n  written  outputs/section43_report.txt  outputs/section43.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
