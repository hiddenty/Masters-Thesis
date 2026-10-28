"""
Chapter 4, Section 4.4: the proposed algorithm against existing ones, every
number in one report (work plan, step 7, 28 October 2026; decisions D2 and
D3 of 27 October).

  A. Local loops only (LOSA-SNVA, IPLS-KSCY, CHIN-IPLS): no algorithm;
     RFC 8333 at the vendor default timer, 5,000 ms (Cisco IOS XR's
     microloop-avoidance rib-update-delay); RFC 8333 at the proposed timer,
     eta. RFC 8333's own sizing rule, the longest IGP convergence observed,
     is given beside them.
  B. Local and remote loops (the four looping failures): RFC 8333 chained
     delays, SR micro-loop avoidance, oFIB (RFC 6976) and the proposed
     algorithm, each at the race's timer and, where one is published, at its
     standard setting; their costs.
  C. Equal cost at DNVR-KSCY: each algorithm at the same extra time d on the
     PLR's repair.

Each comparison gives the race (Proposition 3.5) and the replay of every
campaign's kept episodes at the four looping failures (calibration,
evaluation, and the live runs at normal speed: 1, 2r and 3), and the live
runs where one tested the algorithm.

    python src/section44.py -> outputs/section44_report.txt, outputs/section44.csv
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import calibrate as C
import hold_eval as HE
import objective2_two_set as O2
import provenance as P
import race as RC
import section43 as S43

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
VENDOR_DEFAULT_MS = 5000.0      # Cisco IOS XR, microloop avoidance rib-update-delay, for the protected
                                # (local delay) and segment-routing modes alike (decision D3)
LOCAL_ONLY = S43.LOCAL_ONLY
NORMAL = ("calibration", "evaluation", "run 1", "run 2r", "run 3")
COMPARED = ("chained", "sr", "ofib", "combined")
NAMES = {"none": "no algorithm", "rfc8333": "RFC 8333", "chained": "RFC 8333 chained delays",
         "sr": "SR micro-loop avoidance", "ofib": "oFIB (RFC 6976)", "combined": "proposed algorithm"}
D_GRID = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)


def per_plr(failure: str, algorithm: str) -> float:
    """How many times its timer an algorithm keeps the PLR on its repair."""
    return RC.costs(failure, algorithm, 1.0)["plr_extra_ms"]


def replay_cell(eps, failure: str, algorithm: str, value_ms: float) -> dict:
    vals = [RC.episode_exposure(failure, algorithm, value_ms, th)["any"] for th in RC.thetas(eps, failure)]
    return {"n": len(vals), "mean_ms": float(np.mean(vals)) if vals else float("nan"),
            "looping": int(sum(v > 0 for v in vals))}


def headers(failure: str, algorithm: str) -> str:
    if algorithm == "sr":
        w = C.walk_for(failure)
        n = [len(RC.segment_list(failure, u)) for u in w.movers]
        return f"up to {max(n)} segments at {len(n)} routers"
    if algorithm == "combined":
        wraps = [RC.wrap(failure, u) for u, _, kind in RC.pairs(failure) if kind == "remote"]
        return "; ".join(f"{len(w)} segment at the upstream router" for w in wraps) or "none beyond the repair's"
    return "none beyond the repair's"


def shared(failure: str, algorithm: str) -> str:
    if algorithm == "ofib":
        return "MAX_FIB and H, network-wide"
    if algorithm == "chained":
        d = RC.delays(failure, 1.0)
        return "the pair routers' delays, set together" if len(d) > 1 else "none"
    return "none"


def live_local(outputs: Path = OUT) -> list[dict]:
    """Runs 1 and 2r at the three local-only failures: local loops in delayed
    episodes and in controls."""
    out = []
    for label, name in (("run 1", "hold"), ("run 2r", "hold2r")):
        _, rows = HE.report(outputs, name)
        for arm in ("held", "control"):
            rs = [r for r in rows if r["arm"] == arm and r["failure"] in LOCAL_ONLY]
            out.append({"run": label, "arm": arm, "n": sum(r["n"] for r in rs),
                        "local_looped": sum(r["local_looped"] for r in rs)})
    return out


def report(outputs: Path = OUT) -> tuple[str, list[dict]]:
    par = O2.calibrated(outputs)
    k, mu = par["kappa_node"], par["mu"]
    eta, eta_lo, eta_hi = S43.eta_interval(outputs)
    camp = {n: e for n, e in S43.campaigns(outputs).items() if n in NORMAL}
    cal = camp["calibration"]
    conv = RC.convergence_ms(cal)
    maxfib = RC.fib_update_ms(cal)
    rows = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Section 4.4: the proposed algorithm against existing ones (kappa {k:.4f}, mu {mu:.4f}/ms; "
              f"eta {eta:.2f} ms, 95% {eta_lo:.2f}-{eta_hi:.2f}; kept episodes at normal speed: "
              + ", ".join(f"{n} {len(e)}" for n, e in camp.items()) + ")\n")

        # --- A ---------------------------------------------------------------------------
        settings = (("no algorithm", "none", 0.0), ("RFC 8333, vendor default", "rfc8333", VENDOR_DEFAULT_MS),
                    ("RFC 8333, proposed timer", "rfc8333", eta))
        print("A. Local loops only: LOSA-SNVA, IPLS-KSCY, CHIN-IPLS")
        print(f"  {'':34s}" + "".join(f"{lab:>28s}" for lab, _, _ in settings))
        m = [S43.model_left(k, mu, s) for _, _, s in settings]
        fmt = lambda x: f"{x:.3f}" if x >= 1e-3 or x == 0 else f"{x:.1e}"
        print(f"  {'race: loop time per local pair, ms':34s}" + "".join(f"{fmt(x['local_ms']):>28s}" for x in m))
        print(f"  {'race: share of the loop time left':34s}" + "".join(f"{x['local_share']:28.2%}" for x in m))
        print(f"  {'race: chance a loop forms (3.13)':34s}" + "".join(f"{x['p_loop']:28.2%}" for x in m))
        for name, eps in camp.items():
            for f in LOCAL_ONLY:
                cells = [replay_cell(eps, f, a, s) for _, a, s in settings]
                if not cells[0]["n"]:
                    continue
                rows += [{"part": "A", "campaign": name, "failure": f, "setting": lab, **c}
                         for (lab, _, _), c in zip(settings, cells)]
                print(f"  {'replay, ' + name + ', ' + f:34s}" + "".join(
                    f"{c['mean_ms']:13.3f} ms ({c['looping']:2d}/{c['n']:2d})" for c in cells))
        lv = live_local(outputs)
        for run in ("run 1", "run 2r"):
            h = next(x for x in lv if x["run"] == run and x["arm"] == "held")
            c = next(x for x in lv if x["run"] == run and x["arm"] == "control")
            print(f"  {'live, ' + run + ': local loops':34s}{c['local_looped']:>19d} of {c['n']:<5d}{'not run':>28s}"
                  f"{h['local_looped']:>19d} of {h['n']:<5d}")
        print(f"  {'PLR: extra time on its repair, ms':34s}" + "".join(f"{s:28.2f}" for _, _, s in settings))
        print(f"  {'delay before its final route, ms':34s}" + "".join(f"{s:28.2f}" for _, _, s in settings))
        print(f"  {'routers that act':34s}" + "".join(f"{x:>28s}" for x in ("none", "the PLR", "the PLR")))
        r138 = [replay_cell(eps, f, "rfc8333", conv) for eps in camp.values() for f in LOCAL_ONLY]
        print(f"  RFC 8333's own rule, the longest IGP convergence observed (calibration): {conv:.2f} ms; "
              f"race share left {S43.model_left(k, mu, conv)['local_share']:.1e}; replay: "
              f"{sum(c['looping'] for c in r138)} looping of {sum(c['n'] for c in r138)}; PLR + {conv:.2f} ms")
        print(f"  the proposed timer at 1 ms resolution, 11 ms: race share left "
              f"{S43.model_left(k, mu, 11.0)['local_share']:.2%}; the live runs' rule came out 1.6-1.9 ms after eta"
              " (the emulation's command)")

        # --- B ---------------------------------------------------------------------------
        print("\nB. Local and remote loops: the four looping failures, each algorithm at the race's timer")
        sized = {a: RC.design(a, k, mu) for a in COMPARED + ("rfc8333",)}
        print("  race's timer (99% of what each acts on): " + ", ".join(
            f"{NAMES[a]} {x:.2f} ms" for a, x in sized.items()))
        print(f"  {'algorithm':26s}" + "".join(f"{f:>28s}" for f in C.LOOPING))
        for a in COMPARED + ("rfc8333",):
            cells = []
            for f in C.LOOPING:
                e0 = RC.analytic(f, "none", 0, k, mu)["any"]
                an, c = RC.analytic(f, a, sized[a], k, mu), RC.costs(f, a, sized[a])
                rows.append({"part": "B race", "algorithm": a, "failure": f, "timer_ms": sized[a],
                             "left": an["any"] / e0, **c})
                cells.append(f"{an['any'] / e0:5.1%} left, PLR +{c['plr_extra_ms']:5.1f}")
            print(f"  {NAMES[a]:26s}" + "".join(f"{x:>28s}" for x in cells))
        std = (("SR micro-loop avoidance, OcNOS default", "sr", RC.OCNOS_FIB_DELAY_MS),
               ("SR micro-loop avoidance, Cisco IOS XR default", "sr", VENDOR_DEFAULT_MS),
               ("oFIB, MAX_FIB the longest FIB update", "ofib", maxfib),
               ("RFC 8333, vendor default", "rfc8333", VENDOR_DEFAULT_MS))
        print("  standard settings:")
        for lab, a, x in std:
            cells = []
            for f in C.LOOPING:
                e0 = RC.analytic(f, "none", 0, k, mu)["any"]
                an, c = RC.analytic(f, a, x, k, mu), RC.costs(f, a, x)
                rows.append({"part": "B standard", "algorithm": a, "failure": f, "timer_ms": x,
                             "left": an["any"] / e0, **c})
                cells.append(f"{an['any'] / e0:5.1%} left, PLR +{c['plr_extra_ms']:6.0f}")
            print(f"    {lab + f' ({x:g} ms)':52s}" + "".join(f"{y:>24s}" for y in cells))
        print("  replay at the race's timer, mean loop time left, ms (episodes looping / episodes):")
        for name, eps in camp.items():
            for a in ("none",) + COMPARED:
                cells = []
                for f in C.LOOPING:
                    c = replay_cell(eps, f, a, 0.0 if a == "none" else sized[a])
                    if c["n"]:
                        rows.append({"part": "B replay", "campaign": name, "algorithm": a, "failure": f, **c})
                        cells.append(f"{c['mean_ms']:.3f} ({c['looping']}/{c['n']})")
                    else:
                        cells.append("-")
                print(f"    {name:12s} {NAMES[a]:26s}" + "".join(f"{x:>18s}" for x in cells))
        print("  costs at the race's timer:")
        for a in COMPARED:
            per = [RC.costs(f, a, sized[a]) for f in C.LOOPING]
            print(f"    {NAMES[a]:26s} routers that act " + "/".join(str(c["routers"]) for c in per)
                  + "; PLR + " + "/".join(f"{c['plr_extra_ms']:.1f}" for c in per)
                  + " ms; last router on its final route later by " + "/".join(f"{c['final_later_ms']:.1f}" for c in per)
                  + " ms" + (" plus H" if a == "ofib" else "")
                  + "; headers: " + " / ".join(headers(f, a) for f in C.LOOPING)
                  + "; shared values: " + shared("DNVR-KSCY", a))
        print("    (per failure in the order " + ", ".join(C.LOOPING) + ")")
        print("  live: the proposed algorithm at DNVR-KSCY (run 3) and RFC 8333 alone there (run 1):")
        for label, name, fn in (("run 1", "hold", HE.report), ("run 3", "wrap", HE.report_wrap)):
            text, _ = fn(outputs, name)
            for ln in text.splitlines():
                s = ln.strip()
                if s.startswith(("criterion 3", "W1", "W2")) or (name == "hold" and s.startswith("DNVR-KSCY")):
                    print(f"    {label}: {s}")

        # --- C ---------------------------------------------------------------------------
        print("\nC. Equal cost at DNVR-KSCY: each algorithm at the same extra time d on the PLR's repair")
        print("   (proposed and SR avoidance at a timer d; chained delays and oFIB at d / 2, since the PLR waits for"
              " two pairs or has rank 2; RFC 8333 alone at d)")
        f = "DNVR-KSCY"
        pooled = {"calibration and evaluation": camp["calibration"] + camp["evaluation"],
                  "runs 1 and 3": camp["run 1"] + camp["run 3"]}
        print(f"   {'d, ms':>6s}  {'race: proposed, SR':>19s} {'chained, oFIB':>14s} {'RFC 8333':>9s}" + "".join(
            f"   replay {n}: proposed, SR | chained, oFIB | RFC 8333" for n in pooled))
        for d in D_GRID:
            line = f"   {d:6.1f}  "
            an = {a: RC.analytic(f, a, d / per_plr(f, a) if d else 0.0, k, mu)["any"] for a in ("combined", "sr", "chained", "ofib", "rfc8333")}
            line += f"{an['combined']:19.3f} {an['chained']:14.3f} {an['rfc8333']:9.3f}"
            row = {"part": "C", "d_ms": d, **{f"race_{a}": v for a, v in an.items()}}
            for n, eps in pooled.items():
                rp = {a: replay_cell(eps, f, a, d / per_plr(f, a) if d else 0.0)
                      for a in ("combined", "sr", "chained", "ofib", "rfc8333")}
                assert abs(rp["combined"]["mean_ms"] - rp["sr"]["mean_ms"]) < 1e-12
                assert abs(rp["chained"]["mean_ms"] - rp["ofib"]["mean_ms"]) < 1e-12
                line += (f"   {rp['combined']['mean_ms']:.3f} ({rp['combined']['looping']:2d}) | "
                         f"{rp['chained']['mean_ms']:.3f} ({rp['chained']['looping']:2d}) | "
                         f"{rp['rfc8333']['mean_ms']:.3f} ({rp['rfc8333']['looping']:2d}) of {rp['combined']['n']}")
                row.update({f"{n}: {a}": v["mean_ms"] for a, v in rp.items()})
            rows.append(row)
            print(line)
    return buf.getvalue(), rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    text, rows = report()
    print(text, end="")
    if not a.no_write:
        P.write_text(OUT / "section44_report.txt", text, comment="#")
        P.write_csv(OUT / "section44.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))
        print("\n  written  outputs/section44_report.txt  outputs/section44.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
