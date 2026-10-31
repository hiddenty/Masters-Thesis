"""
The main study (study/protocol.md, agreed 31 October 2026): every testbed
campaign of Chapter 4 run again from scratch, with each count fixed in
advance. The campaigns of 12-27 October are the pilot.

This module holds the study's plan and writes its record. The record names
the protocol's sha256, the code commit it was written from (the tree must be
clean) and every campaign's order, so that nothing about the plan can move
after the first episode. It runs only with THESIS_DATA=study.

    python src/study.py --plan       print the plan and the commands, write nothing
    python src/study.py --record     write study/outputs/study_record.txt
    python src/study.py --process P  a failure phase's captures into its events, segments
                                     and timers files (study/capture/P -> study/outputs)
    python src/study.py --fit        campaign 2: the rates from the calibration
                                     (study/outputs/calibration_report.txt and the
                                     calibration_*.csv of src/calibrate.py)
    python src/study.py --predict    campaign 2: the timer, the predictions and the
                                     criteria for campaigns 3 to 6
                                     (study/outputs/predictions_record.txt,
                                     study/outputs/study_predictions.csv)

The record is committed before the first calibration episode, and the
predictions record before the first evaluation episode.
"""

from __future__ import annotations

import hashlib
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import paths

PROTOCOL = paths.ROOT / "study" / "protocol.md"
RECORD = paths.OUT / "study_record.txt"
FIT_REPORT = paths.OUT / "calibration_report.txt"
PREDICTIONS = paths.OUT / "predictions_record.txt"
PRED_CSV = paths.OUT / "study_predictions.csv"
ETA_BOOT = 2000
BENCH_MAX = 13.5
ETA = "<eta>"           # the timer fitted on the study's calibration, set in the predictions record

# (number, campaign, phase, counts, controls per failure, session splits)
CAMPAIGNS = (
    (1, "Calibration", "calibration",
     {"LOSA-SNVA": 60, "DNVR-KSCY": 60, "IPLS-KSCY": 60, "CHIN-IPLS": 60, "DNVR-SNVA": 60,
      "ATLA-WASH": 30, "NYCM-WASH": 30}, None, (180,)),
    (3, "Evaluation", "evaluation",
     {"LOSA-SNVA": 80, "DNVR-KSCY": 80, "IPLS-KSCY": 80, "CHIN-IPLS": 80, "DNVR-SNVA": 30,
      "ATLA-WASH": 30, "NYCM-WASH": 30}, None, (205,)),
    (4, "Locator", "locator", {"SNVA": 30, "KSCY": 30, "CHIN": 30}, None, ()),
    (5, "Live, delay at the PLR", "hold2r",
     {"LOSA-SNVA": 60, "IPLS-KSCY": 60, "CHIN-IPLS": 60, "DNVR-KSCY": 30}, 30, (165,)),
    (6, "Live, delay and wrap", "wrap", {"DNVR-KSCY": 100}, 50, ()),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counts_arg(counts: dict[str, int]) -> str:
    return ",".join(f"{k}={v}" for k, v in counts.items())


def plan_of(phase: str, counts: dict[str, int], controls: int | None) -> list[str]:
    """The campaign's order as the campaign will draw it, one label per
    position: failure#trial, with 'd' for a delayed episode and 'c' for a
    control in the live campaigns."""
    import campaign as CA
    import hold as H
    import locator as L
    from config import rng_for
    rng = rng_for(CA.order_stream(phase))
    if phase == "locator":
        return [f"{d}#{t}" for d, t in L.plan(counts, rng)]
    if controls is not None:
        return [f"{f}#{t}{'d' if e else 'c'}" for f, t, e in H.plan(counts, controls, 1.0, rng)]
    if phase == "calibration":
        counts = dict(CA.CAL_TRIALS)
    return [f"{f}#{t}" for f, t in CA.phase_plan(phase, counts)]


def commands(phase: str, counts: dict[str, int], controls: int | None,
             splits: tuple, total: int) -> list[str]:
    """One command per session."""
    base = f"python src/campaign.py --phase {phase}"
    if phase != "calibration":
        base += f" --counts {counts_arg(counts)}"
    if controls is not None:
        base += f" --controls {controls} --eta {ETA}"
    edges = [0, *splits, total]
    out = []
    for a, b in zip(edges, edges[1:]):
        cmd = base
        if a:
            cmd += f" --start {a + 1}"
        if b < total:
            cmd += f" --until {b}"
        out.append(f"{cmd} --bench-max {BENCH_MAX}")
    return out


def record_text() -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("Main study record (study/protocol.md, agreed 31 October 2026)\n")
        print(f"protocol  study/protocol.md")
        print(f"          sha256 {sha256(PROTOCOL)}")
        print(f"data      {paths.name()}")
        print(f"bench     every session runs with --bench-max {BENCH_MAX}")
        print("timer     <eta> is the timer fitted on this study's calibration, written in the")
        print("          predictions record before campaign 3; both live campaigns use it\n")
        total = 0
        for number, title, phase, counts, controls, splits in CAMPAIGNS:
            order = plan_of(phase, counts, controls)
            total += len(order)
            import campaign as CA
            print(f"Campaign {number}: {title} ({phase}), {len(order)} episodes")
            what = ", ".join(f"{k} {v}" for k, v in counts.items())
            if controls is not None:
                what = ", ".join(f"{k} {v} delayed + {controls} controls" for k, v in counts.items())
            print(f"  counts    {what}")
            print(f"  order     seed stream {CA.order_stream(phase)}; sha256 of the order "
                  f"{hashlib.sha256(' '.join(order).encode()).hexdigest()[:16]}")
            print(f"  first     {', '.join(order[:10])}")
            for i, c in enumerate(commands(phase, counts, controls, splits, len(order)), 1):
                print(f"  session {i} {c}")
            print()
        print(f"Total {total} episodes. Campaign 2 is the fit: the rates, eta and the predictions,")
        print("committed before the first evaluation episode.")
    return buf.getvalue()


# --- a phase's captures into the files the analysis reads -------------------------------

FAILURE_PHASES = ("calibration", "evaluation", "hold2r", "wrap")


def process(phase: str) -> int:
    """episode_events.py and timer_check.py over every capture of a failure
    phase, into <phase>_events.csv (with its _segments file) and
    <phase>_timers.csv, which every session of the phase shares
    (calibrate.phase_sessions)."""
    import subprocess
    caps = sorted(str(p) for p in (paths.CAPTURE / phase).glob("*") if p.is_dir())
    if not caps:
        print(f"no captures under {(paths.CAPTURE / phase).relative_to(paths.ROOT)}")
        return 2
    src = Path(__file__).resolve().parent
    log = paths.OUT / f"episodes-{phase}.csv"
    for cmd in ([sys.executable, str(src / "episode_events.py"), *caps,
                 "--csv", str(paths.OUT / f"{phase}_events.csv"), "--brief"],
                [sys.executable, str(src / "timer_check.py"), *caps,
                 "--log", str(log), "--csv", str(paths.OUT / f"{phase}_timers.csv")]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        print("\n".join(r.stdout.strip().splitlines()[-3:]))
        if r.returncode not in (0, 1):
            print(r.stderr[-2000:])
            return r.returncode
    return 0


# --- campaign 2: the fit, the timer and the predictions ---------------------------------

def fit_text() -> str:
    """src/calibrate.py's report on the study's calibration (it also writes
    the calibration_*.csv files the rest of the analysis reads)."""
    import calibrate as C
    buf = io.StringIO()
    with redirect_stdout(buf):
        C.main([])
    return buf.getvalue()


def criteria_text(path: Path = PROTOCOL) -> str:
    """The protocol's criteria for campaigns 3 to 6, verbatim (Section 5,
    from the evaluation to the live campaigns)."""
    text = path.read_text()
    a = text.index("### Evaluation")
    b = text.index("### Comparison with existing algorithms")
    return text[a:b].strip() + "\n"


def predictions(boot: int = ETA_BOOT) -> tuple[float, list[dict], str]:
    """The timer and every prediction for campaigns 3 to 6, from the study's
    calibration: (eta in ms, rows for study_predictions.csv, the text)."""
    import numpy as np
    import calibrate as C
    import convergence as CV
    import locator as L
    import race as RC
    import section42 as S42
    import section43 as S43
    import topology as T

    cal = C.subsets(C.load())["kept"]
    R = S42.rates(cal, boot)
    p, ci, tm = R["params"], R["ci"], R["timer"]
    k, mu = p["kappa_node"], p["mu"]
    eta = round(tm["eta_ms"], 2)
    rng = np.random.default_rng(C.SEED)
    rows = []

    def row(campaign, quantity, where, kind, value, unit="ms"):
        rows.append({"campaign": campaign, "quantity": quantity, "where": where, "kind": kind,
                     "value": value, "unit": unit})

    buf = io.StringIO()
    with redirect_stdout(buf):
        print("Main study, campaign 2: the timer and the predictions for campaigns 3 to 6\n")
        print(f"From the study's calibration: {len(cal)} kept episodes (study/outputs/calibration_report.txt).")
        print(f"  lambda {p['lambda_node']:.4f}/ms ({ci['lambda'][0]:.3f}-{ci['lambda'][1]:.3f}), "
              f"mu {mu:.4f}/ms ({ci['mu'][0]:.3f}-{ci['mu'][1]:.3f}), "
              f"kappa {k:.4f} ({ci['kappa'][0]:.3f}-{ci['kappa'][1]:.3f}), delta {p['delta']:.2f} ms, "
              f"l {R['lag_mean']:.2f} ms (mean, {R['lag_n']} PLR originations)")
        print(f"  95% intervals: stratified bootstrap by failure, {boot} draws\n")
        print(f"Timer (Equations 3.16 and 3.17, 1% target): local rule {tm['local_ms']:.3f} ms, remote rule "
              f"{tm['remote_ms']:.3f} ms; eta = {eta:.2f} ms (95% {ci['eta'][0]:.2f}-{ci['eta'][1]:.2f})")
        print(f"Both live campaigns run with --eta {eta:.2f}.\n")
        for key, val in (("lambda", p["lambda_node"]), ("mu", mu), ("kappa", k)):
            row("2", key, "", "", val, "per ms" if key != "kappa" else "")
        row("2", "delta", "", "", p["delta"])
        row("2", "l", "", "", R["lag_mean"])
        row("2", "eta", "", "", eta)
        row("2", "eta_lo", "", "", ci["eta"][0])
        row("2", "eta_hi", "", "", ci["eta"][1])

        print("Campaign 3, evaluation. Mean loop time and chance of a loop, by pair (Propositions 3.3, 3.4):")
        for f in C.LOOPING:
            a = RC.analytic(f, "none", 0, k, mu)
            for kind in sorted({q[2] for q in RC.pairs(f)}):
                pr = RC.p_local(k) if kind == "local" else RC.p_remote(k)
                print(f"  {f:10s} {kind:6s} E[X] {a[kind]:.3f} ms, P {pr:.3f}")
                row("3", "loop_time", f, kind, a[kind])
                row("3", "loop_chance", f, kind, pr, "")
        for f in ("DNVR-SNVA", "ATLA-WASH", "NYCM-WASH"):
            print(f"  {f:10s} no pair: no loop")
            row("3", "loop_time", f, "any", 0.0)
        print("  Reconvergence, network chain from both endpoints (less delta and the origination lag):")
        for f in S42.CHAIN_FAILURES:
            m = CV.predicted(f, k) / mu
            print(f"    {f:10s} {m:.2f} ms")
            row("3", "reconvergence", f, "", m)
        drop = R["lag_mean"] + p["delta"] + 1 / mu
        print(f"  Drop without TI-LFA, l + delta + 1/mu: {drop:.2f} ms\n")
        row("3", "drop", "", "", drop)

        G = T.load_graph()
        print("Campaign 4, locator. ms from d's origination, installations less delta:")
        for d, q in L.predictions(G, k, mu).items():
            print(f"  {d}: every other router, network chain {q['t_all_ms']:.2f}; segment {q['segment']} "
                  f"(path {' '.join(q['path'])}): network chain {q['t_seg_ms']:.2f}, path chain {q['path_chain_ms']:.2f}")
            row("4", "t_all", d, "network", q["t_all_ms"])
            row("4", "t_seg", d, "network", q["t_seg_ms"])
            row("4", "t_seg", d, "path", q["path_chain_ms"])
        print("  L4 uses the campaign's own installation rate, so it has no number before the run.\n")

        print(f"Campaign 5, the delay at the PLR at eta = {eta:.2f} ms:")
        print(f"  model: a local loop still forms in {S43.p_loop_after(k, mu, eta):.2%} of failures (Eq. 3.13)")
        row("5", "local_loop_chance", "", "local", S43.p_loop_after(k, mu, eta), "")
        for f in C.LOOPING:
            a0, a = RC.analytic(f, "none", 0, k, mu), RC.analytic(f, "rfc8333", eta, k, mu)
            r = RC.replay(cal, f, "rfc8333", eta, rng)
            r0 = RC.replay(cal, f, "none", 0, rng)
            print(f"  {f:10s} race: local {a['local']:.3f} of {a0['local']:.3f} ms, remote {a['remote']:.3f} of "
                  f"{a0['remote']:.3f}; replay on the calibration: local {r['local_ms']:.3f} of {r0['local_ms']:.3f},"
                  f" remote {r['remote_ms']:.3f} of {r0['remote_ms']:.3f} (n={r['episodes']})")
            for kind in ("local", "remote"):
                row("5", "race_left", f, kind, a[kind])
                row("5", "replay_left", f, kind, r[f"{kind}_ms"])
        print()
        print(f"Campaign 6, the delay and the wrap at DNVR-KSCY at eta = {eta:.2f} ms:")
        a = RC.analytic("DNVR-KSCY", "combined", eta, k, mu)
        r = RC.replay(cal, "DNVR-KSCY", "combined", eta, rng)
        print(f"  race: local {a['local']:.3f}, remote {a['remote']:.3f} ms; replay on the calibration: "
              f"local {r['local_ms']:.3f}, remote {r['remote_ms']:.3f} ms (n={r['episodes']})\n")
        for kind in ("local", "remote"):
            row("6", "race_left", "DNVR-KSCY", kind, a[kind])
            row("6", "replay_left", "DNVR-KSCY", kind, r[f"{kind}_ms"])

        print("Commands, campaigns 3 to 6 (each session after the session checks):")
        for number, title, phase, counts, controls, splits in CAMPAIGNS[1:]:
            n = len(plan_of(phase, counts, controls))
            for i, c in enumerate(commands(phase, counts, controls, splits, n), 1):
                print(f"  {number}.{i} {c.replace(ETA, f'{eta:.2f}')}")
        print("\nCriteria (study/protocol.md, Section 5, verbatim):\n")
        print(criteria_text())
    return eta, rows, buf.getvalue()


def main(argv=None) -> int:
    import argparse
    import provenance as P
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true", help="print the plan and the commands")
    g.add_argument("--record", action="store_true", help="write study/outputs/study_record.txt")
    g.add_argument("--process", choices=FAILURE_PHASES, metavar="PHASE",
                   help="turn a failure phase's captures into its events and timers files")
    g.add_argument("--fit", action="store_true", help="fit the rates on the study's calibration")
    g.add_argument("--predict", action="store_true", help="write the predictions record")
    a = ap.parse_args(argv)
    if not paths.STUDY:
        print("the study runs with THESIS_DATA=study")
        return 2
    if a.process:
        return process(a.process)
    if a.fit:
        text = fit_text()
        print(text, end="")
        P.write_text(FIT_REPORT, text, comment="#")
        print(f"\n  written  {FIT_REPORT.relative_to(paths.ROOT)}")
        return 0
    if a.predict:
        if PREDICTIONS.exists():
            print(f"{PREDICTIONS.relative_to(paths.ROOT)} exists already: the predictions are recorded once")
            return 2
        if P.stamp()["code_dirty"]:
            print("the working tree is not clean: commit the fit first, so the record names what it came from")
            return 2
        eta, rows, text = predictions()
        print(text, end="")
        # the table is written outside the tree first, so that both files'
        # stamps see the clean tree the predictions came from
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / PRED_CSV.name
            P.write_csv(staged, rows)
            P.write_text(PREDICTIONS, text + f"\nstudy_predictions.csv sha256 {sha256(staged)}\n",
                         comment="#")
            shutil.move(str(staged), PRED_CSV)
        print(f"\n  written  {PREDICTIONS.relative_to(paths.ROOT)}  {PRED_CSV.relative_to(paths.ROOT)}")
        return 0
    text = record_text()
    print(text, end="")
    if a.record:
        if RECORD.exists():
            print(f"\n  {RECORD.relative_to(paths.ROOT)} exists already: the record is written once")
            return 2
        if P.stamp()["code_dirty"]:
            print("\n  the working tree is not clean: commit first, so the record names the code that runs")
            return 2
        P.write_text(RECORD, text, comment="#")
        print(f"\n  written  {RECORD.relative_to(paths.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
