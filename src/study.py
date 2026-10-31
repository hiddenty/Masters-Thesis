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

The record is committed before the first calibration episode.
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


def main(argv=None) -> int:
    import argparse
    import provenance as P
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true", help="print the plan and the commands")
    g.add_argument("--record", action="store_true", help="write study/outputs/study_record.txt")
    a = ap.parse_args(argv)
    if not paths.STUDY:
        print("the study runs with THESIS_DATA=study")
        return 2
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
