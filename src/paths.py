"""
Where the campaigns' data live.

The pilot's campaigns (12-27 October 2026) wrote their episode logs, records
and reports to outputs/ and their captures to capture/ at the repository's
root. The main study (agreed 31 October 2026, study/protocol.md) runs every
campaign again and writes to study/outputs/ and study/capture/ instead, so
that the pilot's files stay exactly as they were.

The choice is made once, by the environment:

    export THESIS_DATA=study      the main study
    (unset)                       the pilot, as before

Every script that reads or writes campaign data takes its paths from here,
so the campaign and its analysis cannot point at different data. Static
outputs that do not come from a campaign (the probe plan, the repair paths,
Objective 1's enumeration tables) stay in outputs/ either way.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PILOT_OUT = ROOT / "outputs"
PILOT_CAPTURE = ROOT / "capture"
CHOICES = ("", "study")

_choice = os.environ.get("THESIS_DATA", "").strip().strip("/")
if _choice not in CHOICES:
    raise SystemExit(f"THESIS_DATA={_choice!r}: expected 'study' or nothing (the pilot)")

STUDY = _choice == "study"
DATA = ROOT / "study" if STUDY else ROOT
OUT = DATA / "outputs"
CAPTURE = DATA / "capture"
STREAM_PREFIX = "study:" if STUDY else ""


def name() -> str:
    """The data set in use, as the session header and reports print it."""
    return "main study (study/outputs, study/capture)" if STUDY else "pilot (outputs, capture)"


def is_pilot(path: Path) -> bool:
    """Whether a path is the pilot's own outputs or capture directory, or inside one."""
    p = Path(path).resolve()
    return any(p == d.resolve() or p.is_relative_to(d.resolve()) for d in (PILOT_OUT, PILOT_CAPTURE))
