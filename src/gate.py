"""
Objective 2, Step 1 — entry gate.

Objective 2 builds on Objective 1's artefacts. This establishes that they are
present, current, and produced from the specification file now on disk.

The manifest alone is not sufficient for this. It covers derived/, which holds
the regenerable dumps, and says nothing about outputs/, which is where every
artefact Objective 2 actually reads lives. Each of those carries a
`#!spec_sha256=` stamp, so checking the stamps closes the gap at no cost.

The gate also distinguishes two manifest outcomes that verify_manifest reports
alike. A MISSING dump is benign: derived/ is excluded from version control, so
a fresh clone has none, and the fix is to re-run one command. A DIFFERING dump
is not benign: the content changed without the manifest being updated.

    python src/gate.py

Exit 0 if Objective 2 may proceed, 1 otherwise.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import provenance as P
import topology as T

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
DERIVED = ROOT / "derived"

# Artefact -> the command that produces it. A gate that reports a gap without
# naming the remedy makes the reader go looking.
PRODUCER = {
    "preconditions.csv": "python src/preconditions.py",
    "repair_paths.csv": "python src/forwarding.py",
    "affected_sets.csv": "python src/forwarding.py",
    "ordering_counts.csv": "python src/orderings.py",
    "omega_levels.csv": "python src/orderings.py",
    "measure_levels.csv": "python src/measure.py",
    "measure_summary.csv": "python src/measure.py",
    "assumptions.csv": "python src/measure.py",
    "levels.csv": "python src/levels.py",
    "gap_predictions.csv": "python src/levels.py",
    "verification.csv": "python src/verify_enumerator.py",
    "sampler_certificate.csv": "python src/sampler.py",
    "orderings_*.json": "python src/orderings.py",
    "measure_*.json": "python src/measure.py",
}

# What Objective 2 reads, and the step of the procedure that reads it.
REQUIRED = [
    ("outputs/measure_levels.csv", "Step 3", "level sums of P(A)"),
    ("outputs/omega_levels.csv", "Step 3", "|Omega_k| per level"),
    ("outputs/ordering_counts.csv", "Step 3", "|Sigma(e_f)| per failure"),
    ("outputs/repair_paths.csv", "Step 4", "TI-LFA repair state (Step 10)"),
    ("outputs/affected_sets.csv", "Step 4", "R(d), needed by Phase 5"),
    ("outputs/levels.csv", "Step 5", "E[G_k] and phi_k"),
    ("outputs/gap_predictions.csv", "Step 5", "sum E[G_k] per failure"),
    ("outputs/assumptions.csv", "Step 51", "assumption register"),
    ("spec/topology.yaml", "Step 6", "chains, metrics, indexing"),
    ("derived/measure_*.json", "Step 3", "per-state P(A) — NOT committed"),
    ("derived/orderings_*.json", "Step 34", "orderings, for the direct check"),
]

fails: list[str] = []
warns: list[str] = []


def line(label: str, ok: bool, detail: str = "", warn: bool = False) -> None:
    mark = "ok  " if ok else ("warn" if warn else "FAIL")
    print(f"  {label:<34} {mark}  {detail}")
    if not ok:
        (warns if warn else fails).append(label)


def main() -> int:
    spec = T.spec_hash()
    print(f"\n  spec  {spec}\n")

    # --- required inputs ---------------------------------------------------
    print("  Inputs required by Objective 2")
    for rel, step, why in REQUIRED:
        if "*" in rel:
            d, pat = rel.split("/")
            found = len(list((ROOT / d).glob(pat))) if (ROOT / d).is_dir() else 0
            ok = found > 0
            detail = f"{found} files   {step}: {why}"
        else:
            ok = (ROOT / rel).exists()
            detail = f"{step}: {why}"
        line(rel, ok, detail)
        if not ok:
            cmd = PRODUCER.get(rel.split("/")[-1])
            if cmd:
                print(f"  {'':<34}       regenerate with: {cmd}")

    # --- stamps ------------------------------------------------------------
    print("\n  Artefact stamps against the current spec")
    stale = []
    for f in sorted(OUTPUTS.glob("*.csv")):
        if f.name == "manifest.csv":
            continue
        try:
            meta, _ = P.read_csv(f)
        except Exception:
            stale.append((f.name, "unreadable"))
            continue
        stamped = meta.get("spec_sha256", "")
        if stamped != spec:
            stale.append((f.name, stamped[:12] or "unstamped"))
    line("all outputs/*.csv current", not stale,
         "manifest does not cover these" if not stale else "")
    for name, got in stale:
        print(f"  {'':<34}       {name}: stamped {got}, spec is {spec[:12]}")
        cmd = PRODUCER.get(name)
        if cmd:
            print(f"  {'':<34}       regenerate with: {cmd}")

    # --- manifest ----------------------------------------------------------
    print("\n  Manifest")
    ok, problems = P.verify_manifest()
    missing = [p for p in problems if p.startswith("missing")]
    differs = [p for p in problems if "differs" in p or "not in manifest" in p]
    changed = [p for p in problems if "spec changed" in p]
    other = [p for p in problems if p not in missing + differs + changed]

    line("spec unchanged since manifest", not changed)
    for p in changed:
        print(f"  {'':<34}       {p}")

    line("no dump differs from manifest", not differs)
    for p in differs[:5]:
        print(f"  {'':<34}       {p}")

    line("regenerable dumps present", not missing,
         f"{len(missing)} absent — benign, regenerate" if missing else "",
         warn=True)
    if missing:
        print(f"  {'':<34}       python src/orderings.py && python src/measure.py")
    for p in other:
        line("manifest", False, p)

    # --- working tree ------------------------------------------------------
    print("\n  Working tree")
    dirty = P._git("status", "--porcelain")
    line("committed", not dirty or dirty == "unavailable",
         "uncommitted changes; artefacts will carry a stale commit"
         if dirty and dirty != "unavailable" else "", warn=True)

    print()
    if fails:
        print(f"  GATE CLOSED — {len(fails)} blocking: {', '.join(fails)}\n")
        return 1
    if warns:
        print(f"  Gate open with {len(warns)} warning(s). "
              f"Objective 2 may proceed.\n")
        return 0
    print("  Gate open. Objective 1 artefacts present, current and verified.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
