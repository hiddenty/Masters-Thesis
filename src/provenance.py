"""
Step 5 — provenance.

Every artefact carries the hash of the spec file that produced it, the code
commit, and the environment. Nothing writes a CSV or JSON directly; everything
goes through write_csv() or write_json() here.

Regenerable dumps under derived/ are excluded from version control (Step 2).
The manifest is what makes that honest: outputs/manifest.csv records the
SHA-256 of every such file and IS committed, so a regenerated dump can be
checked against the one the published numbers came from.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import networkx
import platform

import config
import topology as T

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "derived"
OUTPUTS = ROOT / "outputs"
MANIFEST = OUTPUTS / "manifest.csv"

_STAMP_PREFIX = "#!"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def content_hash(path: Path) -> str:
    """SHA-256 of an artefact's CONTENT, ignoring its provenance header.

    Provenance carries a timestamp, which changes on every run. Hashing raw
    bytes would therefore report every legitimate regeneration as tampering,
    and a check that always fires is a check that gets ignored. What must be
    reproducible is the data; the timestamp is metadata about when it was
    produced.

    JSON written by write_json  -> canonical hash of the `data` payload.
    CSV written by write_csv    -> hash of the non-`#!` lines.
    Anything else               -> hash of the raw bytes.
    """
    raw = path.read_bytes()

    if path.suffix == ".json":
        try:
            body = json.loads(raw)
            if isinstance(body, dict) and "_provenance" in body and "data" in body:
                canon = json.dumps(body["data"], sort_keys=True,
                                   separators=(",", ":")).encode()
                return hashlib.sha256(canon).hexdigest()
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

    if path.suffix == ".csv":
        try:
            lines = [ln for ln in raw.decode().splitlines()
                     if not ln.startswith(_STAMP_PREFIX)]
            if len(lines) < len(raw.decode().splitlines()):
                return hashlib.sha256("\n".join(lines).encode()).hexdigest()
        except UnicodeDecodeError:
            pass

    return hashlib.sha256(raw).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unavailable"


def stamp() -> dict:
    """The provenance block embedded in every artefact."""
    dirty = _git("status", "--porcelain")
    return {
        "spec_sha256": T.spec_hash(),
        "code_commit": _git("rev-parse", "--short", "HEAD"),
        "code_dirty": bool(dirty) if dirty != "unavailable" else None,
        "seed": config.SEED,
        "python": platform.python_version(),
        "networkx": networkx.__version__,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# --- CSV with a provenance header ------------------------------------------

def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> dict:
    """Write rows to CSV, prefixed with `#!key=value` provenance lines.

    Read back with read_csv(), or with
    pandas.read_csv(path, comment='#') if only the data is wanted.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = stamp()
    fieldnames = fieldnames or list(rows[0].keys())

    with open(path, "w", newline="") as f:
        for k, v in meta.items():
            f.write(f"{_STAMP_PREFIX}{k}={v}\n")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return meta


def read_csv(path: Path) -> tuple[dict, list[dict]]:
    """Return (provenance, rows)."""
    meta, data_lines = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith(_STAMP_PREFIX):
                k, _, v = line[len(_STAMP_PREFIX):].strip().partition("=")
                meta[k] = v
            else:
                data_lines.append(line)
    return meta, list(csv.DictReader(data_lines))


def write_json(path: Path, payload: dict | list) -> dict:
    """Write JSON with provenance under a `_provenance` key."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = stamp()
    body = {"_provenance": meta, "data": payload}
    with open(path, "w") as f:
        json.dump(body, f, indent=2, sort_keys=True)
        f.write("\n")
    return meta


def write_text(path: Path, text: str, comment: str = "%") -> dict:
    """Write a text artefact, such as a LaTeX table, under the same stamp.

    The provenance block becomes leading comment lines, `%#!key=value` for
    LaTeX, so the file still compiles, still says where it came from, and
    turns up in the same grep for `#!spec_sha256` as every CSV.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = stamp()
    with open(path, "w") as f:
        for k, v in meta.items():
            f.write(f"{comment}{_STAMP_PREFIX}{k}={v}\n")
        f.write(text if text.endswith("\n") else text + "\n")
    return meta


# --- Manifest for the regenerable dumps ------------------------------------

def update_manifest(directory: Path | None = None) -> list[dict]:
    """Record the SHA-256 of every file under derived/. Commit the result.

    The directory defaults to DERIVED, resolved at call time rather than in the
    signature, so that reconfiguring the module paths takes effect.
    """
    directory = Path(directory) if directory is not None else DERIVED
    rows = []
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.name != "README.md":
            rows.append({
                "path": str(p.relative_to(ROOT)),
                "sha256": content_hash(p),
                "bytes": p.stat().st_size,
            })
    if not rows:
        rows = [{"path": "", "sha256": "", "bytes": 0}]
    write_csv(MANIFEST, rows, fieldnames=["path", "sha256", "bytes"])
    return rows


def verify_manifest() -> tuple[bool, list[str]]:
    """Check derived/ against the committed manifest.

    Returns (ok, problems). A mismatch means the code or the spec changed
    since the published numbers were produced.
    """
    if not MANIFEST.exists():
        return False, ["outputs/manifest.csv not found — run update_manifest()"]

    meta, rows = read_csv(MANIFEST)
    problems = []

    if meta.get("spec_sha256") != T.spec_hash():
        problems.append(
            f"spec changed: manifest built against {meta.get('spec_sha256', '?')[:12]}, "
            f"file is now {T.spec_hash()[:12]} — regenerate everything"
        )

    recorded = {r["path"]: r for r in rows if r["path"]}
    for path, row in recorded.items():
        p = ROOT / path
        if not p.exists():
            problems.append(f"missing: {path} — regenerate")
        elif content_hash(p) != row["sha256"]:
            problems.append(f"differs from manifest: {path}")

    present = {str(p.relative_to(ROOT)) for p in DERIVED.rglob("*")
               if p.is_file() and p.name != "README.md"}
    for extra in sorted(present - set(recorded)):
        problems.append(f"not in manifest: {extra}")

    return not problems, problems


if __name__ == "__main__":
    import sys

    meta = stamp()
    print()
    for k, v in meta.items():
        print(f"  {k:16} {v}")

    if meta["code_dirty"]:
        print("\n  WARNING: uncommitted changes. Artefacts stamped with a commit "
              "that does not describe the code that produced them.")

    print()
    ok, problems = verify_manifest()
    if ok:
        print("  manifest      verified\n")
    else:
        for p in problems:
            print(f"  manifest      {p}")
        print()
        sys.exit(1)
