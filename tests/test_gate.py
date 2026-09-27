"""
Objective 2, Step 1 acceptance tests.

The negative cases are the point: a gate that has only ever opened has not been
shown to close. Each constructs a condition Objective 2 must not build on, and
requires the gate to detect it.
"""

import shutil
from pathlib import Path

import pytest

import gate as GA
import provenance as P
import topology as T


def _reset():
    GA.fails.clear()
    GA.warns.clear()


@pytest.fixture(autouse=True)
def clean():
    _reset()
    yield
    _reset()


# --- positive --------------------------------------------------------------

def test_gate_opens_on_a_clean_tree():
    assert GA.main() == 0
    assert GA.fails == []


def test_every_required_input_names_a_step():
    for rel, step, why in GA.REQUIRED:
        assert step.startswith("Step") and why


def test_every_required_input_has_a_producer():
    """A gate that reports a gap without naming the remedy is half a gate."""
    for rel, _, _ in GA.REQUIRED:
        name = rel.split("/")[-1]
        if name.endswith(".yaml"):
            continue
        assert name in GA.PRODUCER, f"no producer recorded for {rel}"


def test_producers_exist_as_scripts():
    for cmd in set(GA.PRODUCER.values()):
        script = GA.ROOT / cmd.split()[-1]
        assert script.exists(), f"{cmd} names a script that does not exist"


# --- the gap this step found ----------------------------------------------

def test_manifest_does_not_cover_outputs():
    """Records the reason the stamp check exists.

    The manifest tracks derived/. Objective 2 reads outputs/. If this ever
    starts failing, the manifest has been widened and the stamp check may be
    redundant.
    """
    _, rows = P.read_csv(P.MANIFEST)
    tracked = {r["path"] for r in rows if r["path"]}
    assert tracked, "manifest is empty"
    assert all(p.startswith("derived/") for p in tracked)
    assert not any(p.startswith("outputs/") for p in tracked)


def test_every_output_carries_a_current_stamp():
    spec = T.spec_hash()
    for f in sorted(GA.OUTPUTS.glob("*.csv")):
        if f.name == "manifest.csv":
            continue
        meta, _ = P.read_csv(f)
        assert meta.get("spec_sha256") == spec, f"{f.name} is stale"


def test_per_state_measure_is_not_committed():
    """Objective 2's most important input is regenerable, not tracked.

    Recorded so the gate's insistence on naming a regeneration command is not
    mistaken for over-engineering.
    """
    assert list(GA.DERIVED.glob("measure_*.json")), "per-state P(A) absent"


# --- negative: the gate must close ----------------------------------------

@pytest.mark.real_outputs
def test_gate_closes_when_a_required_input_is_absent(tmp_path, monkeypatch):
    victim = GA.OUTPUTS / "levels.csv"
    backup = tmp_path / "levels.csv"
    shutil.copy(victim, backup)
    victim.unlink()
    try:
        assert GA.main() == 1
        assert any("levels.csv" in f for f in GA.fails)
    finally:
        shutil.copy(backup, victim)


def test_gate_closes_on_a_stale_stamp(tmp_path):
    victim = GA.OUTPUTS / "gap_predictions.csv"
    backup = tmp_path / "gap.csv"
    shutil.copy(victim, backup)
    text = victim.read_text().replace(
        f"spec_sha256={T.spec_hash()}", "spec_sha256=" + "0" * 64)
    victim.write_text(text)
    try:
        assert GA.main() == 1
        assert any("current" in f for f in GA.fails)
    finally:
        shutil.copy(backup, victim)


def test_gate_closes_when_the_spec_changes(monkeypatch):
    monkeypatch.setattr(T, "spec_hash", lambda *a, **k: "f" * 64)
    monkeypatch.setattr(GA.T, "spec_hash", lambda *a, **k: "f" * 64)
    assert GA.main() == 1


def test_missing_dump_is_a_warning_not_a_failure(tmp_path):
    """A fresh clone has no derived/. That is benign and must not block."""
    victim = next(GA.DERIVED.glob("orderings_*.json"))
    backup = tmp_path / victim.name
    shutil.copy(victim, backup)
    victim.unlink()
    try:
        code = GA.main()
        assert code == 0, "an absent regenerable dump must not close the gate"
        assert any("regenerable" in w for w in GA.warns)
    finally:
        shutil.copy(backup, victim)


def test_differing_dump_is_a_failure_not_a_warning(tmp_path):
    """A changed dump is not benign: content moved without the manifest."""
    victim = next(GA.DERIVED.glob("orderings_*.json"))
    backup = tmp_path / victim.name
    shutil.copy(victim, backup)
    victim.write_text(victim.read_text().replace('"count":', '"COUNT":', 1))
    try:
        assert GA.main() == 1
        assert any("differs" in f for f in GA.fails)
    finally:
        shutil.copy(backup, victim)
