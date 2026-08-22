"""
Objective 2, Steps 61-62 acceptance tests.

The register must reflect what the objective established, not what it set out
to establish. Three entries changed and each is checked.
"""

import pytest

import objective2 as O2
import provenance as P
import topology as T


@pytest.fixture(scope="module")
def register():
    return {r["id"]: r for r in O2.build_register()}


# --- Step 61 ---------------------------------------------------------------

def test_every_artefact_exists_and_is_current():
    for name in O2.ARTEFACTS:
        path = O2.OUT / name
        assert path.exists(), name
        meta, rows = P.read_csv(path)
        assert meta["spec_sha256"] == T.spec_hash(), name
        assert rows, name


def test_every_artefact_names_its_producing_step():
    for name, desc in O2.ARTEFACTS.items():
        assert "Step" in desc, name


def test_run_exits_zero():
    assert O2.main() == 0


# --- Step 51: the register -------------------------------------------------

def test_register_covers_a0_to_a6(register):
    assert set(register) == {f"A{i}" for i in range(7)}


def test_a1_no_longer_defers_to_measurement(register):
    """It said the residual must be measured. It is computed."""
    a1 = register["A1"]
    assert "KNOWN FALSE" in a1["status"]
    assert "computed analytically" in a1["status"]
    assert "not measured" in a1["status"]
    assert "validates" in a1["tested_in"]


def test_a1_records_the_residual_magnitude(register):
    """A statement of falsity without a magnitude is not actionable."""
    assert "%" in register["A1"]["status"]


def test_a4_is_closed(register):
    """It was open pending the Objective 2 loop map."""
    a4 = register["A4"]
    assert "TESTED" in a4["status"]
    assert "open" not in a4["status"].lower()
    assert "Step 49" in a4["tested_in"]


def test_a6_is_present_and_flagged_untested(register):
    """Introduced at Step 25 and honestly marked as not yet observed."""
    a6 = register["A6"]
    assert "segment endpoint" in a6["statement"]
    assert "not yet tested" in a6["tested_in"]
    assert "RFC 8986" in a6["source"]


def test_every_entry_has_a_source(register):
    for r in register.values():
        assert r["source"] and r["holds_when"]


def test_no_entry_still_points_at_objective_2(register):
    """Objective 2 is finished; nothing may still defer to it."""
    for r in register.values():
        assert "Objective 2 loop map" not in r["tested_in"]


def test_untested_assumptions_are_named(register):
    """A0, A2 and A6 remain empirical claims and must say so."""
    for i in ("A0", "A2", "A6"):
        assert "untested" in register[i]["status"] or \
               "not yet tested" in register[i]["tested_in"]
