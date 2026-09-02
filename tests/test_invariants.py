"""
Objective 2, Step 2 acceptance tests.

The contract is only worth having if it detects a broken invariant. Each
negative case breaks one and requires the contract to name the blocked step.
"""

import pytest

import invariants as I
import topology as T


@pytest.fixture(autouse=True)
def clean():
    I.results.clear()
    yield
    I.results.clear()


# --- positive --------------------------------------------------------------

def test_contract_holds():
    assert I.main() == 0


def test_every_invariant_names_a_dependent_step():
    """A failure must report a blocked step, not only a red invariant."""
    I.check_all()
    for iid, depends, _, _ in I.results:
        assert "Step" in depends or "Lemma" in depends, iid


def test_contract_covers_the_load_bearing_results():
    I.check_all()
    ids = {r[0].split()[0] for r in I.results}
    assert {"I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8a", "I8b", "I9", "I10"} <= ids


# --- the weakness this step addresses -------------------------------------

def test_a_count_would_not_detect_a_deleted_test(tmp_path):
    """Records why the contract exists rather than an expected test count.

    A suite reporting 'N passed' is satisfied by N passing tests. Delete a
    file and the remaining suite still passes; only a remembered number
    catches it, and that number goes stale whenever a test is added.
    """
    from pathlib import Path
    n_files = len(list((Path(I.__file__).resolve().parent.parent / "tests").glob("test_*.py")))
    assert n_files >= 8, "test modules have been removed"


def test_step_43_closure_is_checked_not_just_a_test_count():
    """Through Objective 1 this checked the xfail marker's identity. The
    deferral is closed, so it now checks the implementation itself.
    """
    ok, detail = I._step43_closed()
    assert ok and "levels" in detail


# --- negative: the contract must break ------------------------------------

def test_contract_breaks_on_a_wrong_ordering_total(monkeypatch):
    monkeypatch.setattr(I.O, "count_orderings_dp", lambda *a, **k: 1)
    assert I.main() == 1
    assert any(r[0].startswith("I4") and not r[2] for r in I.results)


def test_contract_breaks_on_an_equal_cost_tie(monkeypatch):
    monkeypatch.setattr(I.T, "count_ecmp_ties", lambda G: [("A", "B", 2)])
    assert I.main() == 1
    blocked = [r for r in I.results if r[0].startswith("I2")]
    assert blocked and not blocked[0][2]
    assert "functional graph" in blocked[0][1]


def test_contract_breaks_on_a_broken_gap_identity(monkeypatch):
    from fractions import Fraction
    monkeypatch.setattr(I.L, "expected_gap_by_state",
                        lambda Gf, A: Fraction(1, 7))
    assert I.main() == 1
    assert any(r[0].startswith("I8a") and not r[2] for r in I.results)


def test_contract_breaks_if_step_43_regresses(monkeypatch):
    """I10 guarded the deferral through Objective 1; it now guards the
    implementation that closed it."""
    monkeypatch.setattr(I, "_step43_closed", lambda: (False, "regressed"))
    assert I.main() == 1
    blocked = [r for r in I.results if r[0].startswith("I10")]
    assert blocked and "Step 49" in blocked[0][1]


def test_failure_report_names_the_blocked_step(monkeypatch, capsys):
    monkeypatch.setattr(I.T, "count_ecmp_ties", lambda G: [("A", "B", 2)])
    I.main()
    out = capsys.readouterr().out
    assert "CONTRACT BROKEN" in out
    assert "Step 12" in out, "the report must name what is blocked"
