"""
Tests for the campaign guards added on 2026-09-28: the clock-step guard, the
halt rule and resuming. The loop tests replace run_episode, so no lab is
needed.
"""

import sys

import pytest

import campaign as C


# --- clock steps -------------------------------------------------------------

def test_offset_is_stable_without_a_step():
    a, b = C.clock_offset(), C.clock_offset()
    assert abs(b - a) < 0.001


def test_a_change_within_tolerance_keeps_ok():
    assert C.classify_clock_step("ok", "", 100.0, 100.0004) == ("ok", "", 0.4)


def test_a_forward_step_marks_clock_step():
    status, reason, step = C.classify_clock_step("ok", "", 100.0, 100.5)
    assert status == "clock-step" and step == 500.0
    assert "+500.000 ms" in reason


def test_a_backward_step_is_flagged_too():
    status, _, step = C.classify_clock_step("ok", "", 100.0, 99.9)
    assert status == "clock-step" and step == -100.0


def test_a_worse_status_is_kept():
    got = C.classify_clock_step("no-recovery", "ATLA: no route to CHIN", 100.0, 101.0)
    assert got[:2] == ("no-recovery", "ATLA: no route to CHIN")


# --- the halt rule -----------------------------------------------------------

def test_halt_needs_three_consecutive_failures():
    assert not C.should_halt(["aborted", "aborted"])
    assert C.should_halt(["ok", "aborted", "aborted", "aborted"])


def test_an_ok_episode_resets_the_count():
    assert not C.should_halt(["aborted", "aborted", "ok", "aborted", "aborted"])


def test_no_recovery_counts_toward_the_halt():
    assert C.should_halt(["aborted", "no-recovery", "aborted"])


def test_a_clock_step_does_not_count_toward_the_halt():
    """A clock step says nothing about the lab's state."""
    assert not C.should_halt(["clock-step", "aborted", "aborted"])


def test_a_resumed_run_does_not_overwrite_the_first_file():
    assert C.episodes_csv(1).name == "episodes.csv"
    assert C.episodes_csv(4).name == "episodes-from-004.csv"


def test_the_resume_command_keeps_the_arguments():
    assert (C.resume_command("DNVR-KSCY", 10, 4)
            == "python src/campaign.py --failure DNVR-KSCY --trials 10 --start 4")
    assert C.resume_command(None, C.TRIALS, 7) == "python src/campaign.py --start 7"


# --- the loop, with the lab replaced ----------------------------------------

def _episode(status):
    def run(G, f, t):
        return {"failure": f, "trial": t, "node": "X", "iface": "eth0",
                "status": status, "events": 0, "included": 0, "unparsed": 0,
                "duration_s": 0.0, "clock_step_ms": "",
                "reason": "" if status == "ok" else "ATLA: no route to CHIN"}
    return run


@pytest.fixture
def loop(monkeypatch, tmp_path):
    """Run main() on DNVR-KSCY with ten trials and a stubbed episode."""
    written = {}
    monkeypatch.setattr(C, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(C.P, "write_csv",
                        lambda path, rows: written.update(path=path, rows=rows))

    def run(status, *extra):
        monkeypatch.setattr(C, "run_episode", _episode(status))
        monkeypatch.setattr(sys, "argv", ["campaign.py", "--failure", "DNVR-KSCY",
                                          "--trials", "10", *extra])
        return C.main(), written
    return run


def test_a_lab_that_stays_down_halts_the_run(loop, capsys):
    code, written = loop("aborted")
    assert code == 3
    assert len(written["rows"]) == C.HALT_AFTER
    assert written["path"].name == "episodes.csv"
    assert "--failure DNVR-KSCY --trials 10 --start 4" in capsys.readouterr().out


def test_a_resumed_run_continues_the_seeded_order(loop, capsys):
    plan = [(f, t) for f, t in C.episode_plan(10) if f == "DNVR-KSCY"]
    code, written = loop("aborted", "--start", "4")
    assert code == 3
    assert written["path"].name == "episodes-from-004.csv"
    assert [(r["failure"], r["trial"]) for r in written["rows"]] == plan[3:6]
    out = capsys.readouterr().out
    assert "resuming at position 4: 7 episodes left" in out
    assert "--start 7" in out


def test_a_healthy_lab_runs_the_whole_plan(loop):
    code, written = loop("ok")
    assert code == 0 and len(written["rows"]) == 10


def test_a_start_beyond_the_plan_is_refused(loop):
    with pytest.raises(SystemExit) as e:
        loop("ok", "--start", "11")
    assert e.value.code == 2
