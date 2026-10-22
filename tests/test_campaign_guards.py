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

def _episode(status, roots=None):
    def run(G, f, t, root=None, bench_base=None):
        if roots is not None:
            roots.append(root)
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


# --- Objective 1's phases (trial protocol, 11 October 2026) ----------------

def test_the_calibration_plan_is_the_protocols():
    plan = C.phase_plan("calibration", C.CAL_TRIALS)
    counts = {}
    for f, t in plan:
        counts[f] = counts.get(f, 0) + 1
    assert counts == {"LOSA-SNVA": 60, "DNVR-KSCY": 60, "IPLS-KSCY": 60, "CHIN-IPLS": 60,
                      "DNVR-SNVA": 60, "ATLA-WASH": 30, "NYCM-WASH": 30}
    assert len(plan) == 360 and len(set(plan)) == 360
    assert plan == C.phase_plan("calibration", C.CAL_TRIALS)
    runs = 1 + sum(a[0] != b[0] for a, b in zip(plan, plan[1:]))
    assert runs > 200, "episodes appear grouped by failure"


def test_the_two_phases_draw_different_orders():
    counts = {f: 20 for f in C.I.O1}
    assert C.phase_plan("calibration", counts) != C.phase_plan("evaluation", counts)


@pytest.mark.parametrize("text, want", [
    ("DNVR-KSCY=34,CHIN-IPLS=89", {"DNVR-KSCY": 34, "CHIN-IPLS": 89}),
    (" DNVR-SNVA=20 ,", {"DNVR-SNVA": 20}),
])
def test_evaluation_counts_are_read(text, want):
    assert C.parse_counts(text) == want


@pytest.mark.parametrize("text", ["ATLA-HSTN=5", "DNVR-KSCY=0", "DNVR-KSCY=x", ""])
def test_bad_evaluation_counts_are_refused(text):
    with pytest.raises(ValueError):
        C.parse_counts(text)


def test_episode_flags():
    rec = {"status": "ok", "monitor": "fifo50 x11", "cpu_busy_pct": 14.0, "cpu_steal_pct": 0.0,
           "log_problems": "", "unparsed": 0}
    assert C.episode_flags(rec, "", 11) == ""
    rec.update(monitor="fifo50 x10, normal x1", cpu_busy_pct=61.0, cpu_steal_pct=7.5,
               log_problems="KSCY: isisd.log does not exist", unparsed=2)
    assert C.episode_flags(rec, "...\n#!probe-timeout\n", 11) == (
        "monitor;cpu;steal;router-log;probe-timeout;unparsed")
    assert C.episode_flags(dict(rec, status="aborted"), "", 11) == ""


@pytest.fixture
def phase(monkeypatch, tmp_path):
    """Run main() for a phase with a stubbed episode."""
    written, roots = {}, []
    monkeypatch.setattr(C, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(C, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(C.P, "write_csv",
                        lambda path, rows: written.update(path=path, rows=list(rows),
                                                          calls=written.get("calls", 0) + 1))

    def run(status, *args):
        monkeypatch.setattr(C, "run_episode", _episode(status, roots))
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        return C.main(), written, roots
    return run


def test_a_calibration_session_writes_under_its_own_directory(phase, tmp_path, capsys):
    code, written, roots = phase("ok", "--phase", "calibration", "--until", "12")
    assert code == 0 and len(written["rows"]) == 12
    assert written["path"].name == "episodes-calibration.csv"
    assert written["calls"] == 13                 # after every episode, and at the end
    assert set(roots) == {tmp_path / "capture" / "calibration"}
    header = next((tmp_path / "outputs").glob("session-calibration-*.txt")).read_text()
    assert "plan: 360 episodes; LOSA-SNVA 60" in header and "NYCM-WASH 30" in header
    assert "seed stream: campaign:calibration:order" in header
    assert "this session stops after position 12" in capsys.readouterr().out


def test_an_evaluation_run_needs_its_counts(phase):
    with pytest.raises(SystemExit) as e:
        phase("ok", "--phase", "evaluation")
    assert e.value.code == 2


def test_an_evaluation_run_halts_with_a_command_that_keeps_its_counts(phase, capsys):
    code, written, _ = phase("aborted", "--phase", "evaluation", "--counts", "DNVR-KSCY=5,DNVR-SNVA=3")
    assert code == 3 and written["path"].name == "episodes-evaluation.csv"
    assert ("python src/campaign.py --phase evaluation --counts DNVR-KSCY=5,DNVR-SNVA=3 "
            "--start 4") in capsys.readouterr().out


def test_calibration_counts_cannot_be_changed(phase):
    with pytest.raises(SystemExit):
        phase("ok", "--phase", "calibration", "--counts", "DNVR-KSCY=5")


def test_a_rehearsal_at_a_failure_selection_b_lacks(monkeypatch, tmp_path):
    """DNVR-SNVA joined with Objective 1's campaign; two trials of it run
    outside both phases, into capture/DNVR-SNVA and outputs/episodes.csv."""
    written, roots = {}, []
    monkeypatch.setattr(C, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(C.P, "write_csv", lambda path, rows: written.update(path=path, rows=rows))
    monkeypatch.setattr(C, "run_episode", _episode("ok", roots))
    monkeypatch.setattr(sys, "argv", ["campaign.py", "--failure", "DNVR-SNVA", "--trials", "2"])
    assert C.main() == 0
    assert [(r["failure"], r["trial"]) for r in written["rows"]] == [("DNVR-SNVA", 0), ("DNVR-SNVA", 1)]
    assert written["path"].name == "episodes.csv" and roots == [tmp_path / "capture"] * 2



def test_the_hold_phase_passes_each_episode_its_delay(monkeypatch, tmp_path, capsys):
    """--phase hold: the held trials get eta, the controls 0, in one random
    order; a halt resumes with the same delay and controls."""
    written, seen = {}, []
    monkeypatch.setattr(C, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(C, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(C.P, "write_csv", lambda path, rows: written.update(path=path, rows=list(rows)))
    monkeypatch.setattr(C, "session_header", lambda *a, **k: tmp_path / "header.txt")
    monkeypatch.setattr(C, "cpu_bench_ms", lambda *a, **k: 10.0)

    def run(G, f, t, root=None, bench_base=None, eta_ms=None):
        seen.append((f, t, eta_ms))
        return {"failure": f, "trial": t, "node": "X", "iface": "eth0", "status": "ok",
                "events": 0, "included": 0, "unparsed": 0, "duration_s": 0.0,
                "clock_step_ms": "", "reason": ""}
    monkeypatch.setattr(C, "run_episode", run)
    monkeypatch.setattr(sys, "argv", ["campaign.py", "--phase", "hold", "--counts",
                                      "LOSA-SNVA=3,DNVR-KSCY=2", "--controls", "1"])
    assert C.main() == 0
    assert written["path"].name == "episodes-hold.csv"
    assert sorted(seen) == sorted([("LOSA-SNVA", t, 10.77 if t < 3 else 0.0) for t in range(4)]
                                  + [("DNVR-KSCY", t, 10.77 if t < 2 else 0.0) for t in range(3)])
    assert (C.resume_command(None, C.TRIALS, 5, "hold", "LOSA-SNVA=3", 10.77, 1)
            == "python src/campaign.py --phase hold --counts LOSA-SNVA=3 --eta 10.77 --controls 1 --start 5")


def test_the_hold_phase_runs_only_at_the_looping_failures(phase):
    with pytest.raises(SystemExit):
        phase("ok", "--phase", "hold", "--counts", "DNVR-SNVA=5")


def test_the_second_hold_phase_writes_apart_from_the_first(monkeypatch, tmp_path):
    written, roots = {}, []
    monkeypatch.setattr(C, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(C, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(C.P, "write_csv", lambda path, rows: written.update(path=path, rows=list(rows)))
    monkeypatch.setattr(C, "session_header", lambda *a, **k: tmp_path / "header.txt")
    monkeypatch.setattr(C, "cpu_bench_ms", lambda *a, **k: 10.0)

    def run(G, f, t, root=None, bench_base=None, eta_ms=None):
        roots.append(root)
        return {"failure": f, "trial": t, "node": "X", "iface": "eth0", "status": "ok",
                "events": 0, "included": 0, "unparsed": 0, "duration_s": 0.0,
                "clock_step_ms": "", "reason": "", "eta_ms": eta_ms}
    monkeypatch.setattr(C, "run_episode", run)
    monkeypatch.setattr(sys, "argv", ["campaign.py", "--phase", "hold2", "--counts",
                                      "LOSA-SNVA=2", "--controls", "1"])
    assert C.main() == 0
    assert written["path"].name == "episodes-hold2.csv"
    assert set(roots) == {tmp_path / "capture" / "hold2"}
    assert sorted(r["eta_ms"] for r in written["rows"]) == [0.0, 10.77, 10.77]


def test_the_wrap_phase_passes_the_wrap_and_runs_only_where_a_remote_pair_loops(monkeypatch, tmp_path, phase):
    written, seen = {}, []
    monkeypatch.setattr(C, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(C, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(C.P, "write_csv", lambda path, rows: written.update(path=path, rows=list(rows)))
    monkeypatch.setattr(C, "session_header", lambda *a, **k: tmp_path / "header.txt")
    monkeypatch.setattr(C, "cpu_bench_ms", lambda *a, **k: 10.0)

    def run(G, f, t, root=None, bench_base=None, eta_ms=None, wrap=False):
        seen.append((f, t, eta_ms, wrap, root))
        return {"failure": f, "trial": t, "node": "X", "iface": "eth0", "status": "ok",
                "events": 0, "included": 0, "unparsed": 0, "duration_s": 0.0,
                "clock_step_ms": "", "reason": "", "eta_ms": eta_ms}
    monkeypatch.setattr(C, "run_episode", run)
    monkeypatch.setattr(sys, "argv", ["campaign.py", "--phase", "wrap", "--counts",
                                      "DNVR-KSCY=2", "--controls", "1"])
    assert C.main() == 0
    assert written["path"].name == "episodes-wrap.csv"
    assert sorted((f, t, e, w) for f, t, e, w, _ in seen) == [
        ("DNVR-KSCY", 0, 10.77, True), ("DNVR-KSCY", 1, 10.77, True), ("DNVR-KSCY", 2, 0.0, True)]
    assert {r for *_, r in seen} == {tmp_path / "capture" / "wrap"}
    with pytest.raises(SystemExit):
        phase("ok", "--phase", "wrap", "--counts", "LOSA-SNVA=5")
