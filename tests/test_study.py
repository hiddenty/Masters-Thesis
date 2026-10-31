"""The main study's data root, its own orders, and its record."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import campaign as CA
import paths
import study as S

SRC = Path(__file__).resolve().parent.parent / "src"


def _paths_in_child(value):
    env = {**os.environ, "THESIS_DATA": value}
    code = "import paths; print(paths.STUDY, paths.OUT, paths.CAPTURE, paths.STREAM_PREFIX)"
    return subprocess.run([sys.executable, "-c", code], cwd=SRC, env=env,
                          capture_output=True, text=True)


def test_the_study_writes_under_study_and_the_pilot_stays_at_the_root():
    r = _paths_in_child("study")
    study, out, cap, prefix = r.stdout.split()
    assert study == "True" and prefix == "study:"
    assert Path(out) == paths.ROOT / "study" / "outputs"
    assert Path(cap) == paths.ROOT / "study" / "capture"
    assert not paths.STUDY and paths.OUT == paths.PILOT_OUT     # the tests run on the pilot


def test_an_unknown_data_set_is_refused():
    r = _paths_in_child("pilot2")
    assert r.returncode != 0 and "expected 'study'" in (r.stderr + r.stdout)


def test_is_pilot():
    assert paths.is_pilot(paths.PILOT_OUT) and paths.is_pilot(paths.PILOT_CAPTURE / "wrap")
    assert not paths.is_pilot(paths.ROOT / "study" / "outputs")


def test_the_campaign_refuses_a_phase_aimed_at_the_pilot(monkeypatch, capsys):
    monkeypatch.setattr(CA, "OUT", paths.PILOT_OUT)
    monkeypatch.setattr(sys, "argv", ["campaign.py", "--phase", "calibration", "--dry-run"])
    with pytest.raises(SystemExit) as e:
        CA.main()
    assert e.value.code == 2 and "THESIS_DATA=study" in capsys.readouterr().err


def test_the_study_draws_its_own_orders(monkeypatch):
    pilot = CA.phase_plan("calibration", dict(CA.CAL_TRIALS))
    monkeypatch.setattr(paths, "STREAM_PREFIX", "study:")
    assert CA.order_stream("calibration") == "study:campaign:calibration:order"
    mine = CA.phase_plan("calibration", dict(CA.CAL_TRIALS))
    assert sorted(mine) == sorted(pilot) and mine != pilot


def test_the_plan_matches_the_protocol(monkeypatch):
    monkeypatch.setattr(paths, "STREAM_PREFIX", "study:")
    sizes = {phase: len(S.plan_of(phase, counts, controls))
             for _, _, phase, counts, controls, _ in S.CAMPAIGNS}
    assert sizes == {"calibration": 360, "evaluation": 410, "locator": 90, "hold2r": 330, "wrap": 150}
    live = S.plan_of("hold2r", S.CAMPAIGNS[3][3], 30)
    assert sum(x.endswith("d") for x in live) == 210 and sum(x.endswith("c") for x in live) == 120
    wrap = S.plan_of("wrap", S.CAMPAIGNS[4][3], 50)
    assert sum(x.endswith("d") for x in wrap) == 100


def test_the_sessions_split_where_the_protocol_says():
    c = S.commands("evaluation", {"LOSA-SNVA": 80}, None, (205,), 410)
    assert c[0].endswith("--until 205 --bench-max 13.5") and "--start" not in c[0]
    assert "--start 206" in c[1] and "--until" not in c[1]
    w = S.commands("wrap", {"DNVR-KSCY": 100}, 50, (), 150)
    assert w == ["python src/campaign.py --phase wrap --counts DNVR-KSCY=100 --controls 50 "
                 "--eta <eta> --bench-max 13.5"]


def test_the_record_is_written_only_for_the_study(capsys):
    assert S.main(["--plan"]) == 2
    assert "THESIS_DATA=study" in capsys.readouterr().out


def test_a_study_session_runs_in_the_study_order_and_says_so(monkeypatch, tmp_path):
    """A calibration session as the study runs it, with a stubbed episode."""
    from test_campaign_guards import _episode
    monkeypatch.setattr(paths, "STREAM_PREFIX", "study:")
    monkeypatch.setattr(paths, "STUDY", True)
    monkeypatch.setattr(CA, "CAPTURE", tmp_path / "study" / "capture")
    monkeypatch.setattr(CA, "OUT", tmp_path / "study" / "outputs")
    written = {}
    monkeypatch.setattr(CA.P, "write_csv", lambda path, rows: written.update(path=path, rows=list(rows)))
    monkeypatch.setattr(CA, "run_episode", _episode("ok"))
    monkeypatch.setattr(sys, "argv", ["campaign.py", "--phase", "calibration", "--until", "10"])
    assert CA.main() == 0
    ran = [f"{r['failure']}#{r['trial']}" for r in written["rows"]]
    assert ran == S.plan_of("calibration", {}, None)[:10]
    header = next((tmp_path / "study" / "outputs").glob("session-calibration-*.txt")).read_text()
    assert "data: main study" in header and "seed stream: study:campaign:calibration:order" in header


def test_phase_sessions_finds_every_session_in_plan_order(tmp_path):
    import calibrate as C
    for name in ("episodes-evaluation.csv", "episodes-evaluation-from-206.csv",
                 "episodes-evaluation-from-031.csv", "episodes-evaluation2-from-5.csv"):
        (tmp_path / name).write_text("")
    got = C.phase_sessions("evaluation", tmp_path)
    assert [(s[0], s[1], s[2]) for s in got] == [
        (1, 1, "episodes-evaluation.csv"), (2, 31, "episodes-evaluation-from-031.csv"),
        (3, 206, "episodes-evaluation-from-206.csv")]
    assert all(s[3:] == ("evaluation_events.csv", "evaluation_events_segments.csv",
                         "evaluation_timers.csv") for s in got)
    assert C.load.__defaults__[1] is None and C.SESSIONS[1][2] == "episodes-calibration-from-181.csv"


def test_the_predictions_record_quotes_the_protocols_criteria():
    text = S.criteria_text()
    assert text.startswith("### Evaluation") and "### Comparison" not in text
    for c in ("E1.", "E5.", "L4.", "H1.", "H3.", "H5.", "W1.", "W5."):
        assert c in text
