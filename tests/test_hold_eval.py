"""The live run's analysis (src/hold_eval.py), on the evaluation's episodes
dressed as a hold session: even trials held for 11 ms, odd ones controls."""

import shutil

import pytest

import calibrate as C
import evaluate as E
import hold as H
import hold_eval as HE
import provenance as P


def _fake_session(tmp_path, late_ms=0.3):
    for src, dst in (("evaluation_events.csv", "hold_events.csv"),
                     ("evaluation_events_segments.csv", "hold_events_segments.csv"),
                     ("evaluation_timers.csv", "hold_timers.csv")):
        shutil.copy(C.OUT / src, tmp_path / dst)
    _, rows = P.read_csv(C.OUT / "episodes-evaluation.csv")
    eps = {(e.failure, e.trial): e for e in E.load()}
    out = []
    for r in rows:
        e, f = eps[(r["failure"], int(r["trial"]))], r["failure"]
        r = dict(r, eta_ms=0.0, hold_add_us="", hold_new_us="", hold_del_us="")
        if f in H.TARGETS and int(r["trial"]) % 2 == 0 and e.rows:
            plr, dst = H.TARGETS[f]
            row = e.rows[plr]
            t0, th = int(row["t0_epoch_us"]), int(row[f"install_{dst}_us"])
            r.update(eta_ms=H.ETA_MS, hold_add_us=t0 + 500, hold_new_us=t0 + th,
                     hold_del_us=t0 + th + int((H.ETA_MS + late_ms) * 1000))
        out.append(r)
    P.write_csv(tmp_path / "episodes-hold.csv", out, list(out[0]))
    return tmp_path


def test_a_held_episode_switches_when_the_rule_comes_out(tmp_path):
    eps, log = HE.load(_fake_session(tmp_path))
    held = [x for e in eps if e.failure in H.TARGETS and e.rows
            and (x := HE.episode(e, log[(e.failure, e.trial)])) and x["eta_ms"] > 0]
    assert held and all(x["valid"] for x in held)
    assert all(x["hold_ms"] == pytest.approx(H.ETA_MS + 0.3, abs=0.002) for x in held)
    assert sum(x["local"] > 0 for x in held if x["failure"] != "DNVR-KSCY") == 0
    assert any(x["remote"] > 0 for x in held if x["failure"] == "DNVR-KSCY")


def test_a_late_rule_makes_the_episode_invalid(tmp_path):
    eps, log = HE.load(_fake_session(tmp_path, late_ms=HE.LATE_MAX_MS + 1))
    held = [x for e in eps if e.failure in H.TARGETS and e.rows
            and (x := HE.episode(e, log[(e.failure, e.trial)])) and x["eta_ms"] > 0]
    assert held and not any(x["valid"] for x in held)


def test_the_report_states_each_criterion(tmp_path):
    text, rows = HE.report(_fake_session(tmp_path))
    assert "criterion 1: 0 of" in text and "-> met" in text
    for k in range(1, 6):
        assert f"criterion {k}" in text
    assert {r["arm"] for r in rows} == {"held", "control"}


def test_upper_bound():
    assert HE.upper95(0, 60) == pytest.approx(1 - 0.05 ** (1 / 60))
    assert HE.upper95(0, 180) < 0.02
