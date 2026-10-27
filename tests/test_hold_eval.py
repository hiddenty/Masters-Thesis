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


# --- the remote pair's wrap (--session wrap) -------------------------------

def _fake_wrap_session(tmp_path, lag_ms=0.5):
    for src, dst in (("evaluation_events.csv", "wrap_events.csv"),
                     ("evaluation_events_segments.csv", "wrap_events_segments.csv"),
                     ("evaluation_timers.csv", "wrap_timers.csv")):
        shutil.copy(C.OUT / src, tmp_path / dst)
    _, rows = P.read_csv(C.OUT / "episodes-evaluation.csv")
    eps = {(e.failure, e.trial): e for e in E.load()}
    out = []
    for r in rows:
        e, f = eps[(r["failure"], int(r["trial"]))], r["failure"]
        r = dict(r, eta_ms=0.0, hold_add_us="", hold_new_us="", hold_del_us="",
                 wrap_new_us="", wrap_wrap_us="", wrap_del_us="")
        if f in H.WRAPS and int(r["trial"]) % 2 == 0 and e.rows:
            plr, dst = H.TARGETS[f]
            u = H.WRAPS[f][0]
            t0p, thp = int(e.rows[plr]["t0_epoch_us"]), int(e.rows[plr][f"install_{dst}_us"])
            t0u, thu = int(e.rows[u]["t0_epoch_us"]), int(e.rows[u][f"install_{dst}_us"])
            r.update(eta_ms=H.ETA_MS, hold_add_us=t0p + 500, hold_new_us=t0p + thp,
                     hold_del_us=t0p + thp + int((H.ETA_MS + 0.3) * 1000),
                     wrap_new_us=t0u + thu, wrap_wrap_us=t0u + thu + int(lag_ms * 1000),
                     wrap_del_us=t0u + thu + int((H.ETA_MS + 0.3) * 1000))
        out.append(r)
    P.write_csv(tmp_path / "episodes-wrap.csv", out, list(out[0]))
    return tmp_path


def _wrap_rows(path):
    eps, log = HE.load(path, "wrap")
    return [x for e in eps if e.failure in H.WRAPS and e.rows
            and (x := HE.wrap_episode(e, log[(e.failure, e.trial)])) is not None]


def test_the_wrap_removes_the_remote_loop_and_keeps_the_local_one_removed(tmp_path):
    rows = _wrap_rows(_fake_wrap_session(tmp_path))
    held, ctrl = [x for x in rows if x["eta_ms"] > 0], [x for x in rows if x["eta_ms"] == 0]
    assert held and ctrl and all(x["valid"] for x in held)
    assert max(x["any"] for x in held) == 0
    assert any(x["remote"] > 0 for x in ctrl)
    # a control is the replay without mitigation
    import race as RC
    for x in ctrl:
        assert x["any"] == pytest.approx(x["local"] + x["remote"])


def test_a_late_wrap_keeps_the_upstream_router_on_its_old_next_hop(tmp_path):
    """Until the wrap goes in, SNVA's copy of its old route sends back to
    DNVR, so a wrap later than the PLR's hold opens the local loop."""
    rows = _wrap_rows(_fake_wrap_session(tmp_path, lag_ms=40))
    held = [x for x in rows if x["eta_ms"] > 0]
    assert any(x["local"] > 0 for x in held) and max(x["remote"] for x in held) == 0
    assert not any(x["valid"] for x in held)


def test_the_wrap_report_states_each_criterion(tmp_path):
    text, rows = HE.report_wrap(_fake_wrap_session(tmp_path))
    for k in ("W1", "W2", "W3", "W4"):
        assert k in text
    assert "W1: remote loops 0 of" in text and {r["arm"] for r in rows} == {"delayed", "control"}


# --- the second run's repeat (hold2r, added 2026-10-27) -----------------------

def test_the_repeat_is_the_second_runs_plan_on_a_vm_no_slower_than_the_limit():
    text = HE.record2r_text()
    assert ("python src/campaign.py --phase hold2r --counts LOSA-SNVA=20,IPLS-KSCY=20,CHIN-IPLS=20 "
            "--controls 10 --bench-max 13.5") in text
    for c in ("A'.", "B.", "C.", "would-be loop"):
        assert c in text
    assert HE.BENCH_MAX_MS < 15.49 and HE.BENCH_MAX_MS > 11.59


def _as_repeat(tmp_path, bench="11.2"):
    for src, dst in (("episodes-hold2.csv", "episodes-hold2r.csv"),
                     ("hold2_events.csv", "hold2r_events.csv"),
                     ("hold2_events_segments.csv", "hold2r_events_segments.csv"),
                     ("hold2_timers.csv", "hold2r_timers.csv")):
        shutil.copy(C.OUT / src, tmp_path / dst)
    (tmp_path / "session-hold2r-20261028T100000Z.txt").write_text(
        f"# header\ncpu benchmark at start: {bench} ms (episodes over 1.5 times this are flagged slow)\n")
    return tmp_path


def test_criterion_a_counts_would_be_loops_as_the_second_run_was_read(tmp_path):
    """On the second run's own episodes: 1 of 28 would-be loops with a probe in
    them caught one when held, 7 of 10 in the controls (claude/o3-live-run.md)."""
    text, _ = HE.report(_as_repeat(tmp_path), "hold2r")
    assert "A', held (44 episodes): would-be loops 34, a probe sent into 28, one caught 1" in text
    assert "A', control (24 episodes): would-be loops 14, a probe sent into 10, one caught 7 -> met" in text
    assert "B: criteria 1, 2 and 5 -> not met" in text          # none of its held episodes ran to time
    assert "C: session benchmark 11.2 ms (limit 13.5) -> met" in text


def test_a_slow_session_fails_criterion_c(tmp_path):
    text, _ = HE.report(_as_repeat(tmp_path, "15.49"), "hold2r")
    assert "C: session benchmark 15.49 ms (limit 13.5) -> not met" in text
    assert HE.session_benchmarks(tmp_path, "hold2r") == [15.49]
