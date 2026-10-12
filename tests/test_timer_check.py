"""src/timer_check.py: how late the VM's timers fire, from captures and live."""
from __future__ import annotations

import pytest

import probes as PR
import synthetic_episode as SE
import timer_check as TC
import topology as T
from test_episode_events import probe_file, write


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def test_each_expiry_is_paired_with_the_scheduling_before_it():
    """The 6b sequence of 11 October 2026 at KSCY: scheduled at adjacency
    loss for 99 ms, still unstable at expiry because of a later interface
    event, rescheduled for the 4 ms left, still unstable by a fraction of a
    millisecond, rescheduled "now" (no timer), refreshed. Two timers, the
    first 1.02 ms after its truncated delay and the second 0.06 ms."""
    sched = [(2_010, "Last generation was more than lsp_gen_interval ago. Scheduling for "
                     "execution in 99 ms due to the instability timer."),
             (6_240, "Regeneration is already pending, nothing todo. (Due in 0.095 seconds)"),
             (102_030, "Still unstable, postpone LSP L2 refresh"),
             (102_040, "Last generation was more than lsp_gen_interval ago. Scheduling for "
                       "execution in 4 ms due to the instability timer."),
             (106_100, "Still unstable, postpone LSP L2 refresh"),
             (106_110, "Last generation was more than lsp_gen_interval ago. Scheduling for "
                       "execution now."),
             (106_300, "LSP L2 refresh timer expired. Refreshing LSP...")]
    assert TC.isis_timer_lateness(sched) == [1_020, 60]


def test_a_tick_late_timer_reads_as_a_tick():
    sched = [(0, "Scheduling for execution in 99 ms due to the instability timer."),
             (99_000 + 15_625, "LSP L2 refresh timer expired. Refreshing LSP...")]
    assert TC.isis_timer_lateness(sched) == [15_625]


def test_send_gaps_show_a_late_wake_up_and_the_burst_after_it():
    """Probes due every 5 ms: the third leaves 21.1 ms after the second and
    the fourth, already due, 0.1 ms after that."""
    t0 = 1_000_000_000
    sends = [0, 5_000, 10_100, 31_200, 31_300, 36_000]
    text = (f"#!probe=LOSA-SNVA,A,FW->DPI,LOSA,SNVA,4 t0_ns={t0 * 1000} prober=icmp6 "
            f"interval_us=5000 count={len(sends)} id=7\n"
            + "".join(f"{k} {(t0 + s) * 1000} R fc00::1 {(t0 + s + 300) * 1000}\n"
                      for k, s in enumerate(sends))
            + "#!probe-end t_ns=1 sent=6 errors=0\n")
    gaps = TC.send_gaps(PR.parse(text), t0)
    assert [g for g, _, _ in gaps] == [5_000, 5_100, 21_100, 100, 4_700]
    assert {iv for _, iv, _ in gaps} == {5_000}
    assert TC.late_gaps(gaps) == [16_100]
    assert TC.late_gaps(gaps, near=True) == [16_100]
    assert TC.late_gaps([(g, iv, at + 600_000) for g, iv, at in gaps], near=True) == []


def test_sleep_lateness_with_a_clock_that_skips_one_tick():
    now = [0.0]
    steps = iter([0.00105] * 10 + [0.016625] + [0.00105] * 10)

    def sleep(_):
        now[0] += next(steps)

    xs = TC.sleep_lateness(0.02, clock=lambda: now[0], sleep=sleep)
    late = [x for _, x in xs]
    assert len(late) == 11
    assert max(late) == pytest.approx(15.625)
    line = TC.phase_line("minimized", xs)
    assert "at 14-17.5 ms     1" in line and "over 2 ms     1" in line


def test_positions_of_a_resumed_log(tmp_path):
    log = tmp_path / "episodes-calibration-from-181.csv"
    log.write_text("#!spec_sha256=x\nfailure,trial,status,flags\n"
                   "LOSA-SNVA,34,ok,\nATLA-WASH,17,ok,stall\n")
    assert TC.positions(log) == {("LOSA-SNVA", 34): 181, ("ATLA-WASH", 17): 182}


def test_captures_reads_isisd_and_the_probers(G, tmp_path, capsys):
    """A synthetic LOSA-SNVA episode with an expiry logged for each
    endpoint's 99 ms timer: LOSA's 0.7 ms after it was due, SNVA's 0.1 ms."""
    k, f, want = SE.build(G, "LOSA-SNVA")
    s, t = "LOSA", "SNVA"
    for e, late in ((s, 700), (t, 100)):
        due = SE.T0 + want["det"][e] + 320 + 99_000
        f.append(SE.fline(e, due + late, "ISIS", "ISIS (1): LSP L2 refresh timer expired. "
                                                 "Refreshing LSP..."))
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(probe_file(G, "LOSA-SNVA"))
    e = TC.episode(G, stem)
    assert e["isis_us"] == [700, 100]
    assert e["gaps"] and not TC.late_gaps(e["gaps"])
    assert TC.captures([str(tmp_path / "LOSA-SNVA")], each=True) == 0
    out = capsys.readouterr().out
    assert "timer check, 1 episodes" in out
    assert "isisd late by 0.7 0.1 ms" in out
    assert "n=2 median 0.1" in out


def test_live_runs_each_phase_after_its_prompt(monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(TC, "sleep_lateness", lambda s: [(0.0, 0.05), (1.0, 0.1)])
    monkeypatch.setattr(TC.time, "sleep", lambda s: None)
    TC.live(1.0, ask=asked.append, phases=TC.PHASES[:2])
    out = capsys.readouterr().out
    assert len(asked) == 2 and "minimize" in asked[1]
    assert out.count("in front") == 2 and "all phases:" in out


def test_episodes_are_classed_by_what_fired_late():
    on_time = [(5_000, 5_000, 0)] * 100
    coarse = [(5_000, 5_000, 0)] * 90 + [(20_600, 5_000, 0)] * 10
    assert TC.classify({"isis_us": [100, 900], "gaps": on_time}) == "."
    assert TC.classify({"isis_us": [100, 7_300], "gaps": on_time}) == "i"
    assert TC.classify({"isis_us": [100], "gaps": coarse}) == "p"
    assert TC.classify({"isis_us": [8_600], "gaps": coarse}) == "x"
    assert TC.classify({"isis_us": [], "gaps": []}) == "?"
    row = TC.csv_row({"pos": 74, "failure": "DNVR-SNVA", "trial": "014",
                      "isis_us": [3_300, 600], "gaps": coarse})
    assert row["isis_late_max_ms"] == "3.300" and row["probe_gaps_late"] == 10
    assert row["class"] == "x" and row["probe_excess_max_near_ms"] == "15.600"


def test_the_classes_are_laid_out_by_position():
    rows = [{"pos": k, "isis_us": [100 if k < 4 else 9_000], "gaps": []} for k in (1, 2, 3, 5)]
    out = TC.by_position(rows, width=3)
    assert out[1].endswith("...") and out[2].endswith(" i")


def test_the_quick_check_gives_a_verdict(monkeypatch, capsys):
    monkeypatch.setattr(TC, "sleep_lateness", lambda s: [(i / 1000, 0.1) for i in range(1000)])
    assert TC.quick(1.0) == 0
    assert "PRECISE: 0.0% of 1 ms sleeps" in capsys.readouterr().out
    monkeypatch.setattr(TC, "sleep_lateness",
                        lambda s: [(i / 1000, 15.0 if i % 2 else 0.1) for i in range(1000)])
    assert TC.quick(1.0) == 1
    assert "COARSE: 50.0%" in capsys.readouterr().out


def test_conditions_measure_idle_and_with_a_busy_vcpu(monkeypatch, capsys):
    seen = []

    def fake(seconds):
        seen.append(seconds)
        return [(0.0, 15.0), (1.0, 0.1)] if len(seen) == 1 else [(0.0, 0.1), (1.0, 0.1)]
    monkeypatch.setattr(TC, "sleep_lateness", fake)
    monkeypatch.setattr(TC.time, "sleep", lambda s: None)
    assert TC.conditions(0.1) == 0
    out = capsys.readouterr().out
    assert "idle: COARSE: 50.0%" in out and "one busy: PRECISE: 0.0%" in out
