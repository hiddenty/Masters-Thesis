"""
Objective 3 Phase 3 acceptance tests.

The campaign itself needs the lab, but its planning logic does not, and an
error there would bias all 180 episodes identically and invisibly.
"""

import pytest

import campaign as C
import instrument as I
import testbed as TB
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


# --- Step 26-27: the plan --------------------------------------------------

def test_plan_is_the_amended_campaign():
    plan = C.episode_plan()
    assert len(plan) == 6 * 30 == 180
    assert {f for f, _ in plan} == set(I.SIX)


def test_every_location_gets_the_same_trial_count():
    counts = {}
    for f, _ in C.episode_plan():
        counts[f] = counts.get(f, 0) + 1
    assert set(counts.values()) == {30}


def test_trials_are_distinct_within_a_location():
    seen = {}
    for f, t in C.episode_plan():
        seen.setdefault(f, []).append(t)
    for f, ts in seen.items():
        assert sorted(ts) == list(range(30)), f


def test_order_is_randomised_not_grouped():
    """Thirty consecutive trials of one link would confound drift over the
    campaign with failure location."""
    plan = C.episode_plan()
    runs = 1
    for a, b in zip(plan, plan[1:]):
        if a[0] != b[0]:
            runs += 1
    assert runs > 100, "episodes appear grouped by location"


def test_order_is_reproducible_from_the_seed():
    assert C.episode_plan() == C.episode_plan()


def test_order_differs_from_the_unshuffled_plan():
    naive = [(f, t) for f in I.SIX for t in range(30)]
    assert C.episode_plan() != naive


# --- Step 25: the injection ------------------------------------------------

def test_link_interface_resolves_to_a_real_adjacency(G):
    for f in I.SIX:
        node, iface, peer = C.link_interface(G, f)
        assert {node, peer} == set(f.split("-"))
        assert G.has_edge(node, peer)


def test_interface_matches_the_generated_config(G):
    """The interface downed must be the one the generator attached to that
    peer, or the campaign fails the wrong link."""
    for f in I.SIX:
        node, iface, peer = C.link_interface(G, f)
        assert TB.interface_map(G)[node][iface] == peer


def test_every_failure_location_is_addressable(G):
    """Not only the six: the amendment could be revised upward."""
    for a, b in TB.links(G):
        node, iface, peer = C.link_interface(G, f"{a}-{b}")
        assert TB.interface_map(G)[node][iface] == peer


# --- Step 28: the capture --------------------------------------------------

def test_capture_parses_node_tagged_lines(G):
    lb = sorted(I.loopback_set(G))
    text = (f"ATLA\t[2026-09-03T10:15:32.100000] {lb[0]} via fe80::1 "
            f"dev eth1 proto isis\n"
            f"CHIN\t[2026-09-03T10:15:32.200000] {lb[1]} via fe80::2 "
            f"dev eth2 proto isis\n")
    ev = C.parse_capture(G, text)
    assert [e["node"] for e in ev] == ["ATLA", "CHIN"]
    assert all(e["included"] for e in ev)


def test_capture_marks_excluded_events(G):
    text = ("ATLA\t[2026-09-03T10:15:32.1] fc00:bbbb:0::/64 dev eth1 "
            "proto kernel\n")
    ev = C.parse_capture(G, text)
    assert len(ev) == 1 and not ev[0]["included"]


def test_capture_surfaces_unparsed_lines(G):
    """A format mismatch must appear in the episode record, not vanish."""
    ev = C.parse_capture(G, "ATLA\tunexpected iproute2 output\n")
    assert len(ev) == 1 and ev[0]["ok"] is False


def test_multipath_next_hops_are_not_counted_as_unparsed(G, monkeypatch, tmp_path):
    """The second pilot's LOSA-SNVA episodes each reported "2 unparsed
    monitor lines": NYCM's two next hops for the failed link's subnet."""
    text = ("NYCM\t[2026-10-11T08:58:01.100000] Deleted fc00:bbbb:b::/64 proto isis metric 20 pref medium\n"
            "NYCM\t\tnexthop via fe80::a8c1:abff:fe27:cbc0 dev eth13 weight 1 \n"
            "NYCM\t\tnexthop via fe80::a8c1:abff:fe18:aadb dev eth5 weight 1 \n"
            "ATLA\tunexpected iproute2 output\n")
    ev = C.parse_capture(G, text)
    assert sum(1 for e in ev if not e["ok"] and not e.get("continuation")) == 1
    assert sum(1 for e in ev if e.get("continuation")) == 2


def test_the_monitors_scheduling_is_recorded(G):
    text = "".join(f"{v}\t#!monitor sched={'fifo50' if v != 'WASH' else 'nice-20'}\n"
                   for v in ("ATLA", "CHIN", "WASH"))
    ev = C.parse_capture(G, text)
    assert sum(1 for e in ev if not e["ok"] and not e.get("continuation")) == 0
    assert C.monitor_modes(ev) == "fifo50 x2, nice-20 x1"


def test_the_vms_cpu_shares_over_an_episode():
    a = C.cpu_times("cpu  1000 0 500 8000 500 0 0 0 0 0\ncpu0 1 2 3\n")
    b = C.cpu_times("cpu  1600 0 800 8400 600 0 0 100 0 0\n")
    assert a == (10_000, 8_500, 0) and b == (11_500, 9_000, 100)
    assert C.cpu_shares(a, b) == (66.7, 6.7)
    assert C.cpu_shares(a, None) == ("", "") and C.cpu_shares(b, a) == ("", "")
    assert C.cpu_times("garbage") is None


def test_capture_ignores_lines_without_a_node_tag(G):
    assert C.parse_capture(G, "no tab here\n") == []


# --- timing ----------------------------------------------------------------

def test_probe_run_outlasts_the_capture_window():
    """Probes must still be running when convergence completes, or the loop
    detector goes silent before the loops do."""
    probe_seconds = C.PROBE_COUNT * I.PROBE_INTERVAL_MS / 1000
    assert probe_seconds >= C.CONVERGE_S


def test_settle_exceeds_the_capture_window():
    """The network must reconverge after restore before the next pre-check."""
    assert C.SETTLE_S > 0 and C.SETTLE_S >= C.CONVERGE_S


# --- router logs (added 2026-10-11) --------------------------------------------

def test_the_link_is_restored_even_if_log_collection_fails(G, monkeypatch, tmp_path):
    """A failure while copying the logs must not leave the link down for the
    next episode."""
    import contextlib
    calls = []
    monkeypatch.setattr(C, "CAPTURE", tmp_path)
    monkeypatch.setattr(C, "pre_check", lambda G: [])
    monkeypatch.setattr(C.RL, "marks", lambda G: {})
    monkeypatch.setattr(C, "start_probes", lambda G, f: [])
    monkeypatch.setattr(C, "collect_probes", lambda procs: "")
    monkeypatch.setattr(C, "Monitors", lambda G, log: contextlib.nullcontext())
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    monkeypatch.setattr(C, "set_link", lambda node, iface, up: calls.append(up))

    def broken(G, marks, path):
        raise RuntimeError("docker exec failed")
    monkeypatch.setattr(C.RL, "collect", broken)
    (tmp_path / "LOSA-SNVA").mkdir()
    with pytest.raises(RuntimeError):
        C.run_episode(G, "LOSA-SNVA", 0)
    assert calls == [False, True]


def test_an_episode_records_its_router_log(G, monkeypatch, tmp_path):
    import contextlib
    monkeypatch.setattr(C, "CAPTURE", tmp_path)
    monkeypatch.setattr(C, "pre_check", lambda G: [])
    monkeypatch.setattr(C.RL, "marks", lambda G: {"LOSA": {"from": 5, "tz": "+0000"}})
    monkeypatch.setattr(C, "start_probes", lambda G, f: [])
    monkeypatch.setattr(C, "collect_probes", lambda procs: "")
    monkeypatch.setattr(C, "Monitors", lambda G, log: contextlib.nullcontext())
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    monkeypatch.setattr(C, "set_link", lambda node, iface, up: None)
    seen = {}

    def collect(G, marks, path):
        seen.update(marks=marks, path=path)
        return {"lines": 42, "per_router": {}, "problems": ["HSTN: log not read"]}
    monkeypatch.setattr(C.RL, "collect", collect)
    (tmp_path / "LOSA-SNVA").mkdir()
    (tmp_path / "LOSA-SNVA" / "000.log").write_text("")
    rec = C.run_episode(G, "LOSA-SNVA", 0)
    assert seen["path"] == tmp_path / "LOSA-SNVA" / "000.frr"
    assert seen["marks"]["LOSA"]["from"] == 5
    assert (rec["log_lines"], rec["log_problems"]) == (42, "HSTN: log not read")


# --- instruments up before the failure (added 2026-10-12) ---------------------

def child(code: str):
    import subprocess
    import sys
    return subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def test_the_first_line_is_read_without_losing_the_rest():
    import time
    p = child("import sys; print('#!monitor sched=fifo50', flush=True); print('rest')")
    assert C.first_line(p, time.monotonic() + 10) == "#!monitor sched=fifo50\n"
    out, _ = p.communicate(timeout=10)
    assert out == "rest\n"


def test_a_child_that_prints_nothing_in_time_is_not_ready():
    import time
    p = child("import time; time.sleep(2); print('late')")
    assert C.first_line(p, time.monotonic() + 0.2) == ""
    p.kill()
    p.communicate()


class FakeMonitors:
    def __init__(self, not_ready):
        self.not_ready = not_ready

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def stub_episode(monkeypatch, tmp_path, not_ready=(), late_probes=()):
    calls = {"link": [], "probes": 0}
    monkeypatch.setattr(C, "CAPTURE", tmp_path)
    monkeypatch.setattr(C, "pre_check", lambda G: [])
    monkeypatch.setattr(C.RL, "marks", lambda G: {})
    monkeypatch.setattr(C.RL, "collect", lambda G, marks, path: {"lines": 0, "problems": []})
    monkeypatch.setattr(C, "Monitors", lambda G, log: FakeMonitors(list(not_ready)))
    monkeypatch.setattr(C, "start_probes",
                        lambda G, f: calls.__setitem__("probes", calls["probes"] + 1) or ["p"])
    monkeypatch.setattr(C, "probes_not_ready", lambda procs, deadline: list(late_probes))
    monkeypatch.setattr(C, "collect_probes", lambda procs: "")
    monkeypatch.setattr(C, "cpu_bench_ms", lambda: 9.0)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    monkeypatch.setattr(C, "set_link", lambda node, iface, up: calls["link"].append(up))
    (tmp_path / "DNVR-SNVA").mkdir()
    (tmp_path / "DNVR-SNVA" / "000.log").write_text("")
    return calls


def test_an_episode_aborts_when_a_monitor_is_not_up(G, monkeypatch, tmp_path):
    """DNVR-SNVA 000 of the rehearsal on 12 October 2026: DNVR's monitor
    missed the failure. Now the link is not touched until every monitor
    has printed its first line."""
    calls = stub_episode(monkeypatch, tmp_path, not_ready=["DNVR"])
    rec = C.run_episode(G, "DNVR-SNVA", 0)
    assert rec["status"] == "aborted" and "monitor not up" in rec["reason"] and "DNVR" in rec["reason"]
    assert calls == {"link": [True], "probes": 0}


def test_an_episode_aborts_when_a_prober_is_not_up(G, monkeypatch, tmp_path):
    calls = stub_episode(monkeypatch, tmp_path, late_probes=["clab-abilene-srv6-snva"])
    rec = C.run_episode(G, "DNVR-SNVA", 0)
    assert rec["status"] == "aborted" and "prober not up" in rec["reason"]
    assert calls == {"link": [True], "probes": 1}


def test_an_episode_with_its_instruments_up_fails_the_link_and_benchmarks(G, monkeypatch, tmp_path):
    calls = stub_episode(monkeypatch, tmp_path)
    monkeypatch.setattr(C, "pre_check", lambda G: [])
    rec = C.run_episode(G, "DNVR-SNVA", 0, bench_base=5.0)
    assert calls["link"] == [False, True] and rec["bench_ms"] == 9.0
    assert rec["stall_ms"] != "" and rec["stalls_over_2ms"] != "" and rec["stall_sleeps"] != ""
    assert "slow" in rec["flags"].split(";")


def test_the_stall_watch_measures_the_longest_wait():
    """Waits of 1.1, 1.1, 13.0 and 1.1 ms for a 1 ms sleep: the longest
    is 12 ms over."""
    times = iter([0.0, 0.0011, 0.0022, 0.0152, 0.0163])
    w = C.StallWatch(clock=lambda: next(times))
    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) == 4:
            w._stop.set()
    w.sleep = sleep
    w._run()
    assert round(w.max_late_ms, 1) == 12.0 and w.over_2ms == 1 and w.sleeps == 4


def test_the_stall_watch_runs_beside_the_episode():
    import time
    with C.StallWatch() as w:
        time.sleep(0.05)
    assert 0 <= w.max_late_ms < 1000 and not w._thread.is_alive()


def test_a_long_stall_flags_the_episode():
    """Since 12 October 2026 one wait flags an episode only past 20 ms; the
    gate trials of that day reached 15.5-16.1 ms on the host's tick, which
    the timer flag catches instead."""
    rec = {"status": "ok", "monitor": "fifo50 x11", "stall_ms": 16.1}
    assert C.episode_flags(rec, "", 11) == ""
    assert C.episode_flags(dict(rec, stall_ms=25.0), "", 11) == "stall"


def test_late_wake_ups_flag_the_timers():
    """The gate of 12 October 2026 (17:15): 462 of some 800 sleeps late. A
    VM whose timers fire on time has a few in some 6,500."""
    rec = {"status": "ok", "monitor": "fifo50 x11", "stall_ms": 15.7,
           "stall_sleeps": 800, "stalls_over_2ms": 462}
    assert C.episode_flags(rec, "", 11) == "timer"
    assert C.episode_flags(dict(rec, stall_sleeps=6500, stalls_over_2ms=20), "", 11) == ""
    assert C.episode_flags(dict(rec, stall_sleeps="", stalls_over_2ms=""), "", 11) == ""


def test_three_timer_flags_in_a_row_halt_the_session():
    ok, timer = {"flags": ""}, {"flags": "slow;timer"}
    assert not C.timer_halt([timer, timer])
    assert not C.timer_halt([timer, ok, timer, timer])
    assert C.timer_halt([ok, timer, timer, timer])


def test_the_slow_flag_is_relative_to_the_session():
    rec = {"status": "ok", "monitor": "fifo50 x11", "bench_ms": 14.0}
    assert C.episode_flags(rec, "", 11, bench_base=10.0) == ""
    assert C.episode_flags(dict(rec, bench_ms=15.1), "", 11, bench_base=10.0) == "slow"
    assert C.episode_flags(dict(rec, bench_ms=99.0), "", 11) == ""

