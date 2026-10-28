"""Tests for src/section44.py: the comparison with existing algorithms."""

import pytest

import calibrate as C
import race as RC
import section44 as S


def test_the_plrs_wait_per_timer():
    assert S.per_plr("LOSA-SNVA", "combined") == 1 and S.per_plr("DNVR-KSCY", "chained") == 2
    assert S.per_plr("DNVR-KSCY", "ofib") == 2 and S.per_plr("CHIN-IPLS", "ofib") == 4


def test_headers_and_shared_values():
    assert S.headers("DNVR-KSCY", "combined") == "1 segment at the upstream router"
    assert S.headers("LOSA-SNVA", "combined") == "none beyond the repair's"
    assert S.headers("DNVR-KSCY", "sr").startswith("up to 3 segments at 4 routers")
    assert S.shared("DNVR-KSCY", "ofib") == "MAX_FIB and H, network-wide"
    assert S.shared("DNVR-KSCY", "combined") == "none"


def test_the_replay_matches_step_3s_equal_cost_table():
    cal = C.subsets(C.load())["kept"]
    ev = C.subsets(__import__("evaluate").load())["kept"]
    eps = cal + ev
    assert S.replay_cell(eps, "DNVR-KSCY", "none", 0)["mean_ms"] == pytest.approx(1.872, abs=1e-3)
    assert S.replay_cell(eps, "DNVR-KSCY", "combined", 2.0)["mean_ms"] == pytest.approx(0.297, abs=1e-3)
    assert S.replay_cell(eps, "DNVR-KSCY", "chained", 1.0)["mean_ms"] == pytest.approx(0.842, abs=1e-3)


def test_the_vendor_default_removes_the_local_loop_and_leaves_the_remote_race():
    cal = C.subsets(C.load())["kept"]
    for f in S.LOCAL_ONLY:
        assert S.replay_cell(cal, f, "rfc8333", S.VENDOR_DEFAULT_MS)["looping"] == 0
    assert S.replay_cell(cal, "DNVR-KSCY", "rfc8333", S.VENDOR_DEFAULT_MS)["looping"] > 0


def test_live_local_counts():
    lv = {(x["run"], x["arm"]): (x["local_looped"], x["n"]) for x in S.live_local()}
    assert lv[("run 1", "held")] == (0, 175) and lv[("run 1", "control")] == (43, 59)
    assert lv[("run 2r", "held")] == (0, 59) and lv[("run 2r", "control")] == (23, 29)


def test_the_report_has_every_part():
    text, rows = S.report()
    for part in ("A. Local loops only", "vendor default", "RFC 8333's own rule", "B. Local and remote",
                 "standard settings", "costs at the race's timer", "C. Equal cost"):
        assert part in text
