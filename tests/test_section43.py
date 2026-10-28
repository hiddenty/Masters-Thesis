"""Tests for src/section43.py: the mitigation's numbers for Section 4.3."""

import math

import pytest

import calibrate as C
import race as RC
import section43 as S

K, MU = 0.3761319717050847, 0.43493356607038236


def test_with_no_shift_the_race_is_whole_and_eq_3_13_is_p_loc():
    m = S.model_left(K, MU, 0.0)
    assert m["local_share"] == pytest.approx(1.0) and m["dnvr_combined_share"] == pytest.approx(1.0)
    assert S.p_loop_after(K, MU, 0.0) == pytest.approx(RC.p_local(K))


def test_at_the_timer_one_percent_is_left_and_the_delay_alone_keeps_the_remote_race():
    eta = RC.timer_rule("local", K, MU)
    m = S.model_left(K, MU, eta)
    assert m["bound_share"] == pytest.approx(0.01)
    assert m["local_share"] <= 0.01 and m["remote_share"] <= 0.01
    rem = RC.remote(K) / (RC.local(K) + RC.remote(K))
    assert m["dnvr_rfc8333_share"] > rem             # Eq. 3.14: never below the remote race


def test_the_timers_come_from_section42():
    eta, lo, hi = S.eta_interval()
    assert lo < eta < hi and eta == pytest.approx(10.77, abs=0.01)
    labels = [label for label, _ in S.timers(K, MU)]
    assert "eta" in labels and "11 (1 ms resolution)" in labels


def test_the_longest_calibration_gap_is_ipls_kscys():
    cal = C.subsets(C.load())["kept"]
    g = S.gaps(cal, "IPLS-KSCY")["KSCY->HSTN (local)"]
    assert max(g) == pytest.approx(11.93, abs=0.01)


def test_the_replay_at_no_shift_is_the_whole_loop_time():
    ev = C.subsets(__import__("evaluate").load())["kept"]
    r = S.replay_share(ev, S.LOCAL_ONLY, "rfc8333", 0.0)
    assert r["share"] == pytest.approx(1.0) and r["looping"] == 185 and r["n"] == 252
    assert S.replay_share(ev, S.LOCAL_ONLY, "rfc8333", 10.77)["looping"] == 0


def test_the_report_has_every_part():
    text, rows = S.report()
    for part in ("T. The timer", "G. The gap", "Local races pooled", "R1.", "R2.", "L. The live runs",
                 "run 2r (hold2r)", "run 3 (wrap)"):
        assert part in text
