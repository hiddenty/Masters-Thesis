"""Tests for src/section42.py: the checks of Section 4.2, on the committed
campaign outputs (calibration and evaluation, kept episodes)."""

import numpy as np
import pytest

import calibrate as C
import evaluate as E
import race as RC
import section42 as S


@pytest.fixture(scope="module")
def sets():
    return {"calibration": C.subsets(C.load())["kept"], "evaluation": C.subsets(E.load())["kept"]}


def test_wilson_interval():
    lo, hi = S.wilson(43, 60)
    assert (round(lo, 3), round(hi, 3)) == (0.592, 0.815)
    assert S.wilson(0, 0) != S.wilson(0, 0)          # nan


def test_the_timer_is_the_local_rule_and_rounds_up_to_11_ms():
    t = S.timer(0.3761319717050847, 0.43493356607038236)
    assert t["eta_ms"] == pytest.approx(10.773, abs=1e-3)
    assert t["local_ms"] >= t["remote_ms"]           # Corollary 3.1
    assert t["configured_ms"] == 11


def test_the_rates_reproduce_the_calibration(sets):
    r = S.rates(sets["calibration"], boot=5)
    assert r["params"]["mu"] == pytest.approx(0.43493, abs=1e-4)
    assert r["params"]["kappa_node"] == pytest.approx(0.37613, abs=1e-4)
    assert 100 < r["lag_mean"] < 115 and r["lag_n"] == 236
    lo, hi = r["ci"]["eta"]
    assert lo <= r["timer"]["eta_ms"] * 1.2 and hi >= r["timer"]["eta_ms"] * 0.8


def test_the_drop_is_the_plrs_installation_after_its_own_detection(sets):
    d = S.drop(sets["evaluation"], "CHIN-IPLS")
    assert d["plr"] == "IPLS" and d["n"] == 78
    assert 110 < np.mean(d["drop"]) < 130
    assert all(lost >= dr for lost, dr in zip(d["lost"], d["drop"]))


def test_the_loop_counts_are_step_3s(sets):
    rows = S.loop_rows(sets, 0.3761, 0.4349, np.random.default_rng(1))
    got = {(r["failure"], r["kind"], r["set"]): (r["looped"], r["n"]) for r in rows}
    assert got[("LOSA-SNVA", "local", "evaluation")] == (56, 85)
    assert got[("IPLS-KSCY", "local", "evaluation")] == (72, 89)
    assert got[("DNVR-KSCY", "remote", "calibration")] == (35, 59)
    for r in rows:
        assert r["len_model"] == pytest.approx(r["x_model"] / r["p_model"])
        assert r["p_model"] in (pytest.approx(RC.p_local(0.3761)), pytest.approx(RC.p_remote(0.3761)))


def test_every_loop_is_on_a_pair_of_table_3_4(sets):
    for name, c in S.cycles(sets).items():
        assert c["off"] == 0
        assert {kind for (_, _, kind) in c["on"]} == {"local", "remote"}
        assert all(x["with_loop"] == 0 for x in c["none"])


def test_the_report_has_every_part():
    text, rows = S.report(boot=3)
    for part in ("R. The rates", "P1. Reconvergence", "P2. The locator", "P3. Where",
                 "D. The drop", "L1.", "L2.", "L3.", "L4.", "L5."):
        assert part in text
    assert {r["part"] for r in rows} >= {"R", "P1", "D", "L"}


def test_lemma_3_1_holds_on_the_measured_episodes(sets):
    for eps in sets.values():
        lc = S.lemma_check(eps)
        assert lc["n"] > 200 and lc["within_1us"] == lc["n"]
