"""Objective 2 recomputed on the two-set chain at the calibrated rates, and
Objective 3's hold designed on it."""

import math

import numpy as np
import pytest

import calibrate as C
import evaluate as E
import objective2_two_set as O2
import objective3_hold as O3
import two_set as TS

PAR = O2.calibrated()
K, MU = PAR["kappa_node"], PAR["mu"]


@pytest.mark.parametrize("failure", C.LOOPING)
def test_local_exposure_is_the_closed_form_at_every_looping_failure(failure):
    e = TS.exposure(TS.context(failure), "node", K)
    assert float(e["local"]) == pytest.approx(O2.local_closed_form(K), rel=1e-12)


@pytest.mark.parametrize("failure", C.LOOPING)
def test_the_local_loop_happens_when_the_plr_installs_first(failure):
    """P(theta_PLR < theta_N) = 1 - 1 / (2 (1 + kappa)) (Proposition 3, gamma = 0)."""
    p = O2.loop_probability(TS.context(failure), "node", K, "local")
    assert p == pytest.approx(1 - 1 / (2 * (1 + K)), rel=1e-12)


@pytest.mark.parametrize("failure", ["DNVR-KSCY", "LOSA-SNVA"])
def test_the_level_factorisation_adds_up(failure):
    ctx = TS.context(failure)
    lv = O2.levels(ctx, "node", K, "any")
    e = float(TS.exposure(ctx, "node", K)["any"])
    assert sum(x["E_LG"] for x in lv) == pytest.approx(e, rel=1e-12)
    assert sum(x["pi"] * x["E_G"] + x["cov"] for x in lv) == pytest.approx(e, rel=1e-12)
    assert all(x["mass"] == pytest.approx(1.0) for x in lv)   # one state per level


def test_no_chain_exposure_where_no_cycle_is_reachable():
    rows = [r for r in O2.exposure_table(PAR) if r["failure"] in ("DNVR-SNVA", "ATLA-WASH", "NYCM-WASH")]
    assert rows and all(r["E_any_ms"] == 0 and r["P_loop"] == 0 for r in rows)


@pytest.mark.parametrize("target", O3.TARGETS)
def test_the_design_hold_meets_its_target_and_matches_the_closed_form(target):
    d = O3.design_hold("LOSA-SNVA", "node", K, MU, target)
    assert d["eta_ms"] == pytest.approx(O3.closed_form_eta(K, target) / MU, rel=1e-6)
    left = TS.hold_closed_form(K, d["eta_mu"]) / TS.hold_closed_form(K, 0)
    assert left == pytest.approx(1 - target, rel=1e-6)
    assert O3.asymptotic_eta(K, target) == pytest.approx(O3.closed_form_eta(K, target), rel=1e-3)


def test_the_floor_at_dnvr_kscy_is_its_remote_exposure():
    ctx = TS.context("DNVR-KSCY")
    assert TS.floor(ctx, "node", K, 0.0, "any") == pytest.approx(
        float(TS.exposure(ctx, "node", K)["remote"]), rel=1e-9)


def test_the_replay_at_zero_hold_reproduces_the_measured_loop_time():
    eps = [e for e in C.subsets(E.load())["kept"] if e.failure == "LOSA-SNVA"]
    r = O3.replay(eps, (0.0, 4.0))
    obs = np.mean([e.exposure()["any"] for e in eps])
    assert r[0]["any_ms"] == pytest.approx(obs, rel=0.1)
    assert r[1]["any_ms"] <= r[0]["any_ms"]
