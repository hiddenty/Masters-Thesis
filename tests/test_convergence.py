"""Objective 1's convergence chains (src/convergence.py): the network chain
against draws of flooding and installation, the path chain as an upper bound,
and the local race recovered from the network chain."""

import numpy as np
import pytest

import calibrate as C
import convergence as CV
import race as RC
import topology as T

KAPPA = 0.3761319717050847


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


@pytest.mark.parametrize("d", ["KSCY", "STTL"])
def test_the_network_chain_against_draws(G, d):
    rng = np.random.default_rng(7)
    exact = CV.network_time(G, {d}, set(G) - {d}, KAPPA)["mean"]
    x = CV.simulate(G, {d}, set(G) - {d}, KAPPA, 200_000, rng)
    assert abs(x.mean() - exact) < 4 * x.std() / len(x) ** 0.5


def test_the_network_chain_after_a_failure_against_draws():
    f = "DNVR-KSCY"
    w = C.walk_for(f)
    Gf = C.post_failure_graph(f)
    exact = CV.predicted(f, KAPPA)
    x = CV.simulate(Gf, {"DNVR", "KSCY"}, set(w.movers), KAPPA, 200_000, np.random.default_rng(3))
    assert abs(x.mean() - exact) < 4 * x.std() / len(x) ** 0.5


def test_the_local_race_is_inside_the_network_chain():
    """LOSA-SNVA's movers are the PLR and its new next hop: the convergence
    time is the PLR's installation plus the local race's loop time."""
    f = "LOSA-SNVA"
    t = CV.network_time(C.post_failure_graph(f), {"LOSA", "SNVA"}, {"LOSA", "HSTN"}, KAPPA)["mean"]
    assert t == pytest.approx(1 + RC.local(KAPPA), rel=1e-12)


def test_the_path_chain():
    lin = CV.linear_chain(3, KAPPA)
    assert lin["states"] == 4 and lin["mean"] == pytest.approx(3 * (1 + KAPPA))
    rng = np.random.default_rng(1)
    x = sum(rng.exponential(KAPPA, 400_000) + rng.exponential(1.0, 400_000) for _ in range(3))
    assert x.mean() == pytest.approx(lin["mean"], rel=0.01) and x.var() == pytest.approx(lin["var"], rel=0.02)


@pytest.mark.parametrize("s,d", list(CV.CHAIN) + [("CHIN", "LOSA"), ("STTL", "ATLA")])
def test_the_path_chain_bounds_the_path(G, s, d):
    assert CV.path_bound_holds(G, s, d, KAPPA, 20_000, np.random.default_rng(5))
    path = CV.path_routers(G, s, d)
    assert CV.network_time(G, {d}, set(path), KAPPA)["mean"] <= CV.linear_chain(len(path), KAPPA)["mean"] + 1e-12
