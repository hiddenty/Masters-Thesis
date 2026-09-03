"""
Objective 3 instrumentation targets.

The discriminant must separate the candidate models by more than measurement
noise, and it must do so without reference to loops.
"""

import pytest

import deterministic as DT
import mixed as MX
import o3_targets as O3
import topology as T


@pytest.fixture(scope="module")
def G():
    return MX._graph()


@pytest.fixture(scope="module")
def locs(G):
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


def test_shells_partition_the_non_seed_routers(G, locs):
    for f in locs:
        h = DT.hop_distance(f)
        members = [v for v, d in h.items() if d > 0]
        assert len(members) == G.number_of_nodes() - 2


def test_discriminant_is_large_under_exponential_delays(locs):
    """Sequential installs put within-shell spread above the between-shell gap."""
    for f in locs[:5]:
        r = O3.simulate_install_times(f, 1.0, 4000)["R"]
        assert r > 1.2, f


def test_discriminant_is_small_under_near_deterministic_delays(locs):
    """Shell-parallel installs collapse the within-shell spread."""
    for f in locs[:5]:
        r = O3.simulate_install_times(f, 0.1, 4000)["R"]
        assert r < 0.5, f


def test_the_two_regimes_do_not_overlap(locs):
    hi = [O3.simulate_install_times(f, 1.0, 4000)["R"] for f in locs[:6]]
    lo = [O3.simulate_install_times(f, 0.1, 4000)["R"] for f in locs[:6]]
    assert min(hi) > max(lo) * 3, "separation should exceed measurement noise"


def test_discriminant_decreases_with_cv(locs):
    f = "DNVR-KSCY"
    rs = [O3.simulate_install_times(f, cv, 4000)["R"] for cv in (1.0, 0.5, 0.1)]
    assert rs[0] > rs[1] > rs[2]


def test_discriminant_needs_no_loop_map():
    """It is computable from install times alone, so it is falsifiable
    independently of Objective 2."""
    names = set(O3.simulate_install_times.__code__.co_names)
    assert not (names & {"L_chain", "loop_state", "chains", "loops"})


def test_targets_cover_every_failure(locs):
    import provenance as P
    _, rows = P.read_csv(P.OUTPUTS / "o3_targets.csv")
    assert {r["failure"] for r in rows} == set(locs)
    assert {float(r["cv"]) for r in rows} == {1.0, 0.5, 0.1}
