"""
Phase 2 acceptance tests — the deterministic limit.

The trajectory must lie inside the state space Objective 1 built, the shared
loop layer must agree with the exponential model where both are defined, and
the two models must disagree where the hop structure says they should.
"""

from fractions import Fraction

import pytest

import chains as CH
import density as DEN
import deterministic as DT
import exposure as EX
import mixed as MX
import o1_data as D
import topology as T

TENANTS = ("A", "B")


@pytest.fixture(scope="module")
def G():
    return MX._graph()


@pytest.fixture(scope="module")
def locs(G):
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


@pytest.fixture(scope="module")
def exposed(locs):
    return [(f, tn) for f in locs for tn in TENANTS
            if any(DEN.pi_k(f, tn).values())]


# --- Step 2.1 --------------------------------------------------------------

def test_hop_distance_is_finite_and_zero_at_seeds(locs):
    for f in locs:
        h = DT.hop_distance(f)
        for s in f.split("-"):
            assert h[s] == 0
        assert all(isinstance(v, int) for v in h.values())


def test_eccentricity_range(locs):
    ecc = {f: max(DT.hop_distance(f).values()) for f in locs}
    assert min(ecc.values()) == 2 and max(ecc.values()) == 5
    assert ecc["IPLS-KSCY"] == 2, "the most central link should be tightest"


def test_trajectory_endpoints(G, locs):
    for f in locs:
        traj = DT.trajectory(f)
        assert traj[0] == frozenset(f.split("-"))
        assert traj[-1] == frozenset(G.nodes())


def test_trajectory_is_nested_and_grows(locs):
    for f in locs:
        traj = DT.trajectory(f)
        for a, b in zip(traj, traj[1:]):
            assert a < b


def test_trajectory_lies_inside_omega(locs):
    """The consistency bridge between the two models."""
    for f in locs:
        assert DT.trajectory_is_admissible(f) == [], f


def test_trajectory_samples_a_thin_slice(locs):
    """Under 7% of the reachable state space, so anything off the path is
    invisible to the deterministic model."""
    for f in locs:
        omega = sum(len(v) for v in D.load_omega(f).values())
        assert len(DT.trajectory(f)) / omega < 0.07


# --- Step 2.2 --------------------------------------------------------------

def test_indicator_is_zero_when_converged(locs):
    for f in locs:
        for tn in TENANTS:
            assert DT.indicator_sequence(f, tn)[-1] == 0


def test_indicator_at_the_seed_matches_pi_2(locs):
    """L(A_0) and pi_2 evaluate the same configuration by different routes."""
    for f in locs:
        for tn in TENANTS:
            assert DT.indicator_sequence(f, tn)[0] == int(DEN.pi_k(f, tn)[2])


def test_indicator_is_one_at_the_seed_for_every_exposed_pair(exposed):
    for f, tn in exposed:
        assert DT.indicator_sequence(f, tn)[0] == 1


def test_loop_layer_is_shared_unmodified(exposed):
    """The same predicate serves both models; nothing temporal enters it."""
    for f, tn in exposed:
        for A in DT.trajectory(f):
            assert DT.indicator_sequence(f, tn)[DT.trajectory(f).index(A)] == \
                CH.L_chain(f, A, tn)


# --- Step 2.3 --------------------------------------------------------------

def test_single_router_case_equals_hop_distance(exposed):
    """Two independent routes to the same number."""
    checked = 0
    for f, tn in exposed:
        gov = DT.governing_set(f, tn)
        if len(gov) == 1:
            assert DT.deterministic_exposure(f, tn) == DT.hop_distance(f)[gov[0]]
            checked += 1
    assert checked >= 4


def test_deterministic_exposure_is_a_count_of_levels(exposed):
    for f, tn in exposed:
        seq = DT.indicator_sequence(f, tn)
        assert DT.deterministic_exposure(f, tn) == sum(seq[:-1])
        assert isinstance(DT.deterministic_exposure(f, tn), Fraction)


def test_models_agree_where_the_governing_router_is_adjacent(exposed):
    """Four pairs: max h = 1 and exposure monotone, so both give 1/mu."""
    agree = 0
    for f, tn in exposed:
        det = DT.deterministic_exposure(f, tn)
        exp = EX.expected_exposure(f, tn)["exact"]
        if det == exp:
            assert det == 1
            agree += 1
    assert agree == 4


def test_models_disagree_where_the_hop_structure_says_they_should(exposed):
    """DNVR-KSCY has a governing router at h = 2; IPLS-KSCY B has re-entry."""
    disagree = {}
    for f, tn in exposed:
        det = DT.deterministic_exposure(f, tn)
        exp = EX.expected_exposure(f, tn)["exact"]
        if det != exp:
            disagree[(f, tn)] = det / exp
    assert set(disagree) == {("DNVR-KSCY", "A"), ("DNVR-KSCY", "B"),
                             ("IPLS-KSCY", "B")}
    assert disagree[("DNVR-KSCY", "A")] == Fraction(8, 7)
    assert disagree[("IPLS-KSCY", "B")] == Fraction(8, 11)


def test_deterministic_trajectory_misses_the_re_entry():
    """IPLS-KSCY B re-enters exposure in the full space but not on the path."""
    seq = DT.indicator_sequence("IPLS-KSCY", "B")
    ones = [i for i, v in enumerate(seq) if v]
    assert ones == list(range(len(ones))), "trajectory sequence is a prefix"
    assert DT.hop_distance("IPLS-KSCY")["SNVA"] == 2


# --- Step 2.4 --------------------------------------------------------------

def test_convergence_ratio_varies_by_location(locs):
    """No single scale parameter reconciles the two models."""
    ratios = [max(DT.hop_distance(f).values()) / float(sum(D.load_gaps(f).values()))
              for f in locs]
    assert max(ratios) / min(ratios) > 1.8


def test_exponential_model_installs_one_router_per_transition(G, locs):
    """The structural difference: 9 sequential transitions against 2-5 shells."""
    for f in locs:
        assert len(D.load_gaps(f)) == G.number_of_nodes() - 2
        assert max(DT.hop_distance(f).values()) < G.number_of_nodes() - 2
