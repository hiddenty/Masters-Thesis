"""
Objective 2, Steps 56-60 acceptance tests.

The claim under test is that transit exposure, not degree or geography,
determines where a shared function should sit. Two heuristics are given a fair
chance to reproduce the ranking and both fail.
"""

import math

import pytest

import mixed as MX
import o1_data as D
import placement as PL
import topology as T


@pytest.fixture(scope="module")
def G():
    return MX._graph()


@pytest.fixture(scope="module")
def computed():
    return PL.compute_units()


# --- Step 56 ---------------------------------------------------------------

def test_every_unit_has_a_denominator(computed):
    counts, denom, _ = computed
    for u in PL.UNITS:
        assert u in denom and denom[u] > 0


def test_counts_never_exceed_their_denominator(G, computed):
    counts, denom, _ = computed
    for u in ("U1_failure_dest", "U2_failure_dest_chain",
              "U3_failure_level_dest"):
        for v in G:
            assert counts[u][v] <= denom[u], f"{u} {v}"


def test_the_reported_43_is_not_reproduced(G, computed):
    """No unit gives 43 for SNVA. Recorded so the figure is not quietly
    reinstated."""
    counts, _, _ = computed
    values = {u: counts[u]["SNVA"] for u in PL.UNITS}
    assert 43 not in {int(v) for v in values.values()}


def test_u3_is_twice_the_reported_figure(computed):
    """The most plausible reconstruction: every cycle here is two-node, so
    counting each cycle once rather than once per endpoint halves U3.

    Conjecture, recorded as one; the original script is not available.
    """
    counts, _, _ = computed
    assert counts["U3_failure_level_dest"]["SNVA"] == 86 == 2 * 43


# --- Step 57 ---------------------------------------------------------------

def test_the_leader_depends_on_the_counting_unit(G, computed):
    """The ranking is not unit-invariant, which is why Step 56 exists.

    NYCM leads under the counts that hold levels distinct; SNVA leads under
    those that weight by configuration or by time. "SNVA ranks highest" is
    therefore true only once the unit is stated.
    """
    counts, _, _ = computed
    leaders = {u: max(G, key=lambda v: counts[u][v]) for u in PL.UNITS}
    assert len(set(leaders.values())) > 1, "a unit-invariant ranking would " \
        "make Step 56 unnecessary"
    assert leaders["U3_failure_level_dest"] == "NYCM"
    assert leaders["U4_config_dest"] == "SNVA"
    assert leaders["U6_expected_time"] == "SNVA"


def test_snva_leads_under_the_configuration_weighted_units(G, computed):
    counts, _, _ = computed
    for u in ("U4_config_dest", "U5_config_dest_chain", "U6_expected_time"):
        assert max(G, key=lambda v: counts[u][v]) == "SNVA", u


def test_one_node_is_never_on_a_loop(G, computed):
    counts, _, _ = computed
    zero = [v for v in G if counts["U4_config_dest"][v] == 0]
    assert zero == ["STTL"]


# --- Step 58 ---------------------------------------------------------------

def test_recommended_unit_is_a_duration(G, computed):
    """U6 is in units of 1/mu, the same as E[X], so it composes with the rest
    of the model. The counting units do not."""
    counts, denom, _ = computed
    total = sum(counts["U6_expected_time"].values())
    assert 0 < total <= denom["U6_expected_time"]


def test_recommended_unit_ranks_snva_first(G, computed):
    counts, _, _ = computed
    assert max(G, key=lambda v: counts["U6_expected_time"][v]) == "SNVA"


# --- Step 59 ---------------------------------------------------------------

def test_degree_does_not_reproduce_the_ranking(G, computed):
    counts, _, _ = computed
    exposure = {v: float(counts["U6_expected_time"][v]) for v in G}
    deg = PL.degree_rank(G)
    assert max(deg, key=lambda v: deg[v]) != "SNVA"
    assert PL.spearman(deg, exposure) < 0.5


def test_geography_does_not_reproduce_the_ranking(G, computed):
    counts, _, _ = computed
    exposure = {v: float(counts["U6_expected_time"][v]) for v in G}
    geo = {v: -c for v, c in PL.geographic_centrality(G).items()}
    assert max(geo, key=lambda v: geo[v]) != "SNVA"
    assert PL.spearman(geo, exposure) < 0.5


def test_spearman_is_correct_on_known_cases():
    """The correlation is implemented here rather than imported."""
    a = {"x": 1, "y": 2, "z": 3}
    assert PL.spearman(a, a) == pytest.approx(1.0)
    assert PL.spearman(a, {"x": 3, "y": 2, "z": 1}) == pytest.approx(-1.0)


def test_geographic_centrality_is_a_mean_distance(G):
    geo = PL.geographic_centrality(G)
    assert all(v > 0 for v in geo.values())
    assert min(geo, key=lambda v: geo[v]) in {"KSCY", "IPLS", "CHIN", "DNVR"}


# --- Step 60 ---------------------------------------------------------------

def test_specification_placement_is_confirmed(G, computed):
    counts, _, _ = computed
    shared = sorted(D.shared_functions())[0][1]
    assert shared == "SNVA"
    assert max(G, key=lambda v: counts["U6_expected_time"][v]) == shared


def test_placement_run_exits_zero():
    assert PL.main() == 0
