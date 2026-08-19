"""
Steps 45-48 acceptance tests.

The naive-sampler tests are the point of Step 47: a wrong sampler is shown to
converge to a wrong answer that MORE SAMPLES DO NOT FIX. Without that contrast,
"the sampler works" is unfalsifiable.
"""

from fractions import Fraction
from math import sqrt

import pytest

import measure as M
import orderings as O
import sampler as SA
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def _case(G, s, t):
    return T.post_failure(G, s, t), frozenset({s, t})


# --- Step 46: correctness by construction ----------------------------------

def test_samples_are_valid_orderings(G):
    from config import rng_for
    Gf, S = _case(G, "NYCM", "WASH")
    valid = set(O.enumerate_orderings(Gf, S))
    rng = rng_for("test:valid")
    for _ in range(500):
        assert SA.sample_ordering(Gf, S, rng) in valid


def test_sample_length_is_n(G):
    from config import rng_for
    Gf, S = _case(G, "IPLS", "KSCY")
    rng = rng_for("test:len")
    for _ in range(200):
        assert len(SA.sample_ordering(Gf, S, rng)) == 9


def test_sampler_is_deterministic_given_the_label(G):
    a = SA.empirical_measure(*_case(G, "SNVA", "STTL"), 500, "repeat")
    b = SA.empirical_measure(*_case(G, "SNVA", "STTL"), 500, "repeat")
    assert a == b


def test_no_burn_in_needed(G):
    """Draws are independent, so the first sample is as good as the last.

    Splitting a run in half must give two statistically indistinguishable
    halves — which an MCMC sampler would fail before mixing.
    """
    Gf, S = _case(G, "DNVR", "KSCY")
    exact = M.measure_by_set(Gf, S)
    first = SA.empirical_measure(Gf, S, 8_000, "half-a")
    second = SA.empirical_measure(Gf, S, 8_000, "half-b")
    k = 7
    assert abs(SA.tv_at_level(exact, first, k)
               - SA.tv_at_level(exact, second, k)) < 0.02


# --- Step 48: certification ------------------------------------------------

def test_sampler_matches_the_exact_measure(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        exact = M.measure_by_set(Gf, S)
        emp = SA.empirical_measure(Gf, S, 10_000, f"cert-{s}-{t}")
        k, tv = SA.worst_level_tv(exact, emp, 11)
        assert tv < 0.05, f"{s}-{t}: TV {tv:.4f} at level {k}"


def test_error_falls_as_one_over_root_m(G):
    """Unbiased: sixteenfold samples, roughly fourfold accuracy, no floor."""
    Gf, S = _case(G, "IPLS", "KSCY")
    exact = M.measure_by_set(Gf, S)
    tvs = {}
    for m in (1_000, 16_000):
        emp = SA.empirical_measure(Gf, S, m, f"scale-{m}")
        tvs[m] = SA.worst_level_tv(exact, emp, 11)[1]
    assert tvs[16_000] < tvs[1_000] / 2
    scaled = [tvs[m] * sqrt(m) for m in tvs]
    assert max(scaled) / min(scaled) < 2.0, "TV.sqrt(m) should be roughly flat"


def test_sampler_visits_every_reachable_state(G):
    """Support match: nothing reachable is missed, nothing unreachable appears."""
    Gf, S = _case(G, "SNVA", "STTL")
    emp = SA.empirical_measure(Gf, S, 40_000, "support")
    assert set(emp) <= O.seed_connected_sets(Gf, S)
    missing = O.seed_connected_sets(Gf, S) - set(emp)
    assert not missing, f"{len(missing)} reachable states never sampled"


# --- Step 47: the wrong sampler, and why it stays wrong --------------------

def test_uniform_sampler_converges_to_the_wrong_answer(G):
    """More samples do not fix a wrong target measure."""
    Gf, S = _case(G, "DNVR", "SNVA")
    exact = M.measure_by_set(Gf, S)
    k = 8
    small = SA.tv_at_level(exact, SA.naive_uniform_ordering_sampler(
        Gf, S, 2_000, "n-small"), k)
    large = SA.tv_at_level(exact, SA.naive_uniform_ordering_sampler(
        Gf, S, 32_000, "n-large"), k)
    assert large > 0.2, "uniform sampler should retain a large bias"
    assert abs(large - small) < 0.05, "its error is a floor, not noise"


def test_correct_sampler_beats_the_naive_one_everywhere(G):
    for s, t in T.failure_locations(G)[:6]:
        Gf, S = _case(G, s, t)
        exact = M.measure_by_set(Gf, S)
        k, tv = SA.worst_level_tv(exact, SA.empirical_measure(
            Gf, S, 8_000, f"cmp-{s}-{t}"), 11)
        naive = SA.tv_at_level(exact, SA.naive_uniform_ordering_sampler(
            Gf, S, 8_000, f"cmpn-{s}-{t}"), k)
        assert naive > 3 * tv, f"{s}-{t}: naive {naive:.3f} vs correct {tv:.3f}"


def test_sampler_uses_no_markov_chain_machinery():
    """Step 47, structurally: no burn-in, no proposal, no acceptance ratio."""
    names = set(SA.sample_ordering.__code__.co_names)
    assert not (names & {"burn_in", "propose", "accept", "metropolis",
                         "transition", "mixing"})
    assert "draw_uniform" in names


# --- Step 45 ---------------------------------------------------------------

def test_exact_enumeration_is_affordable_only_at_this_size(G):
    """Why sampling exists: the state space is enumerable here and not beyond."""
    Gf, S = _case(G, "IPLS", "KSCY")
    assert len(O.seed_connected_sets(Gf, S)) < 2 ** 11
    assert O.count_orderings_dp(Gf, S) == 26208
