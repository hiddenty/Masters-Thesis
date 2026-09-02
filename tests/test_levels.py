"""
Steps 40-44 acceptance tests.

The decomposition is tested against arbitrary rewards, not just the demo one:
an identity that only holds for the reward it was developed against is not an
identity. Step 43 is marked xfail until the Objective 2 loop map exists.
"""

from fractions import Fraction

import pytest

import levels as L
import measure as M
import orderings as O
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def _case(G, s, t):
    return T.post_failure(G, s, t), frozenset({s, t})


# --- Step 40 ---------------------------------------------------------------

def test_level_projection_is_a_deterministic_counter(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        assert L.projection_is_a_deterministic_counter(Gf, S)


def test_level_is_a_function_of_the_state_alone(G):
    """No lumpability argument is needed for a deterministic projection."""
    Gf, S = _case(G, "NYCM", "WASH")
    for A in O.seed_connected_sets(Gf, S):
        assert L.level_of(A) == len(A)


# --- Steps 41-42 -----------------------------------------------------------

def test_a1_fails_under_the_models_own_gap_law(G):
    """E[G|A] = 1/|F(A)| and frontier size varies within levels."""
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        assert not L.a1_holds(Gf, S), f"{s}-{t}: A1 unexpectedly holds"


def test_expected_gap_is_the_competing_exponential_mean(G):
    Gf, S = _case(G, "IPLS", "KSCY")
    for A in list(O.seed_connected_sets(Gf, S))[:20]:
        if len(A) < 11:
            assert L.expected_gap_by_state(Gf, A) == \
                Fraction(1, len(O.frontier(Gf, A)))


@pytest.mark.parametrize("name,reward", [
    ("constant_one", lambda A: Fraction(1)),
    ("constant_zero", lambda A: Fraction(0)),
    ("marker_node", lambda A: Fraction(1) if "KSCY" in A else Fraction(0)),
    ("two_nodes", lambda A: Fraction(1) if {"CHIN", "ATLA"} <= A else Fraction(0)),
    ("fractional", lambda A: Fraction(len(A), 11)),
])
def test_decomposition_is_an_exact_identity(G, name, reward):
    """E[X] = sum pi_k E[G_k] + sum Cov_k, for ANY reward."""
    for s, t in T.failure_locations(G)[:5]:
        Gf, S = _case(G, s, t)
        levels = L.decompose(Gf, S, reward)
        parts = L.expected_exposure(levels)
        assert parts["factorised"] + parts["residual"] == parts["exact"], name


def test_constant_reward_has_zero_residual(G):
    """A constant L cannot covary with G; the factorisation is then exact."""
    Gf, S = _case(G, "NYCM", "WASH")
    levels = L.decompose(Gf, S, lambda A: Fraction(1))
    assert L.expected_exposure(levels)["residual"] == 0


def test_residual_is_generally_nonzero(G):
    """If it always vanished, A1 would not be an assumption."""
    found = False
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        levels = L.decompose(Gf, S, lambda A: Fraction(1) if "KSCY" in A else Fraction(0))
        if L.expected_exposure(levels)["residual"] != 0:
            found = True
    assert found, "residual vanished everywhere; the decomposition is vacuous"


def test_everything_is_exact_rational(G):
    Gf, S = _case(G, "SNVA", "STTL")
    levels = L.decompose(Gf, S, lambda A: Fraction(1) if "DNVR" in A else Fraction(0))
    for v in levels.values():
        for x in v.values():
            assert isinstance(x, Fraction)


# --- Step 43 ---------------------------------------------------------------

def test_within_level_loop_variance(G):
    """Deferred through Objective 1, closed by Objective 2 Phase 3.

    The loop map is now available and is passed as the reward argument, the
    same one decompose() takes.
    """
    Gf, S = _case(G, "NYCM", "WASH")
    var = L.within_level_loop_variance(
        Gf, S, lambda A: Fraction(1) if "KSCY" in A else Fraction(0))
    assert var and all(v >= 0 for v in var.values())


def test_variance_is_zero_for_a_constant_reward(G):
    """A reward that does not vary cannot vary within a level."""
    Gf, S = _case(G, "NYCM", "WASH")
    var = L.within_level_loop_variance(Gf, S, lambda A: Fraction(1))
    assert all(v == 0 for v in var.values())


def test_variance_matches_the_indicator_identity(G):
    """For a zero-one reward, Var = pi (1 - pi)."""
    Gf, S = _case(G, "IPLS", "KSCY")
    reward = lambda A: Fraction(1) if "ATLA" in A else Fraction(0)
    var = L.within_level_loop_variance(Gf, S, reward)
    dec = L.decompose(Gf, S, reward)
    for k in var:
        assert var[k] == dec[k]["pi_k"] * (1 - dec[k]["pi_k"])


# --- Step 44 ---------------------------------------------------------------

def test_occupancy_sums_to_one(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        assert sum(L.occupancy(L.decompose(Gf, S, lambda A: Fraction(0))).values()) == 1


def test_pi_phi_identity(G):
    """E[X] = (sum_j E[G_j]) . sum_k pi_k phi_k."""
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        levels = L.decompose(Gf, S, lambda A: Fraction(1) if "ATLA" in A else Fraction(0))
        assert L.exposure_via_occupancy(levels) == \
            L.expected_exposure(levels)["factorised"]


def test_pi_and_phi_are_different_objects(G):
    """The rename has content: they are not equal."""
    Gf, S = _case(G, "CHIN", "NYCM")
    levels = L.decompose(Gf, S, lambda A: Fraction(1) if "IPLS" in A else Fraction(0))
    phi = L.occupancy(levels)
    assert any(levels[k]["pi_k"] != phi[k] for k in levels)


# --- the H_n bound ---------------------------------------------------------

def test_sum_expected_gaps_exceeds_harmonic_bound(G):
    """H_n/mu is a LOWER bound under the flooding constraint, not the value.

    |F(A)| <= n - k pointwise, so fewer clocks compete and each wait is longer.
    """
    H = sum(Fraction(1, i) for i in range(1, 10))
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        levels = L.decompose(Gf, S, lambda A: Fraction(0))
        total = sum(v["E_G_k"] for v in levels.values())
        assert total >= H, f"{s}-{t}: {float(total)} < H_9"


def test_frontier_is_bounded_by_uninstalled_count(G):
    """The pointwise inequality the bound rests on."""
    for s, t in T.failure_locations(G)[:4]:
        Gf, S = _case(G, s, t)
        for A in O.seed_connected_sets(Gf, S):
            if len(A) < 11:
                assert len(O.frontier(Gf, A)) <= 11 - len(A)
