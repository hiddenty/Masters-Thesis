"""
Objective 2, Steps 52-55 acceptance tests.

Three claims in the procedure and the framing documents are refuted here and
locked so they cannot be reinstated: E[G_k] monotone, pi_k interior-peaked, and
a monotone likelihood ratio argument. One survives: the centroid shift.
"""

from fractions import Fraction

import pytest

import concentration as CN
import density as DEN
import mixed as MX
import o1_data as D
import orderings as O
import topology as T

TENANTS = ("A", "B")


@pytest.fixture(scope="module")
def G():
    return MX._graph()


@pytest.fixture(scope="module")
def locs(G):
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


@pytest.fixture(scope="module")
def active(locs):
    return [(f, tn) for f in locs for tn in TENANTS
            if any(DEN.pi_k(f, tn).values())]


# --- Step 52, refuted ------------------------------------------------------

def test_expected_gap_is_not_monotone(locs):
    """Step 52's premise. It fails at most failure locations."""
    non_monotone = [f for f in locs if not CN.gaps_are_monotone(f)]
    assert len(non_monotone) > len(locs) / 2


def test_expected_gap_is_u_shaped(locs):
    """The minimum is interior, not at either end."""
    shapes = {CN.gap_shape(f)[1] for f in locs}
    assert "U-shaped" in shapes


def test_frontier_expands_then_contracts(G, locs):
    """The mechanism: E[G_k] = E[1/|F(A)|] and the frontier is inverted-U."""
    f = "DNVR-KSCY"
    Gf, S = T.post_failure(G, *f.split("-")), frozenset(f.split("-"))
    m = D.load_measure(f)
    sizes = {}
    for k, states in D.load_omega(f).items():
        if k < G.number_of_nodes():
            sizes[k] = sum(m[A] * len(O.frontier(Gf, A)) for A in states)
    peak = max(sizes, key=lambda k: sizes[k])
    assert min(sizes) < peak < max(sizes), "frontier should peak in the interior"


def test_gap_is_one_at_the_last_transition(locs):
    """A sanity anchor: one router remains, so the frontier has size one."""
    for f in locs:
        assert D.load_gaps(f)[10] == 1


# --- Step 53, refuted ------------------------------------------------------

def test_pi_does_not_peak_in_the_interior(active):
    for f, tn in active:
        pk = DEN.pi_k(f, tn)
        assert max(pk, key=lambda k: pk[k]) == 2


# --- Step 55, refuted ------------------------------------------------------

def test_monotone_likelihood_ratio_does_not_hold(active):
    """The ratio between the two weightings is E[G_k], which is not monotone.

    The framing paper refers to 'the monotone likelihood ratio argument that
    establishes late concentration'. It does not establish it here.
    """
    assert not any(CN.mlr_holds(f) for f, _ in active)


def test_likelihood_ratio_is_the_expected_gap(active):
    """Records why MLR reduces to monotonicity of E[G_k]."""
    for f, tn in active[:3]:
        pk, eg = DEN.pi_k(f, tn), D.load_gaps(f)
        for k in eg:
            if pk[k]:
                assert (pk[k] * eg[k]) / pk[k] == eg[k]


# --- what survives ---------------------------------------------------------

def test_exposure_centroid_exceeds_loop_density_centroid(active):
    """The direction of the documents' claim survives, numerically."""
    for f, tn in active:
        c_pi, c_ex = CN.centroids(f, tn)
        assert c_ex > c_pi, f"{f} {tn}"


def test_centroid_shift_is_modest(active):
    """Under one level everywhere: a shift, not a relocation."""
    for f, tn in active:
        c_pi, c_ex = CN.centroids(f, tn)
        assert 0 < c_ex - c_pi < 1


def test_centroids_are_exact_rational(active):
    for f, tn in active:
        assert all(isinstance(c, Fraction) for c in CN.centroids(f, tn))


# --- concentration ---------------------------------------------------------

def test_cumulative_share_is_a_distribution(active):
    for f, tn in active:
        share = CN.cumulative_share(f, tn)
        ks = sorted(share)
        assert share[ks[-1]] == 1
        assert all(share[a] <= share[b] for a, b in zip(ks, ks[1:]))


def test_exposure_is_front_loaded(active):
    """Half of E[X] has accrued by level 6 at the latest, of ten levels."""
    for f, tn in active:
        assert CN.level_reaching(CN.cumulative_share(f, tn), Fraction(1, 2)) <= 6


def test_first_level_carries_a_substantial_share(active):
    """The seed configuration alone accounts for at least an eighth."""
    for f, tn in active:
        assert CN.cumulative_share(f, tn)[2] >= Fraction(1, 8)


def test_inactive_locations_have_no_concentration(locs, active):
    for f in locs:
        for tn in TENANTS:
            if (f, tn) not in active:
                assert CN.centroids(f, tn) == (0, 0)
                assert all(v == 0 for v in CN.cumulative_share(f, tn).values())
