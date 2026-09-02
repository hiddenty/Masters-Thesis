"""
Objective 2, Steps 32-38 acceptance tests.

Two findings are locked here so they cannot be reverted silently: pi is
non-zero at level 2, and pi is monotone decreasing rather than interior-peaked.
"""

from fractions import Fraction

import pytest

import chains as CH
import density as DEN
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
def active(locs):
    return [(f, tn) for f in locs for tn in TENANTS
            if any(DEN.pi_k(f, tn).values())]


# --- Step 32 ---------------------------------------------------------------

def test_pi_is_exact_rational(active):
    for f, tn in active:
        assert all(isinstance(v, Fraction) for v in DEN.pi_k(f, tn).values())


def test_pi_is_a_probability(locs):
    for f in locs:
        for tn in TENANTS:
            assert all(0 <= v <= 1 for v in DEN.pi_k(f, tn).values())


def test_pi_covers_every_level(locs):
    for f in locs:
        for tn in TENANTS:
            assert sorted(DEN.pi_k(f, tn)) == list(range(2, 12))


def test_inactive_locations_are_identically_zero(locs):
    """Nine of fourteen expose neither chain; they contribute nothing to E[X]."""
    zero = [f for f in locs
            if not any(v for tn in TENANTS for v in DEN.pi_k(f, tn).values())]
    assert len(zero) == 9


# --- Step 33, corrected ----------------------------------------------------

def test_pi_is_zero_when_converged(locs):
    for f in locs:
        for tn in TENANTS:
            assert DEN.pi_k(f, tn)[11] == 0


def test_pi_is_non_zero_at_level_two(active):
    """The procedure's Step 33 asserted pi_2 = 0. It is wrong.

    Level 2 is A = S: the two endpoints have installed and nobody else has,
    which is the classic microloop condition.
    """
    assert all(DEN.pi_k(f, tn)[2] > 0 for f, tn in active)


def test_pi_at_level_two_is_zero_or_one(active):
    """|Omega_2| = 1, so pi_2 cannot take an intermediate value."""
    for f, tn in active:
        assert len(D.load_omega(f)[2]) == 1
        assert DEN.pi_k(f, tn)[2] in (0, 1)


# --- the profile shape -----------------------------------------------------

def test_pi_is_monotone_decreasing(active):
    """Contradicts the framing documents, which claim an interior peak."""
    for f, tn in active:
        pk = DEN.pi_k(f, tn)
        assert all(pk[k] >= pk[k + 1] for k in range(2, 11)), f"{f} {tn}"


def test_pi_peaks_at_the_earliest_level(active):
    for f, tn in active:
        pk = DEN.pi_k(f, tn)
        assert max(pk, key=lambda k: pk[k]) == 2


def test_exposure_product_also_peaks_early(active):
    """E[G_k] rising does not overcome pi_k falling.

    Relevant to Phase 7: the late-concentration claim does not survive.
    """
    for f, tn in active:
        pk, eg = DEN.pi_k(f, tn), D.load_gaps(f)
        prod = {k: pk[k] * eg[k] for k in eg}
        assert max(prod, key=lambda k: prod[k]) == 2, f"{f} {tn}"


def test_expected_gap_does_rise_with_level(active):
    """The other half of the product, so the finding is not a gap-layer error."""
    for f, _ in active:
        eg = D.load_gaps(f)
        assert max(eg, key=lambda k: eg[k]) >= 9


# --- Step 34 ---------------------------------------------------------------

def test_agrees_with_summation_over_orderings(active):
    """An independent route sharing none of the subset aggregation."""
    for f, tn in active:
        a, b = DEN.pi_k(f, tn), DEN.pi_k_by_orderings(f, tn)
        for k in a:
            assert a[k] == b.get(k, Fraction(0)), f"{f} {tn} k={k}"


# --- Step 37 ---------------------------------------------------------------

def test_joint_is_bounded_by_each_tenant(locs):
    for f in locs:
        pj = DEN.pi_joint(f)
        for tn in TENANTS:
            pk = DEN.pi_k(f, tn)
            assert all(pj[k] <= pk[k] for k in pj), f"{f} {tn}"


def test_joint_is_non_zero_somewhere(locs):
    """Objective 4 needs a non-trivial upper bound to work with."""
    assert any(v > 0 for f in locs for v in DEN.pi_joint(f).values())


# --- Step 38 ---------------------------------------------------------------

def test_uniform_measure_gives_a_different_answer(active):
    """Quantifies what the measure contributes as distinct from the count."""
    differs = 0
    for f, tn in active:
        if sum(DEN.pi_k_uniform(f, tn).values()) != sum(DEN.pi_k(f, tn).values()):
            differs += 1
    assert differs == len(active)


def test_uniform_error_has_both_signs(active):
    """It is a bias, not a uniform inflation: substituting it is not safe
    in either direction."""
    signs = set()
    for f, tn in active:
        se = sum(DEN.pi_k(f, tn).values())
        su = sum(DEN.pi_k_uniform(f, tn).values())
        signs.add(su > se)
    assert signs == {True, False}
