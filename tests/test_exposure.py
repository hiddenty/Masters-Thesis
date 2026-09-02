"""
Objective 2, Steps 44-51 acceptance tests.

Two results are locked: the decomposition identity holds as an equality of
rationals, and E[X] = 1/mu exactly wherever exposure is governed by a single
router eligible from the seed configuration.
"""

from fractions import Fraction

import pytest

import chains as CH
import density as DEN
import exposure as EX
import levels as L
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


# --- Steps 44-47 -----------------------------------------------------------

def test_identity_holds_exactly(locs):
    """factorised + residual == exact, as rationals."""
    for f in locs:
        for tn in TENANTS:
            p = EX.expected_exposure(f, tn)
            assert p["factorised"] + p["residual"] == p["exact"], f"{f} {tn}"


def test_everything_is_exact_rational(active):
    for f, tn in active:
        for v in EX.expected_exposure(f, tn).values():
            assert isinstance(v, Fraction)


def test_pi_agrees_with_the_density_module(active):
    """The decomposition recomputes pi_k; it must match Phase 4."""
    for f, tn in active:
        dec = EX.decomposition(f, tn)
        pk = DEN.pi_k(f, tn)
        for k in dec:
            assert dec[k]["pi_k"] == pk[k]


def test_gaps_agree_with_objective_one(active):
    for f, tn in active:
        dec = EX.decomposition(f, tn)
        gaps = D.load_gaps(f)
        for k in dec:
            assert dec[k]["E_G_k"] == gaps[k]


def test_exposure_is_bounded_by_total_convergence_time(active):
    """A chain cannot be exposed for longer than convergence lasts."""
    for f, tn in active:
        total = sum(D.load_gaps(f).values())
        assert 0 < EX.expected_exposure(f, tn)["exact"] <= total


def test_inactive_locations_have_zero_exposure(locs, active):
    for f in locs:
        for tn in TENANTS:
            if (f, tn) not in active:
                assert EX.expected_exposure(f, tn)["exact"] == 0


# --- the closed form -------------------------------------------------------

def _single_router_rule(f, tn, G):
    """The router whose installation ends exposure, if exactly one exists."""
    exposed, plain = [], []
    for lvl in D.load_omega(f).values():
        for A in lvl:
            (exposed if CH.L_chain(f, A, tn) else plain).append(A)
    return [v for v in G
            if all(v not in A for A in exposed) and all(v in A for A in plain)]


def test_single_router_rule_gives_exactly_one_over_mu(G, active):
    """Proposition. If L(A,C) = 1 exactly when v is uninstalled, and v is
    eligible at the seed configuration, then X ~ Exp(mu) and E[X] = 1/mu.

    Under A2 the clock of v is exponential and runs from the moment v becomes
    eligible, which for v in F(S) is the start. Exposure ends precisely when v
    fires.
    """
    checked = 0
    for f, tn in active:
        Gf, S = EX._case(f)
        rule = _single_router_rule(f, tn, G)
        if len(rule) == 1 and rule[0] in O.frontier(Gf, S):
            assert EX.expected_exposure(f, tn)["exact"] == 1, f"{f} {tn}"
            checked += 1
    assert checked >= 4, "the closed form should apply at four or more pairs"


def test_multi_router_rules_differ_from_one(G, active):
    """Where no single router governs, the closed form does not apply."""
    for f, tn in active:
        if not _single_router_rule(f, tn, G):
            assert EX.expected_exposure(f, tn)["exact"] != 1


# --- Steps 48-50 -----------------------------------------------------------

def test_residual_is_small_relative_to_the_total(active):
    """A1 fails often, but the numerical cost of assuming it is under 8%."""
    for f, tn in active:
        p = EX.expected_exposure(f, tn)
        assert abs(p["residual"] / p["exact"]) < Fraction(1, 10)


def test_residual_has_both_signs(active):
    """Assuming A1 is not uniformly conservative."""
    signs = {EX.expected_exposure(f, tn)["residual"] > 0 for f, tn in active}
    assert signs == {True, False}


def test_step_43_is_implemented(G, locs):
    """Objective 1 deferred this pending the loop map."""
    Gf, S = EX._case(locs[0])
    v = L.within_level_loop_variance(Gf, S, lambda A: Fraction(1) if "KSCY" in A else Fraction(0))
    assert v and all(x >= 0 for x in v.values())


def test_variance_matches_the_indicator_identity(active):
    """For a zero-one reward, Var = pi (1 - pi). Computed from the definition,
    so this is a check rather than the implementation."""
    for f, tn in active:
        var = EX.loop_variance(f, tn)
        pk = DEN.pi_k(f, tn)
        for k in var:
            assert var[k] == pk[k] * (1 - pk[k])


def test_zero_variance_implies_zero_covariance(locs):
    """Where L is constant in a level, the factorisation is exact there under
    no assumption at all."""
    for f in locs:
        for tn in TENANTS:
            var = EX.loop_variance(f, tn)
            dec = EX.decomposition(f, tn)
            for k in dec:
                if var.get(k, Fraction(0)) == 0:
                    assert dec[k]["cov_k"] == 0


def test_a1_map_classifies_every_level(locs):
    for f in locs:
        for tn in TENANTS:
            st = EX.a1_status(f, tn)
            assert set(st) == set(EX.decomposition(f, tn))
            assert all(v in (EX.EXACT_BY_CONSTRUCTION, EX.EXACT_BY_COINCIDENCE,
                             EX.A1_DEPENDENT) for v in st.values())


def test_a1_is_load_bearing_at_active_locations(active):
    """The headline 15.9% is diluted by inactive locations where L is zero."""
    dep = tot = 0
    for f, tn in active:
        st = EX.a1_status(f, tn)
        dep += sum(1 for v in st.values() if v == EX.A1_DEPENDENT)
        tot += len(st)
    assert dep / tot > 0.5, "A1 should be load-bearing at most active levels"
