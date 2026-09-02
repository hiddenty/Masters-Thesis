"""
Objective 2, Steps 39-43 acceptance tests.

test_lemma_holds tests the restriction lemma directly rather than only its
consequence: configurations sharing a restriction must share an L value. A
reduced sum could coincidentally agree while the lemma failed.
"""

from fractions import Fraction

import pytest

import chains as CH
import density as DEN
import mixed as MX
import o1_data as D
import reduction as RD
import topology as T

TENANTS = ("A", "B")


@pytest.fixture(scope="module")
def G():
    return MX._graph()


@pytest.fixture(scope="module")
def locs(G):
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


# --- Step 39 ---------------------------------------------------------------

def test_R_C_is_the_union_over_segment_destinations(locs):
    for f in locs:
        for tn in TENANTS:
            R = D.load_affected(f)
            expected = frozenset().union(*(R[b] for _, b, _ in CH.segments(tn)))
            assert RD.R_chain(f, tn) == expected


def test_segment_sources_do_not_enter_R_C(locs):
    """Only destinations enter. A source affects the answer through where it
    sits in the graph, not through its own forwarding entry."""
    for f in locs[:6]:
        for tn in TENANTS:
            R = D.load_affected(f)
            dests = {b for _, b, _ in CH.segments(tn)}
            srcs_only = {a for a, _, _ in CH.segments(tn)} - dests
            for a in srcs_only:
                assert RD.R_chain(f, tn) == frozenset().union(
                    *(R[b] for b in dests))


def test_R_C_is_bounded_by_the_cascade(locs):
    for f in locs:
        for tn in TENANTS:
            assert len(RD.R_chain(f, tn)) <= 9


# --- Step 40: the lemma ----------------------------------------------------

def test_premise_routers_outside_R_d_have_unchanged_entries(G, locs):
    """The lemma's premise, checked directly."""
    for f in locs:
        pre, post, _ = MX.states(f)
        R = D.load_affected(f)
        for d in G:
            for u in set(G) - {d} - set(R[d]):
                assert pre[d][u] == post[d][u]


def test_lemma_holds(locs):
    """Same restriction, same L. Tests the lemma, not only its consequence."""
    for f in locs:
        for tn in TENANTS:
            assert RD.lemma_holds(f, tn) == []


def test_lemma_would_fail_under_a_wrong_restriction(locs, monkeypatch):
    """Guards the guard: restricting to too small a set must break it."""
    broken = False
    for f in locs:
        for tn in TENANTS:
            RC = RD.R_chain(f, tn)
            if len(RC) < 2:
                continue
            small = frozenset(sorted(RC)[:1])
            seen = {}
            for configs in D.load_omega(f).values():
                for A in configs:
                    r = A & small
                    L = CH.L_chain(f, A, tn)
                    if r in seen and seen[r] != L:
                        broken = True
                    seen.setdefault(r, L)
    assert broken, "an under-sized restriction never broke the lemma"


# --- Steps 41-42 -----------------------------------------------------------

def test_reduced_sum_equals_the_full_sum(locs):
    for f in locs:
        for tn in TENANTS:
            full, red = DEN.pi_k(f, tn), RD.pi_k_reduced(f, tn)
            assert set(full) == set(red)
            for k in full:
                assert full[k] == red[k], f"{f} {tn} k={k}"


def test_reduced_values_stay_exact(locs):
    for f in locs[:6]:
        for tn in TENANTS:
            assert all(isinstance(v, Fraction)
                       for v in RD.pi_k_reduced(f, tn).values())


def test_class_weights_sum_to_one_per_level(locs):
    for f in locs:
        for tn in TENANTS:
            for k, classes in RD.reduced_classes(f, tn).items():
                assert sum(classes.values()) == 1, f"{f} {tn} k={k}"


def test_classes_are_bounded_by_two_to_the_R_C(locs):
    for f in locs:
        for tn in TENANTS:
            bound = 2 ** len(RD.R_chain(f, tn))
            for classes in RD.reduced_classes(f, tn).values():
                assert len(classes) <= bound


# --- Step 43 ---------------------------------------------------------------

def test_reduction_is_a_reduction(locs):
    for f in locs:
        for tn in TENANTS:
            states = sum(len(c) for c in D.load_omega(f).values())
            classes = sum(len(c) for c in RD.reduced_classes(f, tn).values())
            assert classes <= states


def test_reduction_is_weakest_where_exposure_exists(locs):
    """An honest limitation: the saving is smallest where it would help most."""
    exposed, plain = [], []
    for f in locs:
        for tn in TENANTS:
            states = sum(len(c) for c in D.load_omega(f).values())
            classes = sum(len(c) for c in RD.reduced_classes(f, tn).values())
            (exposed if any(DEN.pi_k(f, tn).values()) else plain).append(
                states / classes)
    assert sum(exposed) / len(exposed) < sum(plain) / len(plain)
