"""
Phase 3 and 4 acceptance tests — eligibility and the CV sweep.

Phase 2 varied the delay law at fixed eligibility; Phase 3 varies eligibility at
fixed delay law. The four single-router pairs must be invariant under both, and
the three multi-router pairs must move.
"""

from fractions import Fraction

import pytest

import cvsweep as CS
import density as DEN
import deterministic as DT
import exposure as EX
import mixed as MX
import o1_data as D
import orderings as O
import poset as PS
import topology as T

TENANTS = ("A", "B")
SINGLE = {("ATLA-WASH", "B"), ("CHIN-IPLS", "A"),
          ("IPLS-KSCY", "A"), ("LOSA-SNVA", "A")}
MULTI = {("DNVR-KSCY", "A"), ("DNVR-KSCY", "B"), ("IPLS-KSCY", "B")}


@pytest.fixture(scope="module")
def G():
    return MX._graph()


@pytest.fixture(scope="module")
def locs(G):
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


# --- Step 3.1 --------------------------------------------------------------

def test_poset_frontier_is_contained_in_the_flooding_frontier(G, locs):
    for f in locs:
        Gf, S = MX._graphs(f)[1], frozenset(f.split("-"))
        for A in O.seed_connected_sets(Gf, S):
            if len(A) < G.number_of_nodes():
                assert set(PS.frontier_poset(f, A)) <= set(O.frontier(Gf, A))


def test_poset_frontier_is_strictly_smaller_somewhere(G, locs):
    """If they coincided everywhere the comparison would be empty."""
    strict = any(set(PS.frontier_poset(f, A)) < set(O.frontier(Gf, A))
                 for f in locs
                 for Gf, S in [(MX._graphs(f)[1], frozenset(f.split("-")))]
                 for A in O.seed_connected_sets(Gf, S)
                 if len(A) < G.number_of_nodes())
    assert strict


# --- Step 3.2 --------------------------------------------------------------

def test_poset_counts_reproduce_objective_one(locs):
    for f in locs:
        Gf, S = MX._graphs(f)[1], frozenset(f.split("-"))
        n = sum(1 for _ in PS._enumerate_poset(f, S, 11))
        assert n == O.count_poset_linear_extensions(Gf, S), f


# --- Step 3.3 --------------------------------------------------------------

def test_poset_state_space_is_contained_in_omega(locs):
    for f in locs:
        op, om = PS.omega_poset(f), D.load_omega(f)
        for k in op:
            assert set(op[k]) <= set(om[k]), f"{f} k={k}"


def test_poset_measure_sums_to_exactly_one(locs):
    for f in locs:
        m = PS.measure_poset(f)
        for k, configs in PS.omega_poset(f).items():
            assert sum(m[A] for A in configs) == 1, f"{f} k={k}"


# --- Step 3.4 --------------------------------------------------------------

def test_poset_decomposition_is_an_identity(locs):
    for f in locs:
        for tn in TENANTS:
            m = PS.measure_poset(f)
            p = EX.expected_exposure(f, tn, measure=m,
                                     gap_fn=lambda A, _f=f: PS.gap_poset(_f, A))
            assert p["factorised"] + p["residual"] == p["exact"], (f, tn)


def test_pi_two_agrees_across_models():
    """Level 2 is the seed configuration under both dynamics."""
    for f, tn in SINGLE | MULTI:
        m = PS.measure_poset(f)
        dec = EX.decomposition(f, tn, measure=m,
                               gap_fn=lambda A, _f=f: PS.gap_poset(_f, A))
        assert dec[2]["pi_k"] == 1 == DEN.pi_k(f, tn)[2]


def test_poset_gaps_dominate_pointwise(locs):
    """Fewer competing clocks means longer expected waits."""
    for f in locs:
        m = PS.measure_poset(f)
        dec = EX.decomposition(f, "A", measure=m,
                               gap_fn=lambda A, _f=f: PS.gap_poset(_f, A))
        exp = D.load_gaps(f)
        for k in dec:
            assert dec[k]["E_G_k"] >= exp[k], f"{f} k={k}"


# --- the separation of the two effects -------------------------------------

def _poset_exposure(f, tn):
    m = PS.measure_poset(f)
    return EX.expected_exposure(f, tn, measure=m,
                                gap_fn=lambda A, _f=f: PS.gap_poset(_f, A))["exact"]


def test_single_router_pairs_are_invariant_under_both_perturbations():
    """E[X] = 1/mu under exponential, deterministic and poset dynamics."""
    for f, tn in SINGLE:
        exp = EX.expected_exposure(f, tn)["exact"]
        assert exp == 1
        assert DT.deterministic_exposure(f, tn) == 1
        assert _poset_exposure(f, tn) == 1


def test_multi_router_pairs_move_under_both(locs):
    for f, tn in MULTI:
        exp = EX.expected_exposure(f, tn)["exact"]
        assert DT.deterministic_exposure(f, tn) != exp
        assert _poset_exposure(f, tn) != exp


def test_eligibility_effect_exceeds_the_delay_effect():
    """Getting the ordering model right mattered more than the delay law."""
    d_delay = max(abs(DT.deterministic_exposure(f, tn)
                      - EX.expected_exposure(f, tn)["exact"])
                  / EX.expected_exposure(f, tn)["exact"] for f, tn in MULTI)
    d_elig = max(abs(_poset_exposure(f, tn)
                     - EX.expected_exposure(f, tn)["exact"])
                 / EX.expected_exposure(f, tn)["exact"] for f, tn in MULTI)
    assert d_delay == Fraction(3, 11)
    assert d_elig == Fraction(3, 7)
    assert d_elig > d_delay


# --- Phase 4 ---------------------------------------------------------------

def test_cv_one_reproduces_the_exponential_result():
    for f, tn in sorted(SINGLE | MULTI):
        exp = float(EX.expected_exposure(f, tn)["exact"])
        got = CS.sweep(f, tn, 1.0, 20000)
        assert abs(got - exp) / exp < 0.03, (f, tn, got, exp)


def test_small_cv_approaches_the_deterministic_result():
    """Monotone pairs converge quickly; the re-entry pair converges linearly
    in CV and needs a smaller value to get there."""
    for f, tn in sorted(SINGLE | {("DNVR-KSCY", "A")}):
        det = float(DT.deterministic_exposure(f, tn))
        got = CS.sweep(f, tn, 0.05, 20000)
        assert abs(got - det) / det < 0.05, (f, tn, got, det)


def test_re_entry_pair_converges_linearly_in_cv():
    """The residual at IPLS-KSCY B is finite-CV re-entry, not a bias."""
    det = float(DT.deterministic_exposure("IPLS-KSCY", "B"))
    gaps = [CS.sweep("IPLS-KSCY", "B", cv, 20000) - det for cv in (0.1, 0.05, 0.02)]
    assert all(g > 0 for g in gaps)
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 0.03
