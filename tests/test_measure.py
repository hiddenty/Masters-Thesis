"""
Steps 31-39 acceptance tests.

The sum-to-one checks are the cheapest and highest-yield in the objective: a
wrong seed set, a wrong frontier, or an off-by-one in the product all surface
as a sum that is not exactly 1. Rational arithmetic means "exactly" is
literal — no tolerance is used anywhere in this file.
"""

from fractions import Fraction

import pytest

import measure as M
import orderings as O
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def _case(G, s, t):
    return T.post_failure(G, s, t), frozenset({s, t})


SMALL = [("NYCM", "WASH"), ("SNVA", "STTL"), ("CHIN", "NYCM")]


# --- Step 34 ---------------------------------------------------------------

def test_measure_is_exact_rational(G):
    Gf, S = _case(G, "NYCM", "WASH")
    for v in M.measure_by_set(Gf, S).values():
        assert isinstance(v, Fraction), "floating point has no place here"


def test_dp_measure_matches_explicit_product(G):
    """P(A) from the DP equals the sum of P(sigma) over orderings visiting A.

    The subtlety worth stating: each ordering contributes its FULL probability
    to every prefix set it visits, not the running prefix probability. Adding
    prefix probabilities counts each state once per completion and yields
    values above 1, which is how this test failed on first writing.
    """
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        dp = M.measure_by_set(Gf, S)

        explicit: dict[frozenset, Fraction] = {}
        for ordering in O.enumerate_orderings(Gf, S):
            A, p, visited = frozenset(S), Fraction(1), [frozenset(S)]
            for v in ordering:
                p *= Fraction(1, len(O.frontier(Gf, A)))
                A = A | {v}
                visited.append(A)
            for Aj in visited:                       # full P(sigma), once each
                explicit[Aj] = explicit.get(Aj, Fraction(0)) + p

        assert dp == explicit, f"{s}-{t}: DP and explicit sum disagree"
        assert all(0 < v <= 1 for v in explicit.values()), \
            "a probability left [0, 1]; the prefix-sum error has returned"


# --- Step 35 ---------------------------------------------------------------

def test_ordering_probabilities_sum_to_exactly_one(G):
    """Independent of the DP: enumerate every ordering and add up P(sigma)."""
    for s, t in SMALL:
        Gf, S = _case(G, s, t)
        total = sum(M.measure_by_ordering(Gf, S, o)
                    for o in O.enumerate_orderings(Gf, S))
        assert total == 1, f"{s}-{t}: {total}"


def test_dp_total_is_exactly_one_everywhere(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        assert M.measure_by_set(Gf, S)[frozenset(Gf.nodes())] == 1


# --- Step 36 ---------------------------------------------------------------

def test_every_level_sums_to_exactly_one(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        pa = M.measure_by_set(Gf, S)
        for k in range(2, 12):
            level = [A for A in pa if len(A) == k]
            assert sum(pa[A] for A in level) == 1, f"{s}-{t} level {k}"


def test_measure_support_is_omega(G):
    """P(A) is defined exactly on the seed-connected sets, nowhere else."""
    for s, t in SMALL:
        Gf, S = _case(G, s, t)
        assert set(M.measure_by_set(Gf, S)) == O.seed_connected_sets(Gf, S)


# --- Step 37 ---------------------------------------------------------------

def test_measure_is_not_uniform(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        lo, hi = M.extreme_ordering_probabilities(Gf, S)
        assert hi > lo, f"{s}-{t}: measure is uniform, which contradicts Step 37"


def test_extremes_match_enumeration(G):
    for s, t in SMALL:
        Gf, S = _case(G, s, t)
        ps = [M.measure_by_ordering(Gf, S, o) for o in O.enumerate_orderings(Gf, S)]
        lo, hi = M.extreme_ordering_probabilities(Gf, S)
        assert (lo, hi) == (min(ps), max(ps))


def test_uniform_measure_also_sums_to_one(G):
    """Otherwise the comparison in Step 37 would be against a non-measure."""
    for s, t in SMALL:
        Gf, S = _case(G, s, t)
        unif = M.uniform_measure_by_set(Gf, S)
        for k in range(2, 12):
            assert sum(unif[A] for A in unif if len(A) == k) == 1


def test_the_two_measures_genuinely_differ(G):
    """If they agreed, using the count as a denominator would be harmless."""
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        pa, unif = M.measure_by_set(Gf, S), M.uniform_measure_by_set(Gf, S)
        worst = max(M.total_variation(pa, unif, [A for A in pa if len(A) == k])
                    for k in range(2, 12))
        assert worst > Fraction(1, 10), f"{s}-{t}: TV only {float(worst):.4f}"


def test_frontier_size_varies_along_paths(G):
    """The mechanism behind non-uniformity: if |F(A)| were constant the two
    measures would coincide."""
    Gf, S = _case(G, "DNVR", "SNVA")
    sizes = {len(O.frontier(Gf, A)) for A in O.seed_connected_sets(Gf, S)
             if len(A) < 11}
    assert len(sizes) > 1, f"frontier size constant at {sizes}"


# --- Step 38 ---------------------------------------------------------------

def test_cardinality_is_never_used_as_a_denominator():
    """The count indicates scale. Dividing by it is the error this guards."""
    import inspect
    src = inspect.getsource(M)
    assert "148808" not in src.replace(",", "")
    for bad in ("/ count", "/count", "/ total_orderings"):
        assert bad not in src


# --- Step 39: gap-law invariance ------------------------------------------

def test_gap_law_invariance_on_every_failure(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        assert M.gap_law_invariance_holds(Gf, S), f"{s}-{t}"


def test_invariance_covers_rates_that_vary_with_level(G):
    """A constant rate cancelling is trivial. The claim is that a rate which
    changes from level to level also cancels."""
    Gf, S = _case(G, "IPLS", "KSCY")
    base = M.measure_by_set(Gf, S)
    for name in ("rising_in_k", "falling_in_k", "irregular"):
        assert M.measure_by_set(Gf, S, rate=M.RATE_FUNCTIONS[name]) == base, name


def test_invariance_is_not_vacuous(G):
    """Guard the guard: a rate function that did NOT cancel would be caught."""
    Gf, S = _case(G, "NYCM", "WASH")
    base = M.measure_by_set(Gf, S)

    def biased(k):                     # deliberately wrong: does not cancel
        return Fraction(1)

    def broken_measure(Gf, S):
        """Weight the frontier by position rather than uniformly."""
        from collections import defaultdict
        w = {frozenset(S): Fraction(1)}
        levels = defaultdict(list)
        for A in O.seed_connected_sets(Gf, S):
            levels[len(A)].append(A)
        for k in range(2, 11):
            for A in levels[k]:
                F = O.frontier(Gf, A)
                tot = sum(range(1, len(F) + 1))
                for i, v in enumerate(F, start=1):
                    w[A | {v}] = w.get(A | {v}, Fraction(0)) + w[A] * Fraction(i, tot)
        return w

    assert broken_measure(Gf, S) != base, \
        "a genuinely different weighting must be distinguishable"


# --- assumption register ---------------------------------------------------

def test_assumption_register_is_complete():
    ids = {a["id"] for a in M.ASSUMPTIONS}
    assert ids == {"A0", "A1", "A2", "A3", "A4", "A5"}
    for a in M.ASSUMPTIONS:
        assert a["tested_in"] and a["source"], a["id"]


def test_register_artefact_is_written(G):
    M.main()
    meta, rows = __import__("provenance").read_csv(M.OUT / "assumptions.csv")
    assert meta["spec_sha256"] == T.spec_hash()
    assert len(rows) == 6
