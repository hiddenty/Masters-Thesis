"""
Steps 18-25 acceptance tests.

test_equivalence_lemma is the important one. The subset DP sums over
seed-connected sets; the object of interest is the prefix sets of orderings.
If those two families differ, the DP counts something else. The lemma is
proven on paper and verified here on every failure location.
"""

import networkx as nx
import pytest

import orderings as O
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def _case(G, s, t):
    return T.post_failure(G, s, t), frozenset({s, t})


# --- Step 19 ---------------------------------------------------------------

def test_frontier_excludes_installed_and_includes_only_neighbours(G):
    Gf, S = _case(G, "NYCM", "WASH")
    F = O.frontier(Gf, frozenset(S))
    assert not (set(F) & S)
    for v in F:
        assert set(Gf.neighbors(v)) & S


def test_frontier_of_seed_set_is_the_two_neighbourhoods(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        expect = (set(Gf.neighbors(s)) | set(Gf.neighbors(t))) - S
        assert set(O.frontier(Gf, frozenset(S))) == expect


def test_frontier_is_sorted(G):
    """Canonical order, or the derived dumps stop being reproducible."""
    Gf, S = _case(G, "KSCY", "IPLS")
    F = O.frontier(Gf, frozenset(S))
    assert list(F) == sorted(F)


# --- Step 20 ---------------------------------------------------------------

def test_seed_set_is_seed_connected(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        assert O.is_seed_connected(Gf, frozenset(S), frozenset(S))


def test_orphan_component_is_not_seed_connected(G):
    Gf, S = _case(G, "NYCM", "WASH")
    orphan = frozenset(S) | {"LOSA"}          # not adjacent to either seed
    assert not nx.is_connected(Gf.subgraph(orphan))
    assert not O.is_seed_connected(Gf, orphan, frozenset(S))


# --- Step 21: the equivalence lemma ---------------------------------------

def test_equivalence_lemma(G):
    """reachable prefix set  <=>  seed-connected.

    Prefix sets are collected from the backtracking enumeration; seed-connected
    sets from the predicate. The two collections must be identical.
    """
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)

        prefixes = set()
        for ordering in O.enumerate_orderings(Gf, frozenset(S)):
            A = frozenset(S)
            prefixes.add(A)
            for v in ordering:
                A = A | {v}
                prefixes.add(A)

        predicate = O.seed_connected_sets(Gf, frozenset(S))
        assert prefixes == predicate, (
            f"{s}-{t}: {len(prefixes)} prefixes vs {len(predicate)} predicate sets"
        )


def test_predicate_agrees_with_brute_force_subsets(G):
    """Independent check: filter the whole power set by the predicate."""
    from itertools import combinations
    s, t = "NYCM", "WASH"
    Gf, S = _case(G, s, t)
    others = sorted(set(Gf.nodes()) - S)

    brute = set()
    for r in range(len(others) + 1):
        for extra in combinations(others, r):
            A = frozenset(S) | frozenset(extra)
            if O.is_seed_connected(Gf, A, frozenset(S)):
                brute.add(A)

    assert brute == O.seed_connected_sets(Gf, frozenset(S))


# --- Step 22 ---------------------------------------------------------------

def test_no_dead_ends(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        assert O.frontier_is_never_empty(Gf, frozenset(S))


# --- Steps 23-24 -----------------------------------------------------------

def test_dp_agrees_with_backtracking(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        assert O.count_orderings_dp(Gf, frozenset(S)) == \
            sum(1 for _ in O.enumerate_orderings(Gf, frozenset(S)))


def test_every_ordering_is_valid(G):
    """Re-check the appending condition on emitted orderings, independently
    of the code that generated them."""
    for s, t in list(T.failure_locations(G))[:3]:
        Gf, S = _case(G, s, t)
        for ordering in O.enumerate_orderings(Gf, frozenset(S)):
            A = set(S)
            for v in ordering:
                assert set(Gf.neighbors(v)) & A, f"{v} appended with no neighbour in A"
                A.add(v)
            assert A == set(Gf.nodes())


def test_orderings_have_length_n(G):
    for s, t in list(T.failure_locations(G))[:3]:
        Gf, S = _case(G, s, t)
        for ordering in O.enumerate_orderings(Gf, frozenset(S)):
            assert len(ordering) == 9 == G.number_of_nodes() - 2


def test_enumeration_is_deterministic(G):
    """Two runs give identical sequences, or derived/ is not regenerable."""
    Gf, S = _case(G, "SNVA", "DNVR")
    a = list(O.enumerate_orderings(Gf, frozenset(S)))
    b = list(O.enumerate_orderings(Gf, frozenset(S)))
    assert a == b


def test_totals_match_the_spec(G):
    spec = T.load_spec()
    flood = poset = 0
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        flood += O.count_orderings_dp(Gf, frozenset(S))
        poset += O.count_poset_linear_extensions(Gf, frozenset(S))
    assert flood == spec["expected"]["flooding_consistent_orderings_total"]
    assert poset == spec["expected"]["poset_model_orderings_total"]


# --- Step 25 ---------------------------------------------------------------

def test_omega_endpoints(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        omega = O.omega_by_level(Gf, frozenset(S))
        assert sorted(omega) == list(range(2, 12)), "levels run k = 2 .. 11"
        assert omega[2] == [frozenset(S)], "level 2 is the seed set alone"
        assert len(omega[11]) == 1, "level 11 is the whole vertex set"


def test_omega_sizes_are_bounded_by_the_power_set(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        omega = O.omega_by_level(Gf, frozenset(S))
        assert sum(len(v) for v in omega.values()) <= 2 ** 11


def test_omega_members_are_seed_connected(G):
    for s, t in T.failure_locations(G):
        Gf, S = _case(G, s, t)
        for level in O.omega_by_level(Gf, frozenset(S)).values():
            for A in level:
                assert O.is_seed_connected(Gf, A, frozenset(S))
