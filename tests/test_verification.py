"""
Steps 26-27 acceptance tests.

The mutation tests are the point. A verification that agrees with the thing it
verifies proves nothing unless it would disagree with a broken version. Each
one breaks the appending condition in a specific way and requires brute force
to notice.
"""

from itertools import permutations
from math import factorial

import networkx as nx
import pytest

import orderings as O
import topology as T
import verify_enumerator as V


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


@pytest.fixture(scope="module")
def adj():
    return V.adjacency_from_spec()


# --- independence ----------------------------------------------------------

def test_brute_force_adjacency_matches_the_graph(G, adj):
    """Read by a different route; must describe the same graph."""
    assert set(adj) == set(G.nodes())
    for v in G:
        assert adj[v] == set(G.neighbors(v))


def test_brute_force_does_not_call_the_enumerator():
    """Independence is the whole value of Step 26.

    Checked against the compiled bytecode rather than the source text. A text
    grep also matches the docstring, which mentions the very names it is
    looking for — the first version of this test failed on its own prose.
    """
    referenced = set(V.brute_force_count.__code__.co_names)
    forbidden = {"frontier", "is_seed_connected", "seed_connected_sets",
                 "count_orderings_dp", "enumerate_orderings", "O", "orderings"}
    assert not (referenced & forbidden), \
        f"brute force references {referenced & forbidden}; not independent"
    assert referenced & {"permutations"}, "expected a permutation filter"


# --- Step 26 ---------------------------------------------------------------

def test_brute_force_agrees_on_every_failure(G, adj):
    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        assert V.brute_force_count(adj, s, t) == \
            O.count_orderings_dp(Gf, frozenset({s, t}))


def test_brute_force_total(G, adj):
    total = sum(V.brute_force_count(adj, s, t) for s, t in T.failure_locations(G))
    assert total == 148808


def test_brute_force_examines_the_whole_permutation_space(adj):
    """9! candidates, of which only a fraction are admissible."""
    n_others = len(adj) - 2
    assert factorial(n_others) == 362880
    assert V.brute_force_count(adj, "NYCM", "WASH") == 1696
    assert 1696 < factorial(n_others), "admissible set must be a strict subset"


# --- Step 27 ---------------------------------------------------------------

@pytest.mark.parametrize("case", V.hand_computable_cases(),
                         ids=lambda c: f"{c['family']}{c['m']}")
def test_hand_computable_case(case):
    G, S = case["graph"], {case["seed"]}
    assert O.count_orderings_dp(G, frozenset(S)) == case["expected"]
    assert V.brute_force_generic(G, S) == case["expected"]


def test_families_span_the_constraint_range():
    """Path is maximally constrained, complete is unconstrained. Abilene sits
    between and may exercise neither extreme."""
    cases = {c["family"]: c for c in V.hand_computable_cases() if c["m"] == 8}
    assert cases["path"]["expected"] == 1
    assert cases["complete"]["expected"] == factorial(7)
    assert 1 < cases["cycle"]["expected"] < cases["complete"]["expected"]


# --- mutation: would the check catch a broken enumerator? ------------------

def _broken_all_neighbours(G, S):
    """Wrong model: require ALL neighbours present, not at least one.

    Stricter than the BFS-level poset, which requires only the level-(L-1)
    predecessors. On a disconnected seed set nothing can ever start, so this
    returns 0 rather than the poset model's 47.
    """
    adj = {v: set(G.neighbors(v)) for v in G}
    count = 0
    for perm in permutations(sorted(set(G.nodes()) - set(S))):
        present = set(S)
        for v in perm:
            if not adj[v] <= present:
                break
            present.add(v)
        else:
            count += 1
    return count


def _broken_single_seed(G, S):
    """Wrong seed set: root at one endpoint instead of both."""
    return V.brute_force_generic(G, {sorted(S)[0]})


def _broken_no_condition(G, S):
    """No appending condition at all: every permutation admissible."""
    return factorial(G.number_of_nodes() - len(S))


def test_mutation_all_neighbours_is_detected(G):
    s, t = "NYCM", "WASH"
    Gf = T.post_failure(G, s, t)
    assert _broken_all_neighbours(Gf, {s, t}) != O.count_orderings_dp(
        Gf, frozenset({s, t}))


def test_mutation_single_seed_is_detected(G):
    s, t = "NYCM", "WASH"
    Gf = T.post_failure(G, s, t)
    assert _broken_single_seed(Gf, {s, t}) != O.count_orderings_dp(
        Gf, frozenset({s, t}))


def test_mutation_no_condition_is_detected(G):
    s, t = "NYCM", "WASH"
    Gf = T.post_failure(G, s, t)
    assert _broken_no_condition(Gf, {s, t}) == 362880
    assert O.count_orderings_dp(Gf, frozenset({s, t})) == 1696


def test_verification_artefact_is_written_and_clean():
    assert V.main() == 0
    meta, rows = __import__("provenance").read_csv(V.OUT / "verification.csv")
    assert meta["spec_sha256"] == T.spec_hash()
    assert all(r["status"] == "pass" for r in rows)
    assert {int(r["step"]) for r in rows} == {26, 27}
