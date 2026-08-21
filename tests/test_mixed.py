"""
Objective 2, Steps 7-14 acceptance tests.

The two that carry weight: no mixed state contains an edge along the failed
link, and the graph is functional. The first is what distinguishes a microloop
model from a blackhole model; the second is what makes Phase 2 a linear walk.
"""

import networkx as nx
import pytest

import mixed as MX
import o1_data as D
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


@pytest.fixture(scope="module")
def locs(G):
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


def _sample(f, per_level=2):
    """A spread of configurations rather than the full 24,178."""
    out = []
    for level in D.load_omega(f).values():
        out.extend(level[:per_level])
    return out


# --- Steps 8-9 -------------------------------------------------------------

def test_installed_routers_use_post_failure_entries(G, locs):
    for f in locs[:4]:
        _, post, _ = MX.states(f)
        for A in _sample(f):
            for d in G:
                for u in A:
                    if u != d:
                        assert MX.mixed_next_hop(f, A, u, d) == post[d][u]


def test_uninstalled_routers_use_pre_failure_entries(G, locs):
    for f in locs[:4]:
        pre, _, S = MX.states(f)
        s, t = f.split("-")
        for A in _sample(f):
            for d in G:
                for u in set(G) - set(A):
                    if u != d and {u, pre[d][u]} != {s, t}:
                        assert MX.mixed_next_hop(f, A, u, d) == pre[d][u]


# --- Step 10: the branch that cannot fire ---------------------------------

def test_only_the_endpoints_route_over_the_failed_link(G, locs):
    """Why the repair branch is unreachable, checked rather than argued."""
    for f in locs:
        pre, _, _ = MX.states(f)
        s, t = f.split("-")
        users = {u for d in G for u in pre[d] if {u, pre[d][u]} == {s, t}}
        assert users == {s, t}, f


def test_seeds_are_always_installed(locs):
    """Definition 1 of Objective 1, on which the previous test's force rests."""
    for f in locs:
        S = frozenset(f.split("-"))
        for level in D.load_omega(f).values():
            for A in level:
                assert S <= A


def test_repair_branch_is_never_taken(G, locs):
    before = MX.repair_branch_taken
    for f in locs[:6]:
        for A in _sample(f, per_level=3):
            for d in G:
                MX.mixed_graph(f, A, d)
    assert MX.repair_branch_taken == before


def test_no_mixed_state_traverses_the_failed_link(G, locs):
    """The property that separates a microloop model from a blackhole model."""
    for f in locs:
        s, t = f.split("-")
        for A in _sample(f, per_level=3):
            for d in G:
                for u, hop in MX.mixed_graph(f, A, d).items():
                    assert {u, hop} != {s, t}, f"{f} {sorted(A)} {d}: {u}->{hop}"


# --- Step 12: the functional property -------------------------------------

def test_graph_is_functional(G, locs):
    """One out-edge per router, none for the destination."""
    for f in locs[:6]:
        for A in _sample(f, per_level=3):
            for d in G:
                one, none = MX.out_degrees(f, A, d)
                assert one == G.number_of_nodes() - 1 and none == 0


def test_destination_is_terminal(G, locs):
    for f in locs[:4]:
        for A in _sample(f):
            for d in G:
                assert MX.mixed_next_hop(f, A, d, d) is None
                assert d not in MX.mixed_graph(f, A, d)


def test_functional_property_needs_unique_shortest_paths(G):
    """Records the dependency: with a tie the entry is a set, not a router."""
    assert T.count_ecmp_ties(G) == []


# --- Step 13 ---------------------------------------------------------------

def test_every_edge_is_an_adjacency_in_the_believed_graph(G, locs):
    for f in locs[:6]:
        for A in _sample(f, per_level=3):
            for d in G:
                assert MX.is_well_formed(f, A, d) == []


def test_well_formed_detects_a_bad_next_hop(G, locs, monkeypatch):
    """A checker that has only ever passed has not been shown to detect."""
    f = locs[0]
    real = MX.mixed_next_hop
    victim = sorted(set(G) - set(f.split("-")))[0]

    def broken(failure, A, u, d):
        if u == victim and d != victim:
            far = max(G, key=lambda x: 0 if G.has_edge(u, x) or x == u else 1)
            return far
        return real(failure, A, u, d)

    monkeypatch.setattr(MX, "mixed_next_hop", broken)
    A = _sample(f)[3]
    d = next(x for x in G if x != victim)
    assert MX.is_well_formed(f, A, d), "a non-adjacent next hop went undetected"


# --- Step 14: boundaries ---------------------------------------------------

def test_full_configuration_is_the_post_failure_tree(G, locs):
    for f in locs:
        assert all(MX.equals_post_failure_tree(f, d) for d in G), f


def test_seed_configuration_is_the_pre_failure_tree_off_seeds(G, locs):
    for f in locs:
        assert all(MX.equals_pre_failure_tree_off_seeds(f, d) for d in G), f


def test_full_configuration_reaches_the_destination(G, locs):
    """A converged network has no loop; every walk terminates at d."""
    full = frozenset(G.nodes())
    for f in locs:
        for d in G:
            g = MX.mixed_graph(f, full, d)
            for u in g:
                seen, cur = set(), u
                while cur is not None and cur != d:
                    assert cur not in seen, f"{f}: cycle at A=V, destination {d}"
                    seen.add(cur)
                    cur = g.get(cur)
                assert cur == d
