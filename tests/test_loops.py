"""
Objective 2, Steps 15-23 acceptance tests.

The independent check is test_walk_agrees_with_the_two_router_condition: the
walk-based predicate is compared against Francois and Bonaventure's closed
condition on adjacent pairs, which shares none of its logic.
"""

import pytest

import loops as LP
import mixed as MX
import o1_data as D
import topology as T


@pytest.fixture(scope="module")
def G():
    return MX._graph()


@pytest.fixture(scope="module")
def locs(G):
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


def _sample(f, per_level=3):
    return [A for lvl in D.load_omega(f).values() for A in lvl[:per_level]]


# --- Steps 16-19 -----------------------------------------------------------

def test_walk_terminates(G, locs):
    for f in locs[:4]:
        for A in _sample(f):
            for d in G:
                status, _ = LP.analyse(MX.mixed_graph(f, A, d), d)
                assert set(status) == set(G) - {d}


def test_on_loop_is_a_subset_of_exposed(G, locs):
    for f in locs:
        for A in _sample(f):
            for d in G:
                st = LP.loop_state(f, A, d)
                assert st["on_loop"] <= st["exposed"]


def test_cycles_are_closed(G, locs):
    """Every on-loop router's successor lies on the same cycle."""
    for f in locs:
        for A in _sample(f):
            for d in G:
                st = LP.loop_state(f, A, d)
                g = MX.mixed_graph(f, A, d)
                for cycle in st["cycles"]:
                    for r in cycle:
                        assert g[r] in cycle


def test_unexposed_routers_reach_the_destination(G, locs):
    for f in locs[:4]:
        for A in _sample(f):
            for d in G:
                st = LP.loop_state(f, A, d)
                g = MX.mixed_graph(f, A, d)
                for u in set(G) - {d} - st["exposed"]:
                    cur, hops = u, 0
                    while cur != d:
                        cur = g[cur]
                        hops += 1
                        assert hops <= G.number_of_nodes()


def test_indicator_agrees_with_the_on_loop_set(G, locs):
    for f in locs:
        for A in _sample(f):
            for d in G:
                st = LP.loop_state(f, A, d)
                assert LP.L_d(f, A, d) == int(bool(st["on_loop"]))


# --- Step 20: the independent check ---------------------------------------

def test_walk_agrees_with_the_two_router_condition(G, locs):
    """Shares no logic with analyse(); a closed condition on adjacent pairs."""
    for f in locs:
        for A in _sample(f, per_level=4):
            for d in G:
                st = LP.loop_state(f, A, d)
                walk = {frozenset(c) for c in st["cycles"] if len(c) == 2}
                assert walk == LP.two_router_loops(f, A, d), f"{f} {sorted(A)} {d}"


def test_two_router_condition_finds_something(G, locs):
    """Guards the guard: if it never fired, the agreement would be vacuous."""
    found = sum(len(LP.two_router_loops(f, A, d))
                for f in locs for A in _sample(f) for d in G)
    assert found > 0


# --- Steps 21-22 -----------------------------------------------------------

def test_no_loop_when_converged(G, locs):
    """A converged network has no loop. This boundary is real."""
    full = frozenset(G.nodes())
    for f in locs:
        for d in G:
            assert LP.L_d(f, full, d) == 0


def test_loops_do_occur_at_level_two(G, locs):
    """The seed configuration is loop-capable, contrary to the procedure's
    original Step 22.

    A = S means the two endpoints have installed and nobody else has, which is
    the classic microloop condition rather than the absence of disagreement.
    """
    found = 0
    for f in locs:
        S = frozenset(f.split("-"))
        found += sum(LP.L_d(f, S, d) for d in G)
    assert found > 0, "level 2 produced no loops; the original claim would hold"


def test_all_cycles_are_two_node(G, locs):
    """An enumerated property of this topology, not a modelling simplification.

    The predicate searches for cycles of any length; this records what it
    found.
    """
    lengths = {len(c) for f in locs for A in _sample(f, per_level=4)
               for d in G for c in LP.loop_state(f, A, d)["cycles"]}
    assert lengths <= {2}


# --- Step 23 ---------------------------------------------------------------

def test_loop_capable_pair_count(G, locs):
    """34 of 154 under the tie-free metric rule of Objective 1, Step 4.

    The 21.4% figure in the framing documents was computed under metrics
    carrying four equal-cost ties, which makes the forwarding entry a set and
    the predicate hash-dependent.
    """
    capable = set()
    for f in locs:
        for lvl in D.load_omega(f).values():
            for A in lvl:
                for d in G:
                    if LP.L_d(f, A, d):
                        capable.add((f, d))
    assert len(capable) == 34
    assert len(locs) * G.number_of_nodes() == 154


def test_metric_rule_is_tie_free(G):
    """The precondition the corrected figure depends on."""
    assert T.count_ecmp_ties(G) == []
