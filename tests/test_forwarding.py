"""
Steps 11-17 acceptance tests.

The repair tests check the two properties RFC 9855 requires: the repair path
avoids the failed link and terminates at the destination. The P-space test
checks the shortcut used to compute them.
"""

import networkx as nx
import pytest

import forwarding as F
import topology as T

W = "weight"


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def _uses(path, s, t):
    return any({path[i], path[i + 1]} == {s, t} for i in range(len(path) - 1))


# --- Step 11 ---------------------------------------------------------------

def test_post_failure_does_not_mutate(G):
    before = G.number_of_edges()
    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        assert Gf.number_of_edges() == before - 1
    assert G.number_of_edges() == before, "G was mutated in the loop"


def test_post_failure_stays_connected(G):
    for s, t in T.failure_locations(G):
        assert nx.is_connected(T.post_failure(G, s, t))


# --- Steps 12-13 -----------------------------------------------------------

def test_next_hop_is_a_real_neighbour(G):
    nh = F.next_hops(G)
    for d, table in nh.items():
        for u, hop in table.items():
            assert G.has_edge(u, hop), f"{u}->{hop} is not an edge"


def test_next_hops_follow_shortest_paths(G):
    nh = F.next_hops(G)
    for d in G:
        for u in G:
            if u == d:
                continue
            assert nh[d][u] == nx.shortest_path(G, u, d, weight=W)[1]


def test_affected_set_is_nonempty_somewhere(G):
    pre = F.next_hops(G)
    for s, t in T.failure_locations(G):
        post = F.next_hops(T.post_failure(G, s, t))
        assert any(F.affected_set(pre, post, d) for d in G), \
            f"failure {s}-{t} changes no forwarding entry at all"


def test_affected_set_is_not_the_cascade(G):
    """R(d) is smaller than n almost everywhere — the Step 17 distinction."""
    pre = F.next_hops(G)
    smaller = 0
    for s, t in T.failure_locations(G):
        post = F.next_hops(T.post_failure(G, s, t))
        for d in G:
            if len(F.affected_set(pre, post, d)) < 9:
                smaller += 1
    assert smaller > 0, "if |R(d)| were always 9 the distinction would be moot"


# --- Step 14: TI-LFA -------------------------------------------------------

def test_p_space_shortcut_matches_explicit_path_check(G):
    """dist unchanged  <=>  shortest path avoids the failed link."""
    for s, t in list(T.failure_locations(G))[:4]:
        Gf = T.post_failure(G, s, t)
        shortcut = F.p_space(G, Gf, s)
        explicit = {x for x in G
                    if not _uses(nx.shortest_path(G, s, x, weight=W), s, t)}
        assert shortcut == explicit, f"{s}-{t}"


def test_repair_paths_avoid_the_failed_link_and_reach_the_destination(G):
    checked = 0
    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        for plr, far in ((s, t), (t, s)):
            for d in G:
                if not F.protects(G, plr, d, s, t):
                    continue
                r = F.tilfa_repair(G, Gf, plr, far, d)
                assert not _uses(r["path"], s, t)
                assert r["path"][0] == plr and r["path"][-1] == d
                checked += 1
    assert checked == 110, f"expected 110 protected pairs, got {checked}"


def test_repair_first_hop_equals_post_convergence_first_hop(G):
    """TI-LFA repairs along the post-convergence path, so the PLR forwards as
    if converged from the moment the repair is installed."""
    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        post = F.next_hops(Gf)
        for plr, far in ((s, t), (t, s)):
            for d in G:
                if F.protects(G, plr, d, s, t):
                    assert F.tilfa_repair(G, Gf, plr, far, d)["first_hop"] \
                        == post[d][plr]


def test_no_repair_needs_more_than_one_segment(G):
    """An enumerated property of Abilene, not a general claim."""
    depths = []
    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        for plr, far in ((s, t), (t, s)):
            for d in G:
                if F.protects(G, plr, d, s, t):
                    depths.append(F.tilfa_repair(G, Gf, plr, far, d)["n_segments"])
    assert max(depths) <= 1, f"multi-segment repair found: max {max(depths)}"
    assert depths.count(0) == 76 and depths.count(1) == 34


def _pre_failure_path(table, u, target):
    path = [u]
    while path[-1] != target:
        path.append(table[target][path[-1]])
        assert len(path) <= 12, "forwarding loop in a converged table"
    return path


def test_every_repair_holds_whatever_has_installed(G):
    """A repair consults, after the PLR, the routes from its first hop to the
    PQ node and from the PQ node to the destination (or from the first hop to
    the destination when it needs no segment). If none of those routes
    changes with the failure, the walk is the same under every installed set,
    so the repair cannot loop during convergence. Checked for all 110."""
    pre = F.next_hops(G)
    checked = 0
    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        post = F.next_hops(Gf)
        for plr, far in ((s, t), (t, s)):
            for d in G:
                if not F.protects(G, plr, d, s, t):
                    continue
                r = F.tilfa_repair(G, Gf, plr, far, d)
                legs = ([(r["first_hop"], r["segments"][0]), (r["segments"][0], d)]
                        if r["segments"] else [(r["first_hop"], d)])
                for a, target in legs:
                    if a == target:
                        continue
                    walk = _pre_failure_path(pre, a, target)
                    changed = F.affected_set(pre, post, target)
                    assert not _uses(walk, s, t), (f"{s}-{t}", plr, d, walk)
                    assert not set(walk[:-1]) & changed, (f"{s}-{t}", plr, d, walk)
                checked += 1
    assert checked == 110


def test_the_atla_ipls_repair_goes_through_nycm(G):
    """The repair the all-neighbour P-space got wrong. IPLS is reachable
    without the failed link from HSTN, but the repair goes to WASH, whose
    pre-failure route to IPLS runs back through ATLA."""
    Gf = T.post_failure(G, "ATLA", "IPLS")
    r = F.tilfa_repair(G, Gf, "ATLA", "IPLS", "IPLS")
    assert r["first_hop"] == "WASH"
    assert (r["kind"], r["segments"]) == ("pq_node", ["NYCM"])
    pre = F.next_hops(G)
    assert pre["IPLS"]["WASH"] == "ATLA"


# --- Steps 15-16 -----------------------------------------------------------

def test_seed_set_is_both_endpoints(G):
    for s, t in T.failure_locations(G):
        assert F.seed_set(s, t) == {s, t}


def test_seeds_are_disconnected_at_level_zero(G):
    """Level 0 is two isolated vertices, which is what makes the object
    multi-seed and rules out the single-seed closed form (Step 16)."""
    for s, t in T.failure_locations(G):
        Gf = T.post_failure(G, s, t)
        assert F.seeds_are_disconnected(Gf, s, t)
        assert not nx.is_connected(Gf.subgraph({s, t}))
