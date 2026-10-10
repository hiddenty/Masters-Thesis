"""
Two-set model, groundwork step 2 acceptance tests.

The guard tests are negative on purpose: a guard that has only ever passed has
not been shown to stop anything. The tie tests build a graph with a known tie,
because Abilene has none and a tie detector that never fires is untested.
"""

import shutil

import networkx as nx
import pytest

import install_race as IR
import o3_freeze as F3
import orderings as O
import provenance as P
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


@pytest.fixture(scope="module")
def links():
    return IR.spec_links(T.load_spec())


@pytest.fixture(scope="module")
def pre(links):
    return IR.own_tables(links)


@pytest.fixture(scope="module")
def posts(G, links):
    return {f: IR.own_tables(links, f) for f in T.failure_locations(G)}


# --- 2.1: the guard -------------------------------------------------------

def test_spec_guard_passes_on_the_frozen_spec():
    assert IR.spec_guard() == T.spec_hash()


def test_spec_guard_stops_on_an_edited_spec(tmp_path):
    edited = tmp_path / "topology.yaml"
    shutil.copy(T.SPEC_PATH, edited)
    with open(edited, "a") as f:
        f.write("# one more line\n")
    with pytest.raises(RuntimeError, match="not the spec the testbed was built from"):
        IR.spec_guard(edited)


def test_spec_guard_stops_on_a_testbed_built_from_another_spec(monkeypatch):
    stamps = IR.testbed_stamps()
    first = sorted(stamps)[0]
    stamps[first] = "0" * 64
    monkeypatch.setattr(IR, "testbed_stamps", lambda: stamps)
    with pytest.raises(RuntimeError, match=first):
        IR.spec_guard()


def test_every_testbed_file_is_stamped():
    stamps = IR.testbed_stamps()
    assert len(stamps) == 12            # the lab file and eleven configurations
    assert all(len(h) == 64 for h in stamps.values())


# --- 2.2: the chain and its locators ---------------------------------------

def test_the_chain_is_the_one_the_proposal_names():
    assert [(a, b) for a, b, _ in IR.chain_segments()] == [
        ("LOSA", "SNVA"), ("SNVA", "KSCY"), ("KSCY", "CHIN")]
    assert IR.chain_destinations() == ("SNVA", "KSCY", "CHIN")


def test_locators_come_from_the_configurations(G):
    assert IR.chain_locators(G) == {"SNVA": "fc00:0:9::/48",
                                    "KSCY": "fc00:0:6::/48",
                                    "CHIN": "fc00:0:2::/48"}


# --- 2.4: next-hop sets, and ties ------------------------------------------

SQUARE = (("A", "B", 1), ("B", "C", 1), ("C", "D", 1), ("D", "A", 1))


def test_own_dijkstra_reports_a_known_tie():
    adj = IR.adjacency(SQUARE)
    assert IR.next_hop_sets(adj, "C")["A"] == {"B", "D"}
    assert IR.next_hop_sets(adj, "C")["B"] == {"C"}
    assert IR.ties({"C": IR.next_hop_sets(adj, "C")}) == [("A", "C", ("B", "D"))]


def test_networkx_reports_the_same_tie():
    H = nx.Graph()
    H.add_weighted_edges_from(SQUARE)
    assert IR.next_hop_sets_nx(H, "C") == IR.next_hop_sets(IR.adjacency(SQUARE), "C")


def test_removing_a_link_breaks_the_tie():
    adj = IR.adjacency(SQUARE, failed=("A", "B"))
    assert IR.next_hop_sets(adj, "C")["A"] == {"D"}


def test_the_two_implementations_read_the_same_metrics(G, links):
    """Own reads stated metrics, networkx derives them. The comparison below
    means something only if the two agree."""
    assert {frozenset((a, b)): w for a, b, w in links} == {
        frozenset((u, v)): d["weight"] for u, v, d in G.edges(data=True)}


def test_the_two_implementations_agree_before_and_after_every_failure(G, pre, posts):
    assert pre == IR.nx_tables(G)
    for f, post in posts.items():
        assert post == IR.nx_tables(G, f), f"{f}: implementations disagree"


def test_no_ties_before_or_after_any_failure(pre, posts):
    assert IR.ties(pre) == []
    for f, post in posts.items():
        assert IR.ties(post) == [], f"{f}: equal-cost tie after failure"


def test_every_post_failure_graph_is_connected(links, posts):
    for f in posts:
        adj = IR.adjacency(links, f)
        assert all(len(IR.distances_to(adj, d)) == 11 for d in adj)


# --- 2.5-2.6: U_f against forwarding.py ------------------------------------

def test_affected_sets_agree_with_the_forwarding_module(pre, posts):
    _, rows = P.read_csv(IR.AFFECTED)
    recorded = {(r["failure"], r["destination"]): frozenset(r["affected"].split())
                for r in rows}
    assert len(recorded) == 14 * 11
    for (s, t), post in posts.items():
        for d in post:
            assert IR.affected(pre, post, d) == recorded[(f"{s}-{t}", d)]


def test_install_race_is_the_union_over_chain_destinations(pre, posts):
    for f, post in posts.items():
        U = IR.install_race(pre, post, IR.chain_destinations())
        assert U == frozenset().union(*(IR.affected(pre, post, d)
                                        for d in ("SNVA", "KSCY", "CHIN")))


def test_losa_snva_race_contains_losa(pre, posts):
    U = IR.install_race(pre, posts[("LOSA", "SNVA")], IR.chain_destinations())
    assert "LOSA" in U
    assert U == {"LOSA", "HSTN"}


def test_cost_only_routes_keep_their_next_hop(links, pre, posts):
    for f, post in posts.items():
        for u, d in IR.cost_only(links, f, pre, post, IR.chain_destinations()):
            assert pre[d][u] == post[d][u]
            assert u not in IR.affected(pre, post, d)


# --- the chain-reachable subset ---------------------------------------------

def test_chain_reachable_subset_lies_in_the_race(pre, posts):
    for f, post in posts.items():
        reach = IR.chain_reach(pre, post, f)
        assert reach["reachable"] <= IR.install_race(pre, post, IR.chain_destinations())


def test_chain_reachable_subset_is_nonempty_exactly_on_chain_paths(pre, posts):
    """The proposition in the module docstring, checked at all fourteen."""
    for f, post in posts.items():
        reach = IR.chain_reach(pre, post, f)
        assert bool(reach["reachable"]) == IR.on_pre_failure_path(pre, f), f
        if reach["reachable"]:
            assert reach["plrs"] and reach["plrs"] <= reach["reachable"], f


def test_walk_at_losa_snva(pre, posts):
    """Three installed sets, three outcomes, by hand."""
    f = ("LOSA", "SNVA")
    pre_d = {u: IR.single(s) for u, s in pre["SNVA"].items()}
    post_d = {u: IR.single(s) for u, s in posts[f]["SNVA"].items()}

    out, consulted, _ = IR.walk("LOSA", "SNVA", frozenset(), pre_d, post_d, f)
    assert (out, consulted) == (IR.AT_PLR, ("LOSA",))

    out, _, cycle = IR.walk("LOSA", "SNVA", frozenset({"LOSA"}), pre_d, post_d, f)
    assert out == IR.LOOP and set(cycle) == {"LOSA", "HSTN"}

    out, _, _ = IR.walk("LOSA", "SNVA", frozenset({"LOSA", "HSTN"}), pre_d, post_d, f)
    assert out == IR.DELIVERED


def test_cycles_lie_in_the_post_failure_graph(G, pre, posts):
    for (s, t), post in posts.items():
        Gf = T.post_failure(G, s, t)
        for (_, cycle) in IR.chain_reach(pre, post, (s, t))["cycles"]:
            for a, b in zip(cycle, cycle[1:] + cycle[:1]):
                assert Gf.has_edge(a, b), f"{s}-{t}: {a}->{b} is not a link"


def test_loop_capable_failures_match_objective_two(pre, posts):
    """Objective 2 fixed the seeds as installed; the two-set model lets them
    race. An uninstalled PLR is a sink and lies on no cycle, so the set of
    cycles is the same in both models and so is the set of failures where the
    chain can loop."""
    capable = {f"{s}-{t}" for (s, t), post in posts.items()
               if IR.chain_reach(pre, post, (s, t))["cycles"]}
    assert capable == {f for f, tenant in F3.EXPOSED if tenant == IR.CHAIN_TENANT}


# --- 2.7: state counts ------------------------------------------------------

def test_informed_sets_are_objective_one_omega(G):
    _, rows = P.read_csv(IR.OUT / "ordering_counts.csv")
    omega_total = {r["failure"]: int(r["omega_total"]) for r in rows}
    for s, t in T.failure_locations(G):
        omega = O.seed_connected_sets(T.post_failure(G, s, t), frozenset({s, t}))
        assert len(omega) == omega_total[f"{s}-{t}"]


def test_state_count_formula_matches_explicit_search(G, pre, posts):
    for (s, t), post in posts.items():
        Gf, S = T.post_failure(G, s, t), frozenset({s, t})
        U = IR.install_race(pre, post, IR.chain_destinations())
        omega = O.seed_connected_sets(Gf, S)
        assert len(IR.two_set_states(Gf, S, U)) == IR.two_set_count(omega, U)


def test_installs_never_precede_receipt(G, pre, posts):
    for (s, t), post in posts.items():
        Gf, S = T.post_failure(G, s, t), frozenset({s, t})
        U = IR.install_race(pre, post, IR.chain_destinations())
        assert all(J <= I & U for I, J in IR.two_set_states(Gf, S, U))


def test_projection_onto_the_chain_subset_is_onto(G, pre, posts):
    """Every reduced state is the image of a full one and nothing else is."""
    for (s, t), post in posts.items():
        Gf, S = T.post_failure(G, s, t), frozenset({s, t})
        U = IR.install_race(pre, post, IR.chain_destinations())
        UC = IR.chain_reach(pre, post, (s, t))["reachable"]
        image = {(I, J & UC) for I, J in IR.two_set_states(Gf, S, U)}
        assert image == IR.two_set_states(Gf, S, UC)


# --- 2.8: the artefacts -------------------------------------------------------

def test_main_writes_both_artefacts():
    assert IR.main() == 0
    meta, rows = P.read_csv(IR.OUT / "install_race.csv")
    assert meta["spec_sha256"] == T.spec_hash()
    assert len(rows) == 14
    assert all(r["count_verified"] == "True" for r in rows)

    tex = (IR.OUT / "install_race.tex").read_text()
    assert f"%#!spec_sha256={T.spec_hash()}" in tex
    assert tex.count(r"\\") >= 16       # header rows and fourteen body rows
    assert r"\label{tab:install-race}" in tex


def test_recorded_results(G, links, pre):
    """The numbers reported from step 2, recomputed. If the spec or the walk
    changes, these move and the report must be revisited."""
    got = {}
    for f in T.failure_locations(G):
        r = IR.analyse(G, links, f, pre)
        got[r["failure"]] = (r["U_f_chain"], r["two_set_states"],
                             r["two_set_states_chain"])
    assert got["LOSA-SNVA"] == ("HSTN LOSA", 504, 504)
    assert got["DNVR-KSCY"] == ("DNVR LOSA SNVA", 6480, 912)
    assert got["IPLS-KSCY"] == ("HSTN KSCY", 7592, 682)
    assert got["CHIN-IPLS"] == ("ATLA IPLS", 4320, 536)
    assert got["DNVR-SNVA"] == ("SNVA", 2136, 280)
    assert got["NYCM-WASH"] == ("", 224, 112)
    assert sum(bool(v[0]) for v in got.values()) == 5
