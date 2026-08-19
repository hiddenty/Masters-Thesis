"""
Steps 6-10 acceptance tests.

The negative cases matter most: each precondition is shown to FAIL on a graph
that violates it. A check that has never failed has not been shown to work.
"""

import networkx as nx
import pytest

import preconditions as PC
import topology as T


@pytest.fixture(scope="module")
def spec():
    return T.load_spec()


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def _status(checks, fragment):
    return [c["status"] for c in checks if fragment in c["check"]]


# --- positive: the real topology passes everything -------------------------

def test_all_preconditions_pass(G, spec):
    checks = PC.run_checks(G, spec)
    failed = [c for c in checks if c["status"] == "FAIL"]
    assert failed == [], failed


def test_every_step_is_covered(G, spec):
    steps = {c["step"] for c in PC.run_checks(G, spec)}
    assert {6, 7, 8, 9} <= steps, "Steps 6-9 must each produce a row"


def test_main_exits_zero(G):
    assert PC.main() == 0


def test_artefact_is_stamped(G):
    PC.main()
    meta, rows = __import__("provenance").read_csv(PC.ARTEFACT)
    assert meta["spec_sha256"] == T.spec_hash()
    assert len(rows) >= 7 and all(r["status"] == "pass" for r in rows)


# --- negative: each check fires on a graph that violates it ----------------

def test_connectivity_check_fires(spec):
    G = T.load_graph()
    G.remove_edge("NYCM", "WASH")
    G.remove_edge("CHIN", "NYCM")           # isolates NYCM
    assert "FAIL" in _status(PC.run_checks(G, spec), "connected")


def test_bridge_check_fires(spec):
    G = T.load_graph()
    G.remove_edge("NYCM", "WASH")           # leaves CHIN-NYCM a bridge
    assert nx.is_connected(G)
    assert "FAIL" in _status(PC.run_checks(G, spec), "bridges")


def test_ecmp_check_fires(spec):
    """Set one metric equal to the best alternative route, creating a tie.

    The tie value is computed rather than guessed: remove the direct edge,
    measure the shortest remaining path, put the edge back at that cost.
    """
    G = T.load_graph()
    H = G.copy()
    H.remove_edge("IPLS", "ATLA")
    alt = nx.shortest_path_length(H, "IPLS", "ATLA", weight="weight")
    G["IPLS"]["ATLA"]["weight"] = alt

    assert len(T.count_ecmp_ties(G)) > 0, "construction failed to create a tie"
    assert "FAIL" in _status(PC.run_checks(G, spec), "equal-cost")


def test_metric_drift_check_fires(spec):
    G = T.load_graph()
    G["SNVA"]["LOSA"]["stated_metric"] = 999
    assert "FAIL" in _status(PC.run_checks(G, spec), "metric drift")


def test_node_count_check_fires(spec):
    G = T.load_graph()
    G.add_node("PHNX")
    assert "FAIL" in _status(PC.run_checks(G, spec), "node count")


def test_failure_locations_are_canonical(G):
    locs = T.failure_locations(G)
    assert len(locs) == 14
    assert locs == sorted(locs), "failure order must be deterministic"
    assert all(a < b for a, b in locs), "each pair must be sorted internally"
