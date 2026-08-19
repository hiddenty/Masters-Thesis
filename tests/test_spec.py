"""
Step 4 acceptance tests.

The last two tests are the important ones: they re-derive 148,808 and 36,159
from the spec file. If someone edits an adjacency or a metric, those numbers
move and the tests fail — which is the whole point of freezing the file.
"""

from collections import defaultdict, deque

import networkx as nx
import pytest

import topology as T


@pytest.fixture(scope="module")
def spec():
    return T.load_spec()


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


# --- Phase 1 preconditions (Steps 6-10) ------------------------------------

def test_size(G, spec):
    assert G.number_of_nodes() == spec["meta"]["nodes"] == 11
    assert G.number_of_edges() == spec["meta"]["links"] == 14


def test_connected(G):
    assert nx.is_connected(G) is True


def test_no_bridges(G):
    assert list(nx.bridges(G)) == []


def test_no_ecmp_ties(G):
    ties = T.count_ecmp_ties(G)
    assert ties == [], f"{len(ties)} equal-cost ties: {ties[:3]}"


def test_metrics_match_the_stated_rule(G):
    """Metrics must be derivable, not hand-entered."""
    drift = [(u, v, d["stated_metric"], d["weight"])
             for u, v, d in G.edges(data=True) if d["stated_metric"] != d["weight"]]
    assert drift == [], f"metric drift: {drift}"


def test_cascade_size(G, spec):
    n = spec["cascade"]["n"]
    assert n == G.number_of_nodes() - 2 == 9


def test_shared_function_is_only_dpi(spec):
    a = {(s["fn"], s["node"]) for s in spec["tenants"]["A"]["chain"]}
    b = {(s["fn"], s["node"]) for s in spec["tenants"]["B"]["chain"]}
    assert a & b == {("DPI", "SNVA")}, "DPI at SNVA must be the only shared function"


def test_tenants_on_distinct_interfaces(spec):
    assert (spec["tenants"]["A"]["shared_node_iface"]
            != spec["tenants"]["B"]["shared_node_iface"])


# --- Enumeration regression (Steps 23-24, 30) ------------------------------

def _count_svo(Gf, seeds):
    """Successive vertex orderings rooted at the seed set. Karp subset DP."""
    nodes = sorted(Gf.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    nbr = {v: frozenset(Gf.neighbors(v)) for v in nodes}
    full = (1 << len(nodes)) - 1
    mask = 0
    for s in seeds:
        mask |= 1 << idx[s]

    layer = {mask: 1}
    for _ in range(len(nodes) - len(seeds)):
        nxt = defaultdict(int)
        for A, count in layer.items():
            present = {nodes[i] for i in range(len(nodes)) if A >> i & 1}
            frontier = sorted(v for v in nodes
                              if not (A >> idx[v] & 1) and nbr[v] & present)
            for v in frontier:
                nxt[A | (1 << idx[v])] += count
        layer = dict(nxt)
    return layer.get(full, 0)


def _count_poset(Gf, seeds):
    """Linear extensions of the BFS level poset: the abandoned model."""
    lvl = {s: 0 for s in seeds}
    q = deque(sorted(seeds))
    while q:
        u = q.popleft()
        for w in sorted(Gf.neighbors(u)):
            if w not in lvl:
                lvl[w] = lvl[u] + 1
                q.append(w)
    preds = {v: frozenset(w for w in Gf.neighbors(v) if lvl[w] == lvl[v] - 1)
             for v in Gf if lvl[v] > 0}
    nodes = sorted(v for v in Gf if lvl[v] > 0)
    idx = {v: i for i, v in enumerate(nodes)}
    full = (1 << len(nodes)) - 1

    layer = {0: 1}
    for _ in range(len(nodes)):
        nxt = defaultdict(int)
        for A, count in layer.items():
            done = {nodes[i] for i in range(len(nodes)) if A >> i & 1} | set(seeds)
            for v in nodes:
                if not (A >> idx[v] & 1) and preds[v] <= done:
                    nxt[A | (1 << idx[v])] += count
        layer = dict(nxt)
    return layer.get(full, 0)


def test_flooding_consistent_total(G, spec):
    total = sum(_count_svo(T.post_failure(G, u, v), {u, v})
                for u, v in T.failure_locations(G))
    assert total == spec["expected"]["flooding_consistent_orderings_total"] == 148808


def test_poset_model_total_and_ratios(G, spec):
    exp = spec["expected"]
    ratios, ts, tp = [], 0, 0
    for u, v in T.failure_locations(G):
        Gf = T.post_failure(G, u, v)
        s, p = _count_svo(Gf, {u, v}), _count_poset(Gf, {u, v})
        ratios.append(s / p)
        ts += s
        tp += p

    assert tp == exp["poset_model_orderings_total"] == 36159
    assert round(ts / tp, 2) == exp["aggregate_ratio"] == 4.12
    assert round(max(ratios), 2) == exp["max_ratio"] == 36.09
    assert round(min(ratios), 2) == exp["min_ratio"] == 1.73
