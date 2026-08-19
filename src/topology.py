"""
Step 4 — load and validate the frozen topology specification.

The spec file is the single source of truth. This module is the only route
from the file to a graph object; nothing else parses it.

Run as a script to print a validation report:
    python src/topology.py
"""

from __future__ import annotations

import hashlib
import math
from itertools import permutations
from pathlib import Path

import networkx as nx
import yaml

SPEC_PATH = Path(__file__).resolve().parent.parent / "spec" / "topology.yaml"


def spec_hash(path: Path = SPEC_PATH) -> str:
    """SHA-256 of the spec file. Stamped onto every artefact (Step 5)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_spec(path: Path = SPEC_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def haversine_km(a: tuple[float, float], b: tuple[float, float], radius: float) -> float:
    la1, lo1 = map(math.radians, a)
    la2, lo2 = map(math.radians, b)
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * radius * math.asin(math.sqrt(h))


def derive_metric(spec: dict, u: str, v: str) -> int:
    rule = spec["metric_rule"]
    km = haversine_km(spec["coordinates"][u], spec["coordinates"][v],
                      rule["earth_radius_km"])
    return max(rule["minimum"], round(km / rule["divisor"]))


def load_graph(path: Path = SPEC_PATH, recompute_metrics: bool = True) -> nx.Graph:
    """Build the graph. Metrics are recomputed from coordinates by default, so
    a hand-edited metric value in the file is caught rather than trusted."""
    spec = load_spec(path)
    G = nx.Graph(name=spec["meta"]["name"], spec_sha256=spec_hash(path))
    for node, coord in spec["coordinates"].items():
        G.add_node(node, lat=coord[0], lon=coord[1])
    for link in spec["links"]:
        u, v = link["a"], link["b"]
        metric = derive_metric(spec, u, v) if recompute_metrics else link["metric"]
        G.add_edge(u, v, weight=metric, km=link["km"], stated_metric=link["metric"])
    return G


def count_ecmp_ties(G: nx.Graph) -> list[tuple[str, str, int]]:
    """Ordered pairs with more than one shortest path (Step 9).

    Unreachable pairs are skipped rather than raised on, so that a
    disconnected graph is reported by the Step 7 connectivity check instead of
    crashing this one. A diagnostic that throws a traceback tells you less than
    one that reports which precondition failed.
    """
    out = []
    for u, d in permutations(sorted(G.nodes()), 2):
        try:
            n = len(list(nx.all_shortest_paths(G, u, d, weight="weight")))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        if n > 1:
            out.append((u, d, n))
    return out


def failure_locations(G: nx.Graph) -> list[tuple[str, str]]:
    """The fourteen single-link failures, in canonical order."""
    return sorted(tuple(sorted(e)) for e in G.edges())


def post_failure(G: nx.Graph, u: str, v: str) -> nx.Graph:
    """G minus one link. Copies; never mutates G (Step 11)."""
    H = G.copy()
    H.remove_edge(u, v)
    return H


if __name__ == "__main__":
    spec = load_spec()
    G = load_graph()
    exp = spec["expected"]

    print(f"\nspec        {SPEC_PATH}")
    print(f"sha256      {spec_hash()}")
    print(f"nodes       {G.number_of_nodes()}   edges {G.number_of_edges()}")
    print(f"connected   {nx.is_connected(G)}")
    print(f"bridges     {len(list(nx.bridges(G)))}")
    ties = count_ecmp_ties(G)
    print(f"ecmp ties   {len(ties)}   (across {11 * 10} ordered pairs)")

    drift = [(u, v, d["stated_metric"], d["weight"])
             for u, v, d in G.edges(data=True) if d["stated_metric"] != d["weight"]]
    print(f"metric drift {len(drift)}   (stated vs derived)")
    for u, v, stated, derived in drift:
        print(f"   {u}-{v}: file says {stated}, rule gives {derived}")

    ok = (nx.is_connected(G) == exp["connected"]
          and len(list(nx.bridges(G))) == exp["bridges"]
          and len(ties) == exp["ecmp_ties"]
          and not drift)
    print(f"\n{'Step 4 preconditions met.' if ok else 'PRECONDITIONS FAILED.'}\n")
