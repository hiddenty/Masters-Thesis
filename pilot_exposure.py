"""Steps 6 and 7 of the Phase 3 parse guide.

Builds pre- and post-failure next hops from the frozen-spec graph, checks
them against what the DNVR-KSCY pilot traces showed, then computes
trace-derived exposure for the two DPI->NAT segments and compares it with
the values already checked by hand.

Run from the repository root:

    python pilot_exposure.py

The first run lists the topology module's functions and stops, because
load_graph() below is not filled in yet. Fill it in and run again.
"""
import inspect
import ipaddress
import numbers
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import networkx as nx  # noqa: E402

from capture_parse import (EPOCH, failed_subnet, find_t0, fmt_ms,  # noqa: E402
                           installs, next_hops, parse_lines, segment_exposure)

WEIGHT = "weight"  # edge attribute holding the IS-IS metric; None means detect it


def load_graph(T):
    """Return the frozen-spec graph, built the way the O2 code builds it.

    Replace the body with that call, for example: return T.build_graph()
    """
    return T.load_graph()


FAILED = ("DNVR", "KSCY")
FAILING_NODE, FAILED_IFACE = "DNVR", "eth6"
CAPTURE = ROOT / "capture" / "pilot-2026-09-25-DNVR-KSCY"
SEGMENTS = [("A", "SNVA", "KSCY", "fc00:0:6::/48"),   # DPI -> NAT, tenant A
            ("B", "SNVA", "IPLS", "fc00:0:5::/48")]   # DPI -> NAT, tenant B
STAMPED_SPEC = "c9731ff146e1990eb2f1ee6486b11af9126eb852dd55e7ba665b123b818eebc7"

# Next hops the pilot showed: install interfaces (DNVR eth7, SNVA eth12,
# LOSA eth10), the eth6 deletions at DNVR, LOSA's steady-state route via
# SNVA, and SNVA's two-edge pre-failure path. The spec must agree.
OBSERVED = {"pre": {"SNVA": "DNVR", "DNVR": "KSCY", "LOSA": "SNVA"},
            "post": {"SNVA": "LOSA", "DNVR": "SNVA", "LOSA": "HSTN"}}

# (trial, tenant) -> (loop_us, drop_us), from the pilot lines checked by hand
EXPECTED = {("000", "A"): (0, 126_853), ("000", "B"): (0, 126_835),
            ("001", "A"): (2_902, 125_733), ("001", "B"): (2_923, 125_689)}

NEEDED = {"DNVR", "KSCY", "SNVA", "LOSA", "HSTN", "IPLS"}


def topology_module():
    try:
        import provenance as P
    except ImportError as exc:
        sys.exit(f"cannot import provenance from src/: {exc}")
    T = getattr(P, "T", None)
    if T is None:
        sys.exit("provenance has no module-level T; import the topology module in load_graph() instead")
    return T


def list_functions(T):
    print(f"load_graph() is not filled in. The topology module is {T.__name__} ({T.__file__}).")
    print("Its public functions:")
    for name, obj in sorted(vars(T).items()):
        if inspect.isfunction(obj) and not name.startswith("_") and obj.__module__ == T.__name__:
            print(f"  {name}{inspect.signature(obj)}")
    print("Make load_graph() return the graph the O2 code uses, then run again.")


def check_graph(G):
    if not isinstance(G, nx.Graph):
        sys.exit(f"load_graph() returned {type(G).__name__}, not a networkx graph")
    if G.is_multigraph():
        sys.exit("load_graph() returned a multigraph; next_hops needs a simple graph")
    if G.is_directed():
        one_way = [(u, v) for u, v in G.edges if not G.has_edge(v, u)]
        if one_way:
            sys.exit(f"directed graph with one-way edges, for example {one_way[:3]}")
        G = G.to_undirected()
    if not NEEDED <= set(G.nodes):
        upper = {n: str(n).upper() for n in G.nodes}
        if NEEDED <= set(upper.values()):
            G = nx.relabel_nodes(G, upper)
            print("relabelled graph nodes to upper case to match the capture labels")
        else:
            sys.exit(f"graph nodes don't match the capture labels: {sorted(map(str, G.nodes))}")
    return G


def pick_weight(G):
    if WEIGHT is not None:
        missing = [e for e in G.edges if WEIGHT not in G.edges[e]]
        if missing:
            sys.exit(f"edges without '{WEIGHT}', for example {missing[:3]}")
        return WEIGHT
    common = None
    for e in G.edges:
        numeric = {k for k, v in G.edges[e].items()
                   if isinstance(v, numbers.Real) and not isinstance(v, bool)}
        common = numeric if common is None else common & numeric
    if common and len(common) == 1:
        return common.pop()
    sys.exit(f"can't tell which edge attribute is the metric (numeric on every edge: "
             f"{sorted(common or [])}); set WEIGHT at the top of this file")


def check_spec(T):
    spec_hash = getattr(T, "spec_hash", None)
    if not callable(spec_hash):
        print("topology module has no spec_hash(); skipping the spec check")
        return
    h = spec_hash()
    if h != STAMPED_SPEC:
        sys.exit(f"spec {h[:12]}... differs from the stamped {STAMPED_SPEC[:12]}...")
    print(f"spec {h[:12]}... matches the stamp")


def check_next_hops(G, G_post, W):
    bad = []
    for dst in ("KSCY", "IPLS"):
        for phase, graph in (("pre", G), ("post", G_post)):
            nh = next_hops(graph, dst, W)
            for v, want in OBSERVED[phase].items():
                if nh.get(v) != want:
                    bad.append(f"{phase}-failure {v} toward {dst}: spec gives {nh.get(v)}, pilot showed {want}")
    if bad:
        print("spec next hops disagree with the pilot:")
        for line in bad:
            print(f"  {line}")
        sys.exit(1)
    print("spec next hops for SNVA, DNVR and LOSA agree with the pilot")


def clock(t_us):
    return (EPOCH + timedelta(microseconds=t_us)).strftime("%H:%M:%S.%f")


def main():
    T = topology_module()
    G = load_graph(T)
    if G is None:
        list_functions(T)
        return 2
    G = check_graph(G)
    W = pick_weight(G)
    print(f"graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, metric attribute '{W}'")
    check_spec(T)
    G_post = G.copy()
    G_post.remove_edge(*FAILED)
    check_next_hops(G, G_post, W)

    all_ok = True
    for trial in ("000", "001"):
        path = CAPTURE / f"{trial}.log"
        with open(path) as fh:
            p = parse_lines(fh.readlines())
        t0 = find_t0(p.events, FAILING_NODE, FAILED_IFACE)
        subnet = failed_subnet(p.events, t0, FAILING_NODE, FAILED_IFACE)
        inst = installs(p.events, t0.t_us, exclude=[subnet] if subnet else [])
        print(f"\ntrial {trial}: t0 {clock(t0.t_us)} UTC ({t0.node} line {t0.lineno}), failed subnet {subnet}")
        for tenant, src, dst, loc in SEGMENTS:
            pfx = ipaddress.IPv6Network(loc)
            t_inst = {n: evs[0].t_us for (n, q), evs in inst.items() if q == pfx}
            try:
                x = segment_exposure(src, dst, next_hops(G, dst, W), next_hops(G_post, dst, W),
                                     t_inst, FAILED, t0.t_us, t0.t_us + 400_000)
            except ValueError as exc:
                sys.exit(f"trial {trial} tenant {tenant}: {exc}\n"
                         f"  check those routers' lines for {loc} in {path}")
            got = (x["loop_us"], x["drop_us"])
            want = EXPECTED[(trial, tenant)]
            verdict = "ok" if got == want else f"EXPECTED loop {fmt_ms(want[0])} drop {fmt_ms(want[1])}"
            all_ok &= got == want
            print(f"{trial} {tenant} loop {fmt_ms(got[0])} ms drop {fmt_ms(got[1])} ms  {verdict}")
            for kind, detail, ta, tb in x["spans"]:
                print(f"    {kind:9} {detail}  +{fmt_ms(ta - t0.t_us)} to +{fmt_ms(tb - t0.t_us)}")

    print("\nall four match the checked values" if all_ok else "\nsome values differ from the checked ones (marked above)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
