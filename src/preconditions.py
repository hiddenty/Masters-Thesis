"""
Steps 6-10 — Phase 1 topology preconditions.

Runs each precondition, prints a report, and writes the stamped artefact
outputs/preconditions.csv.

The proposal claims three topology properties are load-bearing rather than
decorative. This is the evidence for that claim, and it is the answer to
"why Abilene".

    python src/preconditions.py

Exit 0 if every precondition holds, 1 otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx

import provenance as P
import topology as T

ARTEFACT = Path(__file__).resolve().parent.parent / "outputs" / "preconditions.csv"


def run_checks(G: nx.Graph, spec: dict) -> list[dict]:
    exp = spec["expected"]
    n_pairs = G.number_of_nodes() * (G.number_of_nodes() - 1)

    bridges = list(nx.bridges(G))
    ties = T.count_ecmp_ties(G)
    drift = [(u, v, d["stated_metric"], d["weight"])
             for u, v, d in G.edges(data=True) if d["stated_metric"] != d["weight"]]

    checks = [
        dict(step=6, check="node count",
             expected=spec["meta"]["nodes"], observed=G.number_of_nodes(),
             guards="spec file parsed and complete"),
        dict(step=6, check="link count",
             expected=spec["meta"]["links"], observed=G.number_of_edges(),
             guards="spec file parsed and complete"),
        dict(step=7, check="connected",
             expected=exp["connected"], observed=nx.is_connected(G),
             guards="flooding reaches every node; frontier never empties"),
        dict(step=8, check="bridges",
             expected=exp["bridges"], observed=len(bridges),
             guards="every single-link failure survivable; TI-LFA has a "
                    "post-convergence path; no-dead-end lemma (Step 22)"),
        dict(step=9, check=f"equal-cost ties (of {n_pairs} ordered pairs)",
             expected=exp["ecmp_ties"], observed=len(ties),
             guards="forwarding entry is a single next hop, so the loop "
                    "indicator L(A,C) is deterministic"),
        dict(step=4, check="metric drift (stated vs derived)",
             expected=0, observed=len(drift),
             guards="metrics derived from the stated rule, not hand-entered"),
        dict(step=17, check="cascade size n = N - |S|",
             expected=spec["cascade"]["n"], observed=G.number_of_nodes() - 2,
             guards="ordering runs over the global cascade, not the "
                    "per-destination affected set"),
    ]

    for c in checks:
        c["status"] = "pass" if c["observed"] == c["expected"] else "FAIL"

    # Detail rows only appear when something is wrong, so a clean run stays short.
    for u, v in bridges:
        checks.append(dict(step=8, check=f"bridge detail {u}-{v}", expected="-",
                           observed="bridge", guards="", status="FAIL"))
    for u, d, n in ties[:10]:
        checks.append(dict(step=9, check=f"tie detail {u}->{d}", expected=1,
                           observed=n, guards="", status="FAIL"))
    for u, v, stated, derived in drift:
        checks.append(dict(step=4, check=f"drift detail {u}-{v}", expected=stated,
                           observed=derived, guards="", status="FAIL"))

    return checks


def main() -> int:
    spec = T.load_spec()
    G = T.load_graph()
    checks = run_checks(G, spec)

    width = max(len(c["check"]) for c in checks)
    print(f"\n  spec {T.spec_hash()[:16]}...  {spec['meta']['name']} "
          f"v{spec['meta']['version']}\n")
    print(f"  {'step':<6}{'check':<{width + 2}}{'expected':>10}{'observed':>10}   status")
    for c in checks:
        print(f"  {c['step']:<6}{c['check']:<{width + 2}}"
              f"{str(c['expected']):>10}{str(c['observed']):>10}   {c['status']}")

    failed = [c for c in checks if c["status"] == "FAIL"]
    meta = P.write_csv(ARTEFACT, checks,
                       fieldnames=["step", "check", "expected", "observed",
                                   "status", "guards"])

    print(f"\n  written  {ARTEFACT.relative_to(ARTEFACT.parent.parent)}"
          f"  (stamped {meta['spec_sha256'][:12]}...)")
    if meta["code_dirty"]:
        print("  WARNING  uncommitted changes; commit before citing this table")

    if failed:
        print(f"\n  {len(failed)} precondition(s) FAILED. "
              f"Do not proceed to Phase 2.\n")
        return 1
    print("\n  Phase 1 preconditions met.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
