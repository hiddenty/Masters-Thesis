"""
Objective 2, Step 3-5 — the loading interface for Objective 1's artefacts.

Every read of an Objective 1 result goes through here. Nothing in Objective 2
opens outputs/ or derived/ directly.

Two properties are enforced rather than assumed.

EXACTNESS. P(A), E[G_k] and phi_k are stored on disk as rational strings
("18121/51840"), so the exactness Objective 1 established survives the round
trip. The loader returns Fraction and refuses float. A single float entering
here would make Step 47's identity hold only to tolerance, and the point of
that identity is that it holds exactly.

FIDELITY. What is on disk must equal what the code produces. verify_roundtrip()
recomputes the measure from the specification and requires exact agreement with
the loaded values. A stale artefact that happens to be well-formed would
otherwise pass unnoticed.
"""

from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import provenance as P
import topology as T

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
DERIVED = ROOT / "derived"


def _key(state: str) -> frozenset[str]:
    return frozenset(state.split())


def _exact(value: str, where: str) -> Fraction:
    """Parse a rational string. Refuse anything that has been through float."""
    if "." in value or "e" in value.lower():
        raise ValueError(
            f"{where}: '{value}' is a decimal, not a rational. Objective 1's "
            f"exactness has been lost in serialisation; regenerate the artefact."
        )
    return Fraction(value)


# --- Step 3: the ordering layer -------------------------------------------

@lru_cache(maxsize=None)
def load_measure(failure: str) -> dict[frozenset[str], Fraction]:
    """P(A) for every reachable configuration, as exact rationals."""
    path = DERIVED / f"measure_{failure}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} absent. Per-state P(A) is regenerable and not committed; "
            f"run: python src/measure.py"
        )
    body = json.load(open(path))
    if body.get("_provenance", {}).get("spec_sha256") != T.spec_hash():
        raise ValueError(f"{path.name} was produced from a different specification.")

    return {_key(k): _exact(v, f"{path.name}[{k}]")
            for k, v in body["data"]["measure"].items()}


@lru_cache(maxsize=None)
def load_omega(failure: str) -> dict[int, tuple[frozenset[str], ...]]:
    """Omega_k, the reachable configurations by level.

    Derived from the measure's support rather than read separately: the two
    must agree by construction, and a second source could drift.
    """
    levels: dict[int, list[frozenset[str]]] = defaultdict(list)
    for A in load_measure(failure):
        levels[len(A)].append(A)
    return {k: tuple(sorted(levels[k], key=lambda A: tuple(sorted(A))))
            for k in sorted(levels)}


def measure_by_level(failure: str, k: int) -> dict[frozenset[str], Fraction]:
    m = load_measure(failure)
    return {A: m[A] for A in load_omega(failure)[k]}


# --- Step 4: the forwarding layer -----------------------------------------

@lru_cache(maxsize=None)
def load_repair(failure: str) -> dict[tuple[str, str], dict]:
    """Repair state keyed by (point of local repair, destination)."""
    _, rows = P.read_csv(OUTPUTS / "repair_paths.csv")
    return {(r["plr"], r["destination"]): {
                "path": r["repair_path"].split(),
                "first_hop": r["first_hop"],
                "post_conv_first_hop": r["post_conv_first_hop"],
                "n_segments": int(r["n_segments"]),
                "kind": r["kind"]}
            for r in rows if r["failure"] == failure}


@lru_cache(maxsize=None)
def load_affected(failure: str) -> dict[str, frozenset[str]]:
    """R(d), the per-destination affected set."""
    _, rows = P.read_csv(OUTPUTS / "affected_sets.csv")
    return {r["destination"]: frozenset(r["affected"].split())
            for r in rows if r["failure"] == failure}


# --- Step 5: the gap layer -------------------------------------------------

@lru_cache(maxsize=None)
def load_gaps(failure: str) -> dict[int, Fraction]:
    """E[G_k] in units of 1/mu, as exact rationals."""
    _, rows = P.read_csv(OUTPUTS / "levels.csv")
    return {int(r["level_k"]): _exact(r["E_G_k_over_mu"], "levels.csv")
            for r in rows if r["failure"] == failure}


@lru_cache(maxsize=None)
def load_occupancy(failure: str) -> dict[int, Fraction]:
    """phi_k, the semi-Markov level occupancy."""
    _, rows = P.read_csv(OUTPUTS / "levels.csv")
    return {int(r["level_k"]): _exact(r["phi_k"], "levels.csv")
            for r in rows if r["failure"] == failure}


# --- Step 6: the chain specification ---------------------------------------

@lru_cache(maxsize=None)
def load_chains() -> dict[str, list[tuple[str, str]]]:
    """Tenant chains as ordered (function, node) pairs."""
    spec = T.load_spec()
    return {tid: [(s["fn"], s["node"]) for s in t["chain"]]
            for tid, t in spec["tenants"].items()}


def shared_functions() -> set[tuple[str, str]]:
    chains = load_chains()
    ids = sorted(chains)
    common = set(chains[ids[0]])
    for tid in ids[1:]:
        common &= set(chains[tid])
    return common


# --- validation ------------------------------------------------------------

def validate(failure: str) -> list[str]:
    """Checks applied at load, not deferred to the caller."""
    problems = []
    m = load_measure(failure)
    omega = load_omega(failure)
    N = T.load_graph().number_of_nodes()

    for k, states in omega.items():
        total = sum(m[A] for A in states)
        if total != 1:
            problems.append(f"{failure} level {k}: sum P(A) = {total}, not 1")

    if sorted(omega) != list(range(2, N + 1)):
        problems.append(f"{failure}: levels {sorted(omega)}, expected 2..{N}")
    if any(not isinstance(v, Fraction) for v in m.values()):
        problems.append(f"{failure}: non-rational P(A)")
    if any(v <= 0 for v in m.values()):
        problems.append(f"{failure}: non-positive P(A)")

    gaps = load_gaps(failure)
    if sorted(gaps) != list(range(2, N)):
        problems.append(f"{failure}: gap levels {sorted(gaps)}, expected 2..{N - 1}")
    return problems


def verify_roundtrip(failure: str) -> bool:
    """What is on disk must equal what the code produces."""
    import measure as M
    G = T.load_graph()
    s, t = failure.split("-")
    fresh = M.measure_by_set(T.post_failure(G, s, t), frozenset({s, t}))
    return fresh == load_measure(failure)


def main() -> int:
    G = T.load_graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    problems, drift = [], []

    print(f"\n  {'failure':12}{'|Omega|':>9}{'levels':>8}{'sum P':>8}"
          f"{'exact':>8}{'roundtrip':>11}")
    for f in locs:
        p = validate(f)
        rt = verify_roundtrip(f)
        problems += p
        if not rt:
            drift.append(f)
        m, omega = load_measure(f), load_omega(f)
        print(f"  {f:12}{len(m):>9}{len(omega):>8}"
              f"{('yes' if not p else 'NO'):>8}"
              f"{('yes' if all(isinstance(v, Fraction) for v in m.values()) else 'NO'):>8}"
              f"{('yes' if rt else 'NO'):>11}")

    chains = load_chains()
    print(f"\n  chains loaded: {', '.join(sorted(chains))}   "
          f"shared: {sorted(shared_functions())}")
    print(f"  gap layer: E[G_k] and phi_k for {len(load_gaps(locs[0]))} levels")
    print(f"  forwarding layer: {len(load_repair(locs[0]))} repair entries "
          f"at {locs[0]}, R(d) for {len(load_affected(locs[0]))} destinations")

    print()
    for p in problems:
        print(f"  FAIL  {p}")
    for f in drift:
        print(f"  FAIL  {f}: disk disagrees with recomputation")
    if problems or drift:
        return 1
    print("  Objective 1 layers loaded, exact and faithful to recomputation.\n")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
