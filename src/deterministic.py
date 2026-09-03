"""
Phase 2 — the deterministic limit.

The exponential model installs one router per transition, drawn from the
flooding frontier. A deterministic delay law installs an entire hop shell at
once: every router at hop distance h installs at time h.d.

The loop layer is shared. L(A, C) depends on which routers hold which entries
and on nothing temporal, so the same unmodified predicate evaluates both
models. That sharing is what makes the comparison clean.

    python src/deterministic.py

Writes outputs/deterministic.csv.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import networkx as nx

import chains as CH
import density as DEN
import exposure as EX
import mixed as MX
import o1_data as D
import provenance as P
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
TENANTS = ("A", "B")


# --- Step 2.1 --------------------------------------------------------------

def hop_distance(failure: str) -> dict[str, int]:
    """h(v) = min over seeds of unweighted hop distance, post-failure."""
    G = MX._graph()
    s, t = failure.split("-")
    Gf = T.post_failure(G, s, t)
    return {v: min(nx.shortest_path_length(Gf, x, v) for x in (s, t)) for v in Gf}


def trajectory(failure: str) -> list[frozenset[str]]:
    """A_h = S union {v : h(v) <= h}, for h = 0 .. ecc."""
    h = hop_distance(failure)
    ecc = max(h.values())
    return [frozenset(v for v, d in h.items() if d <= k) for k in range(ecc + 1)]


def trajectory_is_admissible(failure: str) -> list[str]:
    """The deterministic path must lie inside the state space Objective 1 built.

    Each A_h is seed-connected by construction, but asserting it is the
    consistency bridge between the two models.
    """
    G = MX._graph()
    S = frozenset(failure.split("-"))
    traj = trajectory(failure)
    omega = {A for lvl in D.load_omega(failure).values() for A in lvl}
    problems = []

    if traj[0] != S:
        problems.append(f"{failure}: A_0 != S")
    if traj[-1] != frozenset(G.nodes()):
        problems.append(f"{failure}: A_ecc != V")
    for k, A in enumerate(traj):
        if A not in omega:
            problems.append(f"{failure}: A_{k} outside Omega")
    return problems


# --- Steps 2.2-2.3 ---------------------------------------------------------

def indicator_sequence(failure: str, tenant: str) -> list[int]:
    """L(A_0), L(A_1), ..., L(A_ecc), from the unmodified Objective 2 predicate."""
    return [CH.L_chain(failure, A, tenant) for A in trajectory(failure)]


def deterministic_exposure(failure: str, tenant: str) -> Fraction:
    """E[X]_det = d . sum over h = 0 .. ecc-1 of L(A_h, C), with d = 1/mu.

    No expectation is required: the trajectory is unique.
    """
    return Fraction(sum(indicator_sequence(failure, tenant)[:-1]))


def governing_set(failure: str, tenant: str) -> list[str]:
    """Routers present in every unexposed configuration."""
    G = MX._graph()
    S = frozenset(failure.split("-"))
    omega = {A for lvl in D.load_omega(failure).values() for A in lvl}
    plain = [A for A in omega if not CH.L_chain(failure, A, tenant)]
    if not plain:
        return []
    return sorted(v for v in set(G) - S if all(v in A for A in plain))


# --- report ----------------------------------------------------------------

def main() -> int:
    G = MX._graph()
    locs = [f"{s}-{t}" for s, t in T.failure_locations(G)]
    problems, rows = [], []

    # Step 2.1
    print("\n  Step 2.1 — hop-complete trajectories\n")
    print(f"  {'failure':12}{'ecc':>5}{'A_0 = S':>9}{'A_ecc = V':>11}"
          f"{'all in Omega':>14}{'shell sizes':>22}")
    for f in locs:
        p = trajectory_is_admissible(f)
        problems += p
        traj = trajectory(f)
        sizes = " ".join(str(len(A)) for A in traj)
        print(f"  {f:12}{len(traj) - 1:>5}{'yes':>9}{'yes':>11}"
              f"{('yes' if not p else 'NO'):>14}{sizes:>22}")

    # Step 2.2
    print("\n  Step 2.2 — chain indicator on the trajectory\n")
    print(f"  {'failure':12}{'ten':>4}{'L(A_0..A_ecc)':>18}{'L(A_0)':>9}"
          f"{'L(A_ecc)':>10}{'pi_2':>7}")
    exposed = []
    for f in locs:
        for tn in TENANTS:
            seq = indicator_sequence(f, tn)
            pi2 = DEN.pi_k(f, tn)[2]
            if seq[-1] != 0:
                problems.append(f"{f} {tn}: L(A_ecc) != 0")
            if seq[0] != int(pi2):
                problems.append(f"{f} {tn}: L(A_0) = {seq[0]} but pi_2 = {pi2}")
            if any(DEN.pi_k(f, tn).values()):
                exposed.append((f, tn))
                print(f"  {f:12}{tn:>4}{''.join(map(str, seq)):>18}"
                      f"{seq[0]:>9}{seq[-1]:>10}{float(pi2):>7.3f}")

    # Step 2.3
    print("\n  Step 2.3 — deterministic exposure, units of 1/mu\n")
    print(f"  {'failure':12}{'ten':>4}{'looped levels':>15}{'E[X] det':>10}"
          f"{'E[X] exp':>10}{'ratio':>8}{'gov set':>16}{'max h':>7}")
    for f, tn in exposed:
        h = hop_distance(f)
        det = deterministic_exposure(f, tn)
        exp = EX.expected_exposure(f, tn)["exact"]
        gov = governing_set(f, tn)
        mh = max(h[v] for v in gov) if gov else None
        seq = indicator_sequence(f, tn)

        # Checkpoint: single-router configurations must give h(v)/mu
        if len(gov) == 1 and det != h[gov[0]]:
            problems.append(f"{f} {tn}: E[X]_det = {det} but h(v) = {h[gov[0]]}")

        print(f"  {f:12}{tn:>4}{sum(seq[:-1]):>15}{float(det):>10.4f}"
              f"{float(exp):>10.4f}{float(det / exp):>8.3f}"
              f"{' '.join(gov):>16}{mh:>7}")
        rows.append({
            "failure": f, "tenant": tn, "ecc": len(seq) - 1,
            "indicator_sequence": "".join(map(str, seq)),
            "looped_levels": sum(seq[:-1]),
            "E_X_det": str(det), "E_X_det_float": float(det),
            "E_X_exp": str(exp), "E_X_exp_float": float(exp),
            "ratio_det_over_exp": round(float(det / exp), 4),
            "governing_set": " ".join(gov), "max_h": mh,
        })

    # Step 2.4
    print("\n  Step 2.4 — total convergence time, units of 1/mu\n")
    print(f"  {'failure':12}{'ecc.d':>8}{'sum E[G_k]':>12}{'ratio':>8}"
          f"{'routers':>9}{'det steps':>11}{'per step':>10}")
    for f in locs:
        ecc = len(trajectory(f)) - 1
        tot = sum(D.load_gaps(f).values())
        n = G.number_of_nodes() - 2
        print(f"  {f:12}{ecc:>8.1f}{float(tot):>12.4f}{ecc / float(tot):>8.3f}"
              f"{n:>9}{ecc:>11}{n / ecc:>10.2f}")
        rows.append({
            "failure": f, "tenant": "-", "ecc": ecc,
            "indicator_sequence": "", "looped_levels": "",
            "E_X_det": "", "E_X_det_float": "",
            "E_X_exp": "", "E_X_exp_float": "",
            "ratio_det_over_exp": "",
            "governing_set": "", "max_h": "",
            "conv_det": ecc, "conv_exp": float(tot),
            "conv_ratio": round(ecc / float(tot), 4),
        })

    P.write_csv(OUT / "deterministic.csv", rows,
                fieldnames=["failure", "tenant", "ecc", "indicator_sequence",
                            "looped_levels", "E_X_det", "E_X_det_float",
                            "E_X_exp", "E_X_exp_float", "ratio_det_over_exp",
                            "governing_set", "max_h", "conv_det", "conv_exp",
                            "conv_ratio"])
    print(f"\n  written  outputs/deterministic.csv\n")
    for p in problems[:10]:
        print(f"  FAIL  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
