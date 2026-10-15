"""The neighbour race (src/race.py): the same exposure as the two-set chain,
the same loop time as the forwarding walk on every measured episode, and the
closed forms against a simulation of flooding and installation."""

import math

import numpy as np
import pytest

import calibrate as C
import evaluate as E
import objective3_hold as O3
import race as RC
import two_set as TS

KAPPA = 0.3761319717050847


@pytest.mark.parametrize("kappa", [0.1, 0.376, 0.999999, 1.0, 1.000001, 3.0])
@pytest.mark.parametrize("failure", C.LOOPING)
def test_the_race_is_the_chain(failure, kappa):
    e = TS.exposure(TS.context(failure), "node", kappa)
    a = RC.analytic(failure, "none", 0, kappa, 1.0)
    assert a["local"] == pytest.approx(float(e["local"]), abs=1e-6)
    assert a["remote"] == pytest.approx(float(e["remote"]), abs=1e-6)


@pytest.mark.parametrize("failure", C.LOOPING)
def test_every_chain_loop_state_is_a_pair_mid_race(failure):
    ctx = TS.context(failure)
    for B, kinds in ctx.loops.items():
        for kind in ("local", "remote"):
            racing = any(k == kind and u in B and v not in B for u, v, k in RC.pairs(failure))
            assert kinds[kind] == int(racing)


def test_the_pairs_on_abilene():
    assert {f: [(u, v, k) for u, v, k in RC.pairs(f)] for f in C.LOOPING} == {
        "LOSA-SNVA": [("LOSA", "HSTN", "local")],
        "DNVR-KSCY": [("DNVR", "SNVA", "local"), ("SNVA", "LOSA", "remote")],
        "IPLS-KSCY": [("KSCY", "HSTN", "local")],
        "CHIN-IPLS": [("IPLS", "ATLA", "local")]}


@pytest.fixture(scope="module")
def episodes():
    return C.subsets(C.load())["kept"] + C.subsets(E.load())["kept"]


@pytest.mark.parametrize("algorithm,value", [("none", 0), ("rfc8333", 2.0), ("rfc8333", 7.0),
                                             ("ofib", 1.0), ("ofib", 3.0)])
def test_the_race_is_the_walk_on_every_episode(episodes, algorithm, value):
    """Where an algorithm is a shift of whole installation times (the hold,
    oFIB), the pair sum equals the forwarding walk's loop time."""
    n = 0
    for f in C.LOOPING:
        w, plr = C.walk_for(f), C.plr_and_next_hop(f)[0]
        r = RC.ranks(f)
        for th in RC.thetas(episodes, f):
            moved = {v: th[v] + (value if algorithm == "rfc8333" and v == plr else 0)
                     + (r[v] * value if algorithm == "ofib" else 0) for v in th}
            walk = C.walk_exposure(w, moved)
            race = RC.episode_exposure(f, algorithm, value, th)
            for k in ("local", "remote", "any"):
                assert race[k] == pytest.approx(walk[k], abs=2e-3)
            n += 1
    assert n > 500


def _simulate(failure, kappa, n, rng):
    """Node clock on the post-failure graph: a router hears Exp(λ) after its
    first informed neighbour; installation Exp(μ); μ = 1."""
    Gf = C.post_failure_graph(failure)
    nodes = sorted(Gf)
    ix = {v: i for i, v in enumerate(nodes)}
    ends = set(failure.split("-"))
    E_ = rng.exponential(kappa, (n, len(nodes)))
    R = np.full((n, len(nodes)), np.inf)
    for v in ends:
        R[:, ix[v]] = 0.0
    for _ in nodes:
        for v in nodes:
            if v not in ends:
                R[:, ix[v]] = E_[:, ix[v]] + np.min([R[:, ix[z]] for z in Gf.neighbors(v)], axis=0)
    theta = R + rng.exponential(1.0, R.shape)
    return {v: theta[:, ix[v]] for v in nodes}


@pytest.mark.parametrize("failure", C.LOOPING)
def test_closed_forms_against_simulated_flooding(failure):
    rng = np.random.default_rng(20261015)
    th = _simulate(failure, KAPPA, 200_000, rng)
    for u, v, kind in RC.pairs(failure):
        for s in (0.0, 1.0, 3.0):
            x = np.maximum(th[v] - th[u] - s, 0)
            se = x.std() / math.sqrt(len(x))
            assert abs(x.mean() - RC.RACE[kind](KAPPA, s)) < 4 * se + 1e-4
        assert np.mean(th[v] > th[u]) == pytest.approx(
            RC.p_local(KAPPA) if kind == "local" else RC.p_remote(KAPPA), abs=0.005)


@pytest.mark.parametrize("failure", C.LOOPING)
def test_ofib_acts_on_every_pair(failure):
    r = RC.ranks(failure)
    plr = C.plr_and_next_hop(failure)[0]
    assert r[plr] == max(r.values())
    assert all(r[u] > r[v] for u, v, _ in RC.pairs(failure))


@pytest.mark.parametrize("failure", C.LOOPING)
def test_sr_paths_are_stable_and_loop_free(failure):
    """Every segment of a mover's temporary path leads where it did before
    the failure, at every router it crosses, and the path visits no router
    twice: it is loop-free whatever has installed."""
    w = C.walk_for(failure)
    G, Gf = C.graph(), C.post_failure_graph(failure)
    import capture_parse as CP
    for u in w.movers:
        segs, at, seen = RC.segment_list(failure, u), u, [u]
        for s in segs:
            if ">" in s:
                a, b = s.split(">")
                assert a == at and Gf.has_edge(a, b)
                at = b
                seen.append(b)
                continue
            old, new = CP.next_hops(G, s, "weight"), CP.next_hops(Gf, s, "weight")
            while at != s:
                assert old[at] == new[at]
                at = old[at]
                seen.append(at)
        assert at == w.dst and len(seen) == len(set(seen))


def test_the_hold_design_matches_objective_3():
    mu = 0.43493356607038236
    assert RC.design("rfc8333", KAPPA, mu) == pytest.approx(O3.closed_form_eta(KAPPA, 0.99) / mu, rel=1e-6)
    assert RC.local(KAPPA, 1.7) == pytest.approx(TS.hold_closed_form(KAPPA, 1.7))


def test_the_replay_without_mitigation_is_the_evaluation_record():
    """At zero timer the replay gives the mean loop time step 9b compared
    with the recorded predictions, local, remote and in all."""
    import provenance as P
    _, rows = P.read_csv(C.OUT / "evaluation_results.csv")
    observed = {(r["failure"], r["kind"]): float(r["observed"]) for r in rows if r["set"] == "kept"}
    ev = C.subsets(E.load())["kept"]
    for f in C.LOOPING:
        vals = [RC.episode_exposure(f, "none", 0, th) for th in RC.thetas(ev, f)]
        for kind in ("any", "local", "remote"):
            if (f, kind) in observed:
                assert np.mean([v[kind] for v in vals]) == pytest.approx(observed[(f, kind)], abs=1e-6)
