"""The finite checks the proofs of the two-set propositions end in
(docs/o1_two_set_proofs.tex)."""

import pytest

import calibrate as C
import capture_parse as CP
import repairs as RP
import topology as T
import two_set as TS


@pytest.mark.parametrize("failure", C.LOOPING)
def test_lemma_c_the_local_cycle_is_plr_released_and_next_hop_not(failure):
    ctx = TS.context(failure)
    plr, _, n = C.plr_and_next_hop(failure)
    w = C.walk_for(failure)
    assert w.pre[n] == plr                                   # h-(N, d) = P
    assert all(ctx.loops[B]["local"] == int(plr in B and n not in B) for B in ctx.loops)


def test_proposition_5_reach_and_cycles_on_abilene():
    G = T.load_graph()
    reach, looping = [], []
    for s, t in T.failure_locations(G):
        ctx = TS.context(f"{s}-{t}")
        if ctx.R:
            reach.append(ctx.failure)
            assert ctx.plr in ctx.R
        if any(v["any"] for v in ctx.loops.values()):
            looping.append(ctx.failure)
    assert len(reach) == 5 and sorted(looping) == sorted(TS.context(f).failure for f in C.LOOPING)


def test_proposition_8_wrapped_repairs_reach_their_pq_node():
    """Where the PLR's own route to the PQ node crosses the failed link, its
    repair for the PQ node is unwrapped through the same neighbour."""
    G = T.load_graph()
    R = RP.repairs(G)
    crossing = 0
    for (u, d), r in R.items():
        if not r["segments"]:
            continue
        q = r["segments"][0]
        if CP.next_hops(G, q, "weight")[u] == CP.next_hops(G, d, "weight")[u]:
            crossing += 1
            rq = R[(u, q)]
            assert rq["first_hop"] == r["first_hop"] and not rq["segments"]
    assert len(R) == 110 and crossing == 13
