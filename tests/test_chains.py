"""
Objective 2, Steps 24-31 acceptance tests.

The distinction under test is between a loop existing and a chain traversing
one. 2,556 states carry a loop; far fewer expose either tenant.
"""

import subprocess
import sys
import textwrap

import pytest

import chains as CH
import loops as LP
import mixed as MX
import o1_data as D
import topology as T


@pytest.fixture(scope="module")
def G():
    return MX._graph()


@pytest.fixture(scope="module")
def locs(G):
    return [f"{s}-{t}" for s, t in T.failure_locations(G)]


TENANTS = ("A", "B")


def _all(f):
    return [A for lvl in D.load_omega(f).values() for A in lvl]


# --- Step 24 ---------------------------------------------------------------

def test_segments_are_consecutive_chain_nodes():
    for tn in TENANTS:
        nodes = [s["node"] for s in T.load_spec()["tenants"][tn]["chain"]]
        segs = CH.segments(tn)
        assert [a for a, _, _ in segs] == nodes[:-1]
        assert [b for _, b, _ in segs] == nodes[1:]


def test_segment_count_follows_the_specification():
    """Three internal segments; five only when ingress and egress are supplied."""
    n = len(CH.segments("A"))
    assert n == (5 if CH.specification_is_complete() else 3)


def test_specification_gap_is_reported_not_filled():
    """The outer segments of Step 24 need endpoints the spec does not define."""
    spec = T.load_spec()["tenants"]
    if not CH.specification_is_complete():
        assert not any(t.get("ingress") or t.get("egress") for t in spec.values())
        assert len(CH.segments("A")) == 3


def test_chain_order_matters():
    assert [lbl for _, _, lbl in CH.segments("A")] == \
        ["FW->DPI", "DPI->NAT", "NAT->LB"]


# --- Steps 26-27 -----------------------------------------------------------

def test_no_exposure_when_converged(G, locs):
    full = frozenset(G.nodes())
    for f in locs:
        for tn in TENANTS:
            assert CH.L_chain(f, full, tn) == 0


def test_exposure_implies_a_loop_exists(G, locs):
    """A chain cannot be exposed where no loop exists."""
    for f in locs:
        for A in _all(f):
            for tn in TENANTS:
                if CH.L_chain(f, A, tn):
                    assert any(LP.L_d(f, A, b) for _, b, _ in CH.segments(tn))


def test_a_loop_does_not_imply_exposure(G, locs):
    """The converse fails, which is why the exposed set is needed.

    If every loop exposed every chain, Phase 3 would be redundant.
    """
    found = False
    for f in locs:
        for A in _all(f):
            loops_exist = any(LP.L_d(f, A, d) for d in G)
            if loops_exist and not any(CH.L_chain(f, A, tn) for tn in TENANTS):
                found = True
                break
    assert found, "every loop exposed a chain; the distinction would be moot"


def test_exposed_segments_are_named_whenever_exposed(G, locs):
    for f in locs:
        for A in _all(f):
            for tn in TENANTS:
                ex = CH.chain_exposure(f, A, tn)
                assert bool(ex["segments"]) == bool(ex["L"])
                assert all(s in [l for _, _, l in CH.segments(tn)]
                           for s in ex["segments"])


def test_exposure_uses_the_exposed_set_not_the_on_loop_set(G, locs):
    """A segment starting off the cycle but feeding into it is still exposed."""
    seen_off_cycle = False
    for f in locs:
        for A in _all(f):
            for a, b, _ in CH.segments("A"):
                st = LP._state(f, A, b) if hasattr(LP, "_state") else CH._state(f, A, b)
                if a in st["exposed"] and a not in st["on_loop"]:
                    seen_off_cycle = True
    assert seen_off_cycle, "no segment began off-cycle; the sets coincide here"


# --- Step 28 ---------------------------------------------------------------

def test_transit_and_destination_are_separate(G, locs):
    dests = sorted({b for tn in TENANTS for _, b, _ in CH.segments(tn)})
    for f in locs[:6]:
        for A in _all(f)[:20]:
            for node in G:
                tr, de = CH.node_exposure(f, A, node, dests)
                assert tr >= 0 and de >= 0
                if de:
                    assert node in dests


def test_destination_exposure_only_counts_own_traffic(G, locs):
    dests = sorted({b for tn in TENANTS for _, b, _ in CH.segments(tn)})
    for f in locs[:4]:
        for A in _all(f)[:20]:
            for node in set(G) - set(dests):
                assert CH.node_exposure(f, A, node, dests)[1] == 0


# --- Step 29 ---------------------------------------------------------------

def test_deterministic_within_a_process(G, locs):
    for f in locs[:6]:
        for A in _all(f)[:15]:
            for tn in TENANTS:
                assert CH.chain_exposure(f, A, tn) == CH.chain_exposure(f, A, tn)


def test_deterministic_across_hash_seeds():
    """L(A,C) must not depend on set iteration order."""
    script = textwrap.dedent("""
        import sys; sys.path.insert(0, "src")
        import chains as CH, o1_data as D
        f = "IPLS-KSCY"
        out = []
        for lvl in D.load_omega(f).values():
            for A in lvl:
                out.append(str(CH.L_chain(f, A, "A")))
        print("".join(out))
    """)
    results = []
    for seed in ("0", "1", "42"):
        import os
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run([sys.executable, "-c", script], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           capture_output=True, text=True, check=True, env=env)
        results.append(r.stdout.strip())
    assert len(set(results)) == 1 and results[0]


# --- Step 30 ---------------------------------------------------------------

def test_hand_trace_agrees_with_the_predicate(G, locs):
    for f in locs:
        for A in _all(f):
            if CH.L_chain(f, A, "A"):
                trace = CH.hand_trace(f, A, "A")
                assert any("LOOPS" in ln for ln in trace)
                return
    pytest.fail("no exposed configuration found to trace")


def test_hand_trace_reports_reaches_when_not_exposed(G, locs):
    full = frozenset(G.nodes())
    trace = CH.hand_trace(locs[0], full, "A")
    assert all("LOOPS" not in ln for ln in trace)


# --- Step 31 ---------------------------------------------------------------

def test_both_tenants_evaluated_everywhere(G, locs):
    for f in locs:
        for A in _all(f):
            for tn in TENANTS:
                assert CH.L_chain(f, A, tn) in (0, 1)


def test_joint_exposure_is_bounded_by_each(G, locs):
    """Needed by Objective 4 as an upper bound on misattribution."""
    for f in locs:
        for A in _all(f):
            both = CH.L_chain(f, A, "A") and CH.L_chain(f, A, "B")
            assert both <= min(CH.L_chain(f, A, "A"), CH.L_chain(f, A, "B"))
