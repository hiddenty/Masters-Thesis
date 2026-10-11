"""
The two-set solver (src/two_set.py) against every number the approved
specification quotes, and against the propositions it can check exactly.
"""

import math
from fractions import Fraction as Fr

import pytest

import install_race as IR
import o1_data as D
import provenance as P
import topology as T
import two_set as S

LOOPING = ("CHIN-IPLS", "DNVR-KSCY", "IPLS-KSCY", "LOSA-SNVA")


@pytest.fixture(scope="module")
def recorded():
    _, rows = P.read_csv(IR.OUT / "install_race.csv")
    return {r["failure"]: r for r in rows}


# --- the chain ---------------------------------------------------------------

def test_chain_failures_and_plrs_are_the_recorded_ones(recorded):
    assert S.chain_failures() == ("CHIN-IPLS", "DNVR-KSCY", "DNVR-SNVA",
                                  "IPLS-KSCY", "LOSA-SNVA")
    for f in S.chain_failures():
        ctx = S.context(f)
        assert sorted(ctx.R) == recorded[f]["U_f_chain"].split()
        assert ctx.plr == recorded[f]["plr_in_U_f_chain"]


def test_loops_need_the_plr_installed_except_the_remote_one():
    """With the PLR on repair, only DNVR-KSCY's SNVA-LOSA cycle can form."""
    for f in LOOPING:
        ctx = S.context(f)
        for B, kinds in ctx.loops.items():
            if ctx.plr not in B:
                assert kinds["local"] == 0, (f, B)
                assert kinds["remote"] == (f == "DNVR-KSCY" and "SNVA" in B
                                           and "LOSA" not in B), (f, B)


def test_the_converged_state_has_no_loop():
    for f in S.chain_failures():
        ctx = S.context(f)
        assert ctx.loops[ctx.R]["any"] == 0


# --- Proposition 1: the receipt layer --------------------------------------------

@pytest.mark.parametrize("failure", ["LOSA-SNVA", "DNVR-KSCY"])
@pytest.mark.parametrize("kernel", S.KERNELS)
def test_receipt_entry_is_the_receipt_law(failure, kernel):
    ctx = S.context(failure)
    law = S.receipt_law(ctx.Gf, ctx.S, kernel)
    for kappa in S.KAPPAS:
        assert S.receipt_entry(ctx, kernel, kappa) == law, (kernel, kappa)


@pytest.mark.parametrize("failure", ["LOSA-SNVA", "DNVR-KSCY", "NYCM-WASH"])
def test_node_receipt_law_is_the_committed_measure(failure):
    try:
        committed = D.load_measure(failure)
    except FileNotFoundError:
        pytest.skip("derived P(A) not generated; run src/measure.py")
    s, t = failure.split("-")
    assert S.receipt_law(T.post_failure(T.load_graph(), s, t),
                         frozenset((s, t)), "node") == committed


# --- zero-hold exposure ---------------------------------------------------------

@pytest.mark.parametrize("failure", LOOPING)
def test_local_exposure_closed_form(failure):
    """μE[X] = κ + 1/(2(1+κ)) at γ = 0 under the node form, exactly."""
    ctx = S.context(failure)
    for kappa in S.KAPPAS:
        assert S.exposure(ctx, "node", kappa)["local"] == kappa + 1 / (2 * (1 + kappa))


def test_dnvr_kscy_split_is_exact():
    """Table 3, as exact rationals."""
    ctx = S.context("DNVR-KSCY")
    want = {("node", Fr(1, 10)): (Fr(61, 110), Fr(233, 440)),
            ("node", Fr(1)): (Fr(5, 4), Fr(1)),
            ("node", Fr(10)): (Fr(221, 22), Fr(83, 11)),
            ("link", Fr(1, 10)): (Fr(380476944765058446830897, 708414647292378261000000),
                                  Fr(22777810939563603, 43448901136000000)),
            ("link", Fr(1)): (Fr(766288927, 777600000), Fr(1340167, 1600000)),
            ("link", Fr(10)): (Fr(2589246523693, 366235506000),
                               Fr(49641713297, 9274720000))}
    for (kernel, kappa), (loc, rem) in want.items():
        e = S.exposure(ctx, kernel, kappa)
        assert (e["local"], e["remote"]) == (loc, rem), (kernel, kappa)
        assert e["any"] == loc + rem, "the two cycles cannot coexist"


def test_table_3_rounding():
    ctx = S.context("DNVR-KSCY")
    printed = {"node": ((0.555, 0.530, 1.084), (1.250, 1.000, 2.250), (10.045, 7.545, 17.591)),
               "link": ((0.537, 0.524, 1.061), (0.985, 0.838, 1.823), (7.070, 5.352, 12.422))}
    for kernel, rows in printed.items():
        for kappa, row in zip(S.KAPPAS, rows):
            e = S.exposure(ctx, kernel, kappa)
            got = tuple(round(float(e[k]), 3) for k in ("local", "remote", "any"))
            assert got == row, (kernel, kappa, got)


@pytest.mark.parametrize("failure", LOOPING)
def test_origination_lag_closed_form(failure):
    """μE[X] = γμ + κ + e^{-γμ}/(2(1+κ)) under the node form."""
    ctx = S.context(failure)
    for kappa in S.KAPPAS:
        for gamma in (0.5, 1.0, 2.0):
            k = float(kappa)
            want = gamma + k + math.exp(-gamma) / (2 * (1 + k))
            assert math.isclose(S.exposure(ctx, "node", kappa, gamma)["local"],
                                want, rel_tol=1e-12), (kappa, gamma)


def test_the_reviewed_lag_value():
    """1.267/μ at κ = 0.1, γμ = 1 (specification, Section 5)."""
    got = S.exposure(S.context("LOSA-SNVA"), "node", Fr(1, 10), 1.0)["local"]
    assert math.isclose(got, 1.2672179278, abs_tol=5e-11)


def test_link_form_reduction_ranges():
    """Section 5: lower under the link form by less than 3.2% at κ = 0.1, by
    11 to 21% at κ = 1 and by 14 to 30% at κ = 10."""
    bounds = {Fr(1, 10): (0.0, 3.2), Fr(1): (10.5, 21.5), Fr(10): (14.0, 30.0)}
    for kappa, (lo, hi) in bounds.items():
        cuts = []
        for f in LOOPING:
            ctx = S.context(f)
            n = S.exposure(ctx, "node", kappa)["local"]
            l = S.exposure(ctx, "link", kappa)["local"]
            cuts.append(100 * float((n - l) / n))
        assert lo < min(cuts) and max(cuts) < hi, (kappa, cuts)


def test_full_and_lumped_chains_agree():
    """Proposition 6 at κ = 1: installations outside R* change nothing."""
    G = T.load_graph()
    links = IR.spec_links(T.load_spec())
    pre = IR.own_tables(links)
    for failure in ("DNVR-KSCY", "IPLS-KSCY"):
        ctx = S.context(failure)
        f = tuple(failure.split("-"))
        post = IR.own_tables(links, f)
        full = IR.install_race(pre, post, IR.chain_destinations())
        assert full > ctx.R
        memo = {}
        for kernel in S.KERNELS:
            tot = {k: Fr(0) for k in S.KINDS}
            for (I, B), (px, qx) in S.forward(ctx, kernel, Fr(1), R=full).items():
                if B not in memo:
                    memo[B] = S.loop_kinds(f, pre, post, B)
                for k in S.KINDS:
                    if memo[B][k]:
                        tot[k] += px / qx
            assert tot == S.exposure(ctx, kernel, Fr(1)), (failure, kernel)


def test_plr_installs_first_with_the_stated_probability():
    """Proposition 3 at γ = 0: Pr(θ_P < θ_N) = 1 - 1/(2(1+κ)), N the PLR's
    new next hop, exact on the chain."""
    ctx = S.context("LOSA-SNVA")
    plr, nxt = "LOSA", "HSTN"
    for kappa in S.KAPPAS:
        p = sum(px * Fr(1) / qx for (I, B), (px, qx) in S.forward(ctx, "node", kappa).items()
                if plr not in B and nxt not in B)
        assert p == 1 - 1 / (2 * (1 + kappa)), kappa


# --- the hold --------------------------------------------------------------------

@pytest.mark.parametrize("failure", LOOPING + ("DNVR-SNVA",))
def test_zero_hold_is_the_zero_hold_exposure(failure):
    ctx = S.context(failure)
    for kernel in S.KERNELS:
        for kappa in S.KAPPAS:
            for gamma in (0, 1.0):
                z = S.exposure(ctx, kernel, kappa, gamma)
                h = S.exposure_with_hold(ctx, kernel, kappa, gamma, 0.0)
                for k in S.KINDS:
                    assert math.isclose(float(z[k]), h[k], rel_tol=1e-9, abs_tol=1e-12), \
                        (kernel, kappa, gamma, k)


@pytest.mark.parametrize("failure", LOOPING)
def test_hold_closed_form(failure):
    """Section 7.2's expression for the local exposure left after a hold."""
    ctx = S.context(failure)
    for kappa in S.KAPPAS:
        rc = S.RestChain(ctx, "node", kappa, 0)
        for eta in (0.5, 1.0, 3.0, 5.0):
            got = S.exposure_with_hold(ctx, "node", kappa, 0, eta, rc)["local"]
            assert math.isclose(got, S.hold_closed_form(kappa, eta), rel_tol=1e-9), (kappa, eta)


def test_section_7_2_residuals():
    """At κ = 1 a hold of 3/μ leaves 11% and 5/μ leaves 2%; at κ = 10 a hold
    of 5/μ still leaves 61%."""
    z1, z10 = float(Fr(1) + Fr(1, 4)), float(Fr(10) + Fr(1, 22))
    assert round(100 * S.hold_closed_form(1, 3) / z1) == 11
    assert round(100 * S.hold_closed_form(1, 5) / z1) == 2
    assert round(100 * S.hold_closed_form(10, 5) / z10) == 61


def test_the_hold_never_touches_the_remote_cycle():
    ctx = S.context("DNVR-KSCY")
    for kernel in S.KERNELS:
        rc = S.RestChain(ctx, kernel, Fr(1), 0)
        rem = float(S.exposure(ctx, kernel, Fr(1))["remote"])
        for eta in (1.0, 3.0, 5.0):
            assert math.isclose(S.exposure_with_hold(ctx, kernel, Fr(1), 0, eta, rc)["remote"],
                                rem, rel_tol=1e-9)
        assert math.isclose(S.floor(ctx, kernel, Fr(1), 0, "any", rc), rem, rel_tol=1e-9)


def test_floor_is_the_limit_of_long_holds():
    for failure in ("DNVR-KSCY", "LOSA-SNVA"):
        ctx = S.context(failure)
        for gamma in (0, 1.0):
            rc = S.RestChain(ctx, "node", Fr(1), gamma)
            long = S.exposure_with_hold(ctx, "node", Fr(1), gamma, 40.0, rc)["any"]
            assert math.isclose(long, S.floor(ctx, "node", Fr(1), gamma, "any", rc),
                                abs_tol=1e-9)


def test_removable_share_at_dnvr_kscy():
    """51 to 57% across the cases of Table 3 (Section 1 and 7.2)."""
    ctx = S.context("DNVR-KSCY")
    shares = []
    for kernel in S.KERNELS:
        for kappa in S.KAPPAS:
            tot = float(S.exposure(ctx, kernel, kappa)["any"])
            shares.append(100 * (tot - S.floor(ctx, kernel, kappa, 0)) / tot)
    assert round(min(shares)) == 51 and round(max(shares)) == 57, shares


def test_a_hold_removes_everything_where_every_cycle_is_local():
    for failure in ("CHIN-IPLS", "IPLS-KSCY", "LOSA-SNVA"):
        ctx = S.context(failure)
        for kernel in S.KERNELS:
            assert S.floor(ctx, kernel, Fr(1), 0) == 0.0


# --- the earlier document's clock comparison ----------------------------------------

@pytest.mark.parametrize("failure, want", [
    ("SNVA-STTL", (1008, 0.373, 0.554, 18.0, 720.0)),
    ("NYCM-WASH", (1696, 0.418, 0.567, 45.0, 480.0)),
    ("CHIN-NYCM", (1984, 0.453, 0.589, 56.2, 480.0)),   # 0.454 in the document, rounded twice
    ("DNVR-SNVA", (4536, 0.465, 0.641, 93.8, 2501.0)),
])
def test_check4_reproduces(failure, want):
    r = S.ordering_summary(failure)
    got = (r["orderings"], round(r["tv_node"], 3), round(r["tv_link"], 3),
           round(r["maxmin_node"], 1), round(r["maxmin_link"], 1))
    assert got == want
