"""
Phase 0, Step 0.1 — the frozen baseline, enforced as tests.

The baseline is not a separate file. It is the committed, spec-stamped
artefacts in outputs/, and this module asserts that they still say what the
documents report. Enforcing it here rather than in a one-off JSON means the
check runs on every suite invocation and `git diff` shows any drift directly.

Checkpoint identifiers follow the Phase 0 specification. C11 and C12 are added:
without a spec-hash assertion a checker can pass against artefacts generated
from a different topology, and without manifest verification a regenerated dump
whose content changed would go unnoticed.
"""

from fractions import Fraction

import pytest

import provenance as P
import topology as T

# Table II.7, as published. Exact values, not decimals.
TABLE = {
    ("ATLA-WASH", "B"): (Fraction(1), "-0.04183", "1.04183"),
    ("CHIN-IPLS", "A"): (Fraction(1), "-0.04792", "1.04792"),
    ("DNVR-KSCY", "A"): (Fraction(7, 4), "-0.10359", "1.85359"),
    ("DNVR-KSCY", "B"): (Fraction(7, 4), "-0.10359", "1.85359"),
    ("IPLS-KSCY", "A"): (Fraction(1), "-0.00309", "1.00309"),
    ("IPLS-KSCY", "B"): (Fraction(11, 8), "-0.00992", "1.38492"),
    ("LOSA-SNVA", "A"): (Fraction(1), "+0.07028", "0.92972"),
}
EXPOSED = set(TABLE)


@pytest.fixture(scope="module")
def exposure():
    _, rows = P.read_csv(P.OUTPUTS / "exposure.csv")
    return {(r["failure"], r["tenant"]): r for r in rows}


@pytest.fixture(scope="module")
def pi_k():
    _, rows = P.read_csv(P.OUTPUTS / "pi_k.csv")
    out = {}
    for r in rows:
        out.setdefault((r["failure"], r["tenant"]), {})[int(r["level_k"])] = \
            Fraction(r["pi_k"])
    return out


@pytest.fixture(scope="module")
def gaps():
    _, rows = P.read_csv(P.OUTPUTS / "levels.csv")
    out = {}
    for r in rows:
        out.setdefault(r["failure"], {})[int(r["level_k"])] = \
            Fraction(r["E_G_k_over_mu"])
    return out


# --- C1: the exposed set ---------------------------------------------------

def test_c1_exposed_set_is_exactly_the_seven_pairs(exposure):
    found = {k for k, r in exposure.items() if Fraction(r["exact"]) != 0}
    assert found == EXPOSED


# --- C2: no phantom exposure ----------------------------------------------

def test_c2_unexposed_pairs_are_exactly_zero(exposure):
    """28 pairs exist; only 7 appear in Table II.7. An eighth becoming exposed
    would be invisible in the printed table."""
    assert len(exposure) == 28
    for key, r in exposure.items():
        if key not in EXPOSED:
            assert Fraction(r["exact"]) == 0, key
            assert Fraction(r["factorised"]) == 0
            assert Fraction(r["residual"]) == 0


# --- C3: the decomposition -------------------------------------------------

def test_c3_decomposition_is_an_equality_of_rationals(exposure):
    for key, r in exposure.items():
        fa, re_, ex = (Fraction(r["factorised"]), Fraction(r["residual"]),
                       Fraction(r["exact"]))
        assert fa + re_ == ex, key


# --- C4: exact values, as fractions ---------------------------------------

def test_c4_exact_values_are_the_published_rationals(exposure):
    """A float 0.9999999 would print as '1'. These are compared as Fractions."""
    for key, (want, _, _) in TABLE.items():
        got = Fraction(exposure[key]["exact"])
        assert got == want, f"{key}: {got} != {want}"
        assert isinstance(got, Fraction)


# --- C5: the printed table -------------------------------------------------

def test_c5_factorised_and_residual_to_five_decimals(exposure):
    for key, (_, residual, factorised) in TABLE.items():
        r = exposure[key]
        assert f"{float(Fraction(r['factorised'])):.5f}" == factorised, key
        assert f"{float(Fraction(r['residual'])):+.5f}" == residual, key


# --- C6: the share denominator --------------------------------------------

def test_c6_residual_share_uses_exact_as_denominator(exposure):
    """DNVR-KSCY discriminates: -5.92% against exact, -5.59% against
    factorised."""
    for key in EXPOSED:
        r = exposure[key]
        want = Fraction(r["residual"]) / Fraction(r["exact"])
        # The share is stored rounded to six decimals, so the tolerance must
        # exceed the rounding granularity rather than test float identity.
        assert abs(float(r["residual_share"]) - float(want)) < 1e-6, key

    r = exposure[("DNVR-KSCY", "A")]
    against_factorised = Fraction(r["residual"]) / Fraction(r["factorised"])
    assert abs(float(r["residual_share"]) - float(against_factorised)) > 1e-3


# --- C7: level indexing ----------------------------------------------------

def test_c7_pi_at_the_boundaries(pi_k):
    """pi_2 = 1 exactly and pi_11 = 0. An off-by-one in the level index moves
    both."""
    for key in EXPOSED:
        assert pi_k[key][2] == 1, key
        assert pi_k[key][11] == 0, key


def test_c7_levels_run_two_to_eleven(pi_k):
    for key in EXPOSED:
        assert sorted(pi_k[key]) == list(range(2, 12)), key


# --- C8: the shape ---------------------------------------------------------

def test_c8_pi_is_monotone_decreasing(pi_k):
    """Locks the Objective 2 Deliverable 4 correction against silent reversion."""
    for key in EXPOSED:
        p = pi_k[key]
        assert all(p[k] >= p[k + 1] for k in range(2, 11)), key


# --- C9: the profile, not just the total ----------------------------------

def test_c9_pi_vector_matches_the_published_table(pi_k):
    """A compensating error across two levels could reproduce E[X] while
    getting the profile wrong, and the profile is what later phases compare."""
    published = {
        ("ATLA-WASH", "B"): "1.000 0.667 0.472 0.326 0.238 0.172 0.123 0.081 0.040 0.000",
        ("CHIN-IPLS", "A"): "1.000 0.667 0.472 0.331 0.245 0.182 0.131 0.086 0.043 0.000",
        ("DNVR-KSCY", "A"): "1.000 1.000 0.938 0.826 0.694 0.555 0.426 0.307 0.166 0.000",
        ("DNVR-KSCY", "B"): "1.000 1.000 0.938 0.826 0.694 0.555 0.426 0.307 0.166 0.000",
        ("IPLS-KSCY", "A"): "1.000 0.750 0.575 0.445 0.334 0.242 0.171 0.108 0.054 0.000",
        ("IPLS-KSCY", "B"): "1.000 0.750 0.575 0.477 0.416 0.368 0.336 0.302 0.211 0.000",
        ("LOSA-SNVA", "A"): "1.000 0.667 0.389 0.213 0.116 0.079 0.053 0.035 0.018 0.000",
    }
    # Compared as the table was printed, three decimals, rather than against an
    # arbitrary epsilon. IPLS-KSCY B at k=5 is exactly 0.4775 and prints as
    # 0.477, so any symmetric tolerance near 5e-4 sits on the boundary.
    for key, want in published.items():
        got = " ".join(f"{float(pi_k[key][k]):.3f}" for k in range(2, 12))
        assert got == want, f"{key}\n  got  {got}\n  want {want}"


# --- C10: the temporal layer ----------------------------------------------

def test_c10_expected_gaps_match_objective_one(gaps):
    """Objective 1's harmonic bound, recomputed from the committed artefact."""
    H9 = sum(Fraction(1, i) for i in range(1, 10))
    for failure, g in gaps.items():
        assert sorted(g) == list(range(2, 11)), failure
        assert sum(g.values()) >= H9, failure
        assert g[10] == 1, failure


def test_c10_dnvr_kscy_gap_vector_is_u_shaped(gaps):
    """The vector the deterministic comparison of later phases needs."""
    g = gaps["DNVR-KSCY"]
    assert g[2] == Fraction(1, 4)
    assert g[9] == Fraction(1, 2)
    assert g[10] == 1
    assert g[3] < g[2] and g[3] < g[4], "minimum should be interior, at k=3"


# --- C11: the specification hash ------------------------------------------

def test_c11_every_artefact_carries_the_current_spec_hash():
    """Without this a checker can pass against artefacts from another topology."""
    spec = T.spec_hash()
    for name in ("exposure.csv", "pi_k.csv", "levels.csv", "a1_map.csv"):
        meta, _ = P.read_csv(P.OUTPUTS / name)
        assert meta["spec_sha256"] == spec, name


# --- C12: the manifest -----------------------------------------------------

def test_c12_manifest_verifies():
    ok, problems = P.verify_manifest()
    missing = [p for p in problems if p.startswith("missing")]
    assert not [p for p in problems if p not in missing], problems
