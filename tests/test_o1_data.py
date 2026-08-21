"""
Objective 2, Steps 3-6 acceptance tests.

Two properties carry the weight: the loader returns exact rationals and refuses
decimals, and what it loads equals what the code recomputes.
"""

import json
from fractions import Fraction

import pytest

import measure as M
import o1_data as D
import orderings as O
import topology as T


@pytest.fixture(scope="module")
def locs():
    return [f"{s}-{t}" for s, t in T.failure_locations(T.load_graph())]


# --- Step 3: exactness -----------------------------------------------------

def test_measure_loads_as_fractions(locs):
    for f in locs:
        m = D.load_measure(f)
        assert m and all(isinstance(v, Fraction) for v in m.values())


def test_loader_refuses_a_decimal():
    """A float on disk means Objective 1's exactness died in serialisation."""
    with pytest.raises(ValueError, match="decimal"):
        D._exact("0.3333333", "test")
    with pytest.raises(ValueError, match="decimal"):
        D._exact("1e-3", "test")
    assert D._exact("18121/51840", "test") == Fraction(18121, 51840)


def test_gaps_and_occupancy_are_exact(locs):
    for f in locs:
        assert all(isinstance(v, Fraction) for v in D.load_gaps(f).values())
        assert all(isinstance(v, Fraction) for v in D.load_occupancy(f).values())


def test_sum_p_is_exactly_one_at_every_level(locs):
    for f in locs:
        for k, states in D.load_omega(f).items():
            m = D.load_measure(f)
            assert sum(m[A] for A in states) == 1, f"{f} level {k}"


def test_occupancy_sums_to_one(locs):
    for f in locs:
        assert sum(D.load_occupancy(f).values()) == 1


# --- fidelity --------------------------------------------------------------

def test_disk_equals_recomputation(locs):
    """A stale artefact that is well-formed would otherwise pass unnoticed."""
    for f in locs:
        assert D.verify_roundtrip(f), f


def test_omega_matches_seed_connected_sets(locs):
    G = T.load_graph()
    for f in locs:
        s, t = f.split("-")
        Gf, S = T.post_failure(G, s, t), frozenset({s, t})
        loaded = {A for level in D.load_omega(f).values() for A in level}
        assert loaded == O.seed_connected_sets(Gf, S), f


def test_loader_rejects_a_foreign_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "spec_hash", lambda *a, **k: "0" * 64)
    monkeypatch.setattr(D.T, "spec_hash", lambda *a, **k: "0" * 64)
    D.load_measure.cache_clear()
    with pytest.raises(ValueError, match="different specification"):
        D.load_measure("NYCM-WASH")
    D.load_measure.cache_clear()


def test_missing_dump_names_the_remedy():
    with pytest.raises(FileNotFoundError, match="python src/measure.py"):
        D.load_measure("NOSUCH-FAILURE")


# --- Steps 4-6 -------------------------------------------------------------

def test_repair_entries_match_objective_one(locs):
    total = sum(len(D.load_repair(f)) for f in locs)
    assert total == 110


def test_affected_sets_bounded_by_four(locs):
    for f in locs:
        assert all(len(R) <= 4 for R in D.load_affected(f).values())


def test_chains_have_four_functions_and_one_shared():
    chains = D.load_chains()
    assert set(chains) == {"A", "B"}
    assert all(len(c) == 4 for c in chains.values())
    assert D.shared_functions() == {("DPI", "SNVA")}


def test_chain_order_is_preserved():
    """The chain is an ordered list; a set would lose the sequence."""
    assert [f for f, _ in D.load_chains()["A"]] == ["FW", "DPI", "NAT", "LB"]


def test_validate_is_clean(locs):
    for f in locs:
        assert D.validate(f) == []


def test_validate_detects_a_broken_normalisation(monkeypatch, locs):
    f = locs[0]
    real = D.load_measure(f)
    broken = dict(real)
    A = next(iter(broken))
    broken[A] = broken[A] + Fraction(1, 3)
    monkeypatch.setattr(D, "load_measure", lambda x: broken)
    monkeypatch.setattr(D, "load_omega",
                        lambda x: {k: tuple(a for a in broken if len(a) == k)
                                   for k in {len(a) for a in broken}})
    assert any("sum P(A)" in p for p in D.validate(f))
