"""
Objective 3 Phase 0 acceptance tests.

A pre-registration is only worth having if it cannot be quietly revised. The
negative cases perturb the artefacts and require the registration to notice.
"""

from fractions import Fraction
from math import factorial

import pytest

import density as DEN
import deterministic as DT
import exposure as EX
import mixed as MX
import o1_data as D
import o3_freeze as FZ
import orderings as O
import provenance as P


@pytest.fixture(scope="module")
def rows():
    return FZ.registration()


# --- Step 1 ----------------------------------------------------------------

def test_registration_refuses_a_dirty_tree(monkeypatch, capsys):
    monkeypatch.setattr(P, "stamp", lambda: {**P.stamp(), "code_dirty": True})
    monkeypatch.setattr(FZ.P, "stamp", lambda: {"spec_sha256": "x", "seed": 1,
                                                "code_commit": "abc",
                                                "code_dirty": True})
    assert FZ.main() == 1
    assert "dirty tree" in capsys.readouterr().out


# --- Step 2 ----------------------------------------------------------------

def test_registration_covers_the_six_locations(rows):
    scopes = {r["scope"] for r in rows if r["quantity"] == "sum_E_G_k"}
    assert scopes == set(FZ.SIX)


def test_registration_covers_all_seven_exposed_pairs(rows):
    scopes = {r["scope"] for r in rows if r["quantity"] == "E_X"}
    assert scopes == {f"{f} {tn}" for f, tn in FZ.EXPOSED}


def test_every_entry_names_its_artefact(rows):
    for r in rows:
        assert r["artefact"] and r["quantity"] and r["scope"]


def test_registration_agrees_with_live_artefacts(rows):
    assert FZ.verify(rows) == []


def test_verification_detects_an_edited_registration(rows):
    """The whole point: a registration that could be revised is worthless."""
    tampered = [dict(r) for r in rows]
    for r in tampered:
        if r["quantity"] == "E_X":
            r["value"] = "999"
            break
    assert FZ.verify(tampered) != []


def test_verification_detects_a_moved_artefact(rows, monkeypatch):
    monkeypatch.setattr(FZ.EX, "expected_exposure",
                        lambda f, tn, **k: {"exact": Fraction(3),
                                            "residual": Fraction(0),
                                            "factorised": Fraction(3)})
    assert FZ.verify(rows) != []


# --- Step 3 ----------------------------------------------------------------

def test_seven_falsification_conditions():
    fc = FZ.falsification_conditions()
    assert {c["id"] for c in fc} == {f"F{i}" for i in range(1, 8)}


def test_each_condition_states_what_would_refute_it():
    for c in FZ.falsification_conditions():
        assert c["refuted_if"] and c["model_predicts"] and c["null_predicts"]
        assert c["model_predicts"] != c["null_predicts"]


def test_f1_null_rate_is_the_chance_rate(rows):
    """Under unconstrained installs, orderings are uniform on 9!."""
    chance = sum(O.count_orderings_dp(MX._graphs(f)[1], frozenset(f.split("-")))
                 for f in FZ.SIX) / (len(FZ.SIX) * factorial(9))
    assert 0.02 < chance < 0.05
    f1 = next(c for c in FZ.falsification_conditions() if c["id"] == "F1")
    assert f"{chance:.1%}" in f1["null_predicts"]


def test_f4_shape_has_no_free_parameter(rows):
    """E[G_k]/E[G_2] is dimensionless, so mu cancels."""
    for f in FZ.SIX:
        g = D.load_gaps(f)
        ratios = [g[k] / g[2] for k in sorted(g)]
        assert ratios[0] == 1
        assert all(isinstance(r, Fraction) for r in ratios)


def test_f7_ratio_crosses_unity():
    """No rescaling of mu can make the deterministic model both faster and
    slower than the exponential one."""
    ratios = [(len(DT.trajectory(f)) - 1) / float(sum(D.load_gaps(f).values()))
              for f in FZ.SIX]
    assert min(ratios) < 1.0 < max(ratios)


def test_f5_is_falsifiable_by_one_observation():
    """Some level must have pi_k = 0 for the condition to have content."""
    zeros = sum(1 for f, tn in FZ.EXPOSED
                for k, v in DEN.pi_k(f, tn).items() if v == 0)
    assert zeros > 0


# --- Step 4 ----------------------------------------------------------------

def test_campaign_size_matches_the_amendment():
    pw = FZ.simulate_campaign(runs=30)
    assert pw["episodes"] == 180
    assert pw["gaps"] == 1620
    assert pw["mu_estimates"] == 54


def test_simulated_estimator_is_unbiased():
    """The estimator recovers mu = 1 from data generated at mu = 1."""
    pw = FZ.simulate_campaign(runs=200)
    assert abs(pw["mu_mean"] - 1.0) < 0.01


def test_precision_is_reported_before_measuring():
    """A wide interval must not later be mistaken for a null result."""
    pw = FZ.simulate_campaign(runs=200)
    assert 0.01 < pw["mu_rel_se"] < 0.06
    assert pw["min_detectable_slope"] > 0
