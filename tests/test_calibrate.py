"""Step 9's estimators on synthetic episodes with known parameters, and the
pieces that read the campaign's CSVs."""

import heapq
import math

import numpy as np
import pytest

import calibrate as C

FAILS = ("LOSA-SNVA", "DNVR-KSCY", "IPLS-KSCY", "CHIN-IPLS", "DNVR-SNVA", "ATLA-WASH")


def synthetic(failure, lam, mu, delta, form, rng, reflood=0.0, partner_first=False,
              trial_var=0.0, shape=1.0, trial=0):
    """One episode from the two-set model as CSV-like rows, times in us.
    Both endpoints send at 100 ms; with partner_first the peer sends 3 ms
    earlier and the failing endpoint learns of it 0.5 ms later."""
    Gf = C.post_failure_graph(failure)
    s, t = failure.split("-")
    send = {s: 100.0, t: 97.0 if partner_first else 100.0}
    src, rec = dict(send), {}
    heap = []
    if form == "node":
        entry = {}

        def push(v, at):
            for y in Gf[v]:
                if y in send or y in rec:
                    continue
                if y not in entry or at < entry[y]:
                    entry[y] = at
                    heapq.heappush(heap, (at + rng.exponential(1 / lam), y, at))
        for e in (s, t):
            push(e, send[e])
        while heap:
            r, y, at = heapq.heappop(heap)
            if y in rec or entry.get(y) != at:
                continue
            rec[y] = r
            src[y] = r + reflood
            push(y, src[y])
    else:
        def push(v, at):
            for y in Gf[v]:
                if y not in send and y not in rec:
                    heapq.heappush(heap, (at + rng.exponential(1 / lam), y))
        for e in (s, t):
            push(e, send[e])
        while heap:
            r, y = heapq.heappop(heap)
            if y in rec:
                continue
            rec[y] = r
            src[y] = r + reflood
            push(y, src[y])
    info = {v: rec.get(v, send.get(v)) for v in Gf}
    partner = {s: (send[t] + 0.5 if partner_first else None), t: None}
    if partner_first:
        info[s] = min(send[s], partner[s])
    share = rng.gamma(1 / trial_var, trial_var) if trial_var else 1.0
    rows = {}
    for v in Gf:
        excess = share * (rng.exponential(1 / mu) if shape == 1.0 else rng.gamma(shape, 1 / (mu * shape)))
        theta = info[v] + delta + excess
        us = lambda x: "" if x is None else str(int(round(x * 1000)))
        rows[v] = {"router": v, "role": "failing endpoint" if v == s else
                   "peer endpoint" if v == t else "router",
                   "origination_us": us(send.get(v)), "receipt_us": us(rec.get(v)),
                   "reflood_us": us(src[v]) if v in rec else "", "receipt_from": "",
                   "receipt_iface": "", "theta_us": us(theta), "spread_us": "0",
                   "routes_installed": "1", "detection_us": "0" if v == s else "",
                   "regen_us": us(send.get(v)), "t0_late_us": "0",
                   "info_us": us(info[v]) if v in (s, t) else "",
                   "partner_relay_us": us(partner[v]) if v in (s, t) and partner[v] else ""}
    return C.Episode(session=1, position=trial + 1, failure=failure, trial=trial, status="ok",
                     flags=(), stall_ms=1.0, probe_late_ms=None, t0_late_ms=0.0, rows=rows)


def episodes(form, n=40, lam=1.2, mu=0.45, delta=10.8, seed=1, **kw):
    rng = np.random.default_rng(seed)
    return [synthetic(f, lam, mu, delta, form, rng, trial=i, **kw)
            for f in FAILS for i in range(n)]


FIX = C.Fit(hop=0.4, reflood=0.0)


@pytest.mark.parametrize("form", ["node", "link"])
def test_lambda_is_recovered_under_its_own_form(form):
    lam, lo, hi = C.fit_lambda(episodes(form), FIX)[form]
    assert lo < 1.2 < hi
    assert abs(lam - 1.2) / 1.2 < 0.06


def test_the_clock_test_prefers_the_generating_form():
    for form in ("node", "link"):
        r = C.item4(episodes(form, n=60), FIX)
        assert (r["ll"]["node"] > r["ll"]["link"]) == (form == "node"), r["ll"]


def test_rescaled_receipt_gaps_are_unit_exponential_under_the_right_form():
    from scipy import stats
    eps = episodes("node", n=30)
    lam = C.fit_lambda(eps, FIX)["node"][0]
    g = [x for e in eps for x in C.rescaled_gaps(C.receipt_process(e, FIX), lam, "node")]
    assert stats.kstest(g, "expon").pvalue > 0.01


def test_delta_and_mu_are_recovered():
    p = C.fit_installation(episodes("node", n=60), FIX)
    assert abs(p["delta"] - 10.8) < 0.05
    assert p["mu_lo"] < 0.45 < p["mu_hi"]


def test_a_logged_partner_receipt_is_the_endpoints_information_time():
    rng = np.random.default_rng(4)
    ep = synthetic("DNVR-KSCY", 1.2, 0.45, 10.8, "node", rng, partner_first=True)
    info = C.information_times(ep, FIX.hop)
    assert info["DNVR"] == pytest.approx(97.5)
    assert info["KSCY"] == pytest.approx(97.0)


def test_the_shared_trial_factor_is_recovered_from_its_moments():
    eps = episodes("node", n=80, trial_var=0.25, shape=2.5, seed=6)
    p = C.fit_installation(eps, FIX)
    assert 0.15 < p["trial_var"] < 0.35
    assert 1.8 < p["trial_shape"] < 3.5
    assert p["icc"] > 0.1


def test_no_shared_factor_gives_an_intra_class_correlation_near_zero():
    p = C.fit_installation(episodes("node", n=80, seed=7), FIX)
    assert p["icc"] < 0.08


def test_icc_detects_a_shared_effect():
    rng = np.random.default_rng(3)
    none = [rng.exponential(3, 8) for _ in range(200)]
    shared = [rng.exponential(3, 8) + rng.exponential(2) for _ in range(200)]
    assert C.icc_oneway(none)["p"] > 0.01
    assert C.icc_oneway(shared)["icc"] > 0.15 and C.icc_oneway(shared)["p"] < 1e-6


def test_the_walk_finds_the_local_cycle():
    """LOSA, the PLR, installs 2 ms before HSTN: chain traffic loops
    LOSA-HSTN for those 2 ms."""
    w = C.walk_for("LOSA-SNVA")
    theta = {v: 120.0 for v in w.movers}
    theta["LOSA"], theta["HSTN"] = 120.0, 122.0
    e = C.walk_exposure(w, theta)
    assert e["any"] == pytest.approx(2.0) and e["local"] == pytest.approx(2.0)
    theta["HSTN"] = 119.0                       # HSTN first: no loop
    assert C.walk_exposure(w, theta)["any"] == 0.0


def test_the_remote_cycle_at_dnvr_kscy():
    """SNVA installs (to LOSA) 1.5 ms before LOSA (still to SNVA): remote."""
    w = C.walk_for("DNVR-KSCY")
    assert C.plr_and_next_hop("DNVR-KSCY") == ("DNVR", "KSCY", "SNVA")
    theta = {v: 130.0 for v in w.movers}
    theta.update(DNVR=120.0, SNVA=121.0, LOSA=122.5)
    e = C.walk_exposure(w, theta)
    assert e["local"] == pytest.approx(1.0)      # DNVR installed, SNVA not: DNVR-SNVA
    assert e["remote"] == pytest.approx(1.5)


def test_the_plrs_and_their_new_next_hops():
    assert C.plr_and_next_hop("LOSA-SNVA") == ("LOSA", "SNVA", "HSTN")
    assert C.plr_and_next_hop("IPLS-KSCY") == ("KSCY", "CHIN", "HSTN")
    assert C.plr_and_next_hop("CHIN-IPLS") == ("IPLS", "CHIN", "ATLA")
    assert C.plr_and_next_hop("ATLA-WASH") is None


def test_the_simulation_without_spread_has_no_loop_when_receipts_are_ordered():
    """Equal installation delays and the PLR's neighbour informed after the
    PLR give a local loop of exactly the receipt delay."""
    rng = np.random.default_rng(1)
    ep = synthetic("LOSA-SNVA", 1.2, 0.45, 10.8, "node", rng)
    p = {"delta": 10.0, "mu": 1e9, "gamma_shape": 1.0, "gamma_scale": 0.0}
    out = C.simulate([ep], p, FIX, "exp", 50, rng)[("LOSA-SNVA", "P2e")]
    info = C.information_times(ep, FIX.hop)
    assert out["any"] == pytest.approx(max(0.0, info["HSTN"] - info["LOSA"]), abs=1e-3)


def test_trials_for_the_evaluation():
    assert C.EVAL_CAP == 100
    for cv, n in ((0.74, 34), (1.2, 89), (1.3, 100)):
        assert min(C.EVAL_CAP, math.ceil((C.EVAL_Z * cv / C.EVAL_REL) ** 2)) == n


def test_near_wifi_uses_the_clock_time_when_there_is_one():
    rng = np.random.default_rng(1)
    ep = synthetic("LOSA-SNVA", 1.2, 0.45, 10.8, "node", rng)
    for r in ep.rows.values():
        r["t0_epoch_us"] = str((C.WIFI_CHANGES_S[0] + 30) * 1_000_000)
    assert ep.near_wifi and ep.disturbed
    for r in ep.rows.values():
        r["t0_epoch_us"] = str((C.WIFI_CHANGES_S[0] + 300) * 1_000_000)
    assert not ep.near_wifi
    ep.position = 30
    assert not ep.near_wifi                      # the clock time wins over the position
