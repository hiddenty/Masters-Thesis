"""Tests for src/locator_explain.py: the split of the locator campaign's
model error between flooding and installation (descriptive, step 7)."""

import numpy as np
import pytest

import convergence as CV
import locator as L
import locator_explain as X
import router_log as RL
import topology as T
from synthetic_episode import T0, build, fline, rcvd


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


K, MU = 0.3761, 0.4349


def rows_const(G, receipt=1.0, excess=0.5, trials=3):
    """Every router receives `receipt` ms after d's origination and installs
    `excess` ms (plus delta) after its receipt."""
    out = []
    for d in L.TARGETS:
        seg = CV.path_routers(G, L.SOURCE[d], d)
        for t in range(trials):
            for v in sorted(G):
                if v == d:
                    continue
                out.append({"advertiser": d, "trial": t, "kept": "True", "router": v,
                            "receipt_ms": receipt, "install_after_receipt_ms": CV.DELTA_MS + excess,
                            "t_all_ms": receipt + excess, "t_seg_ms": receipt + excess})
    return out


def test_describe():
    s = X.describe([1.0, 2.0, 3.0])
    assert (s["n"], s["mean"], s["median"]) == (3, 2.0, 2.0)
    assert s["cv"] == pytest.approx(0.5)


def test_receipts_by_hop_compare_each_observation_with_its_own_model_mean(G):
    rows = rows_const(G, receipt=1.0)
    got = X.receipts_by_hop(G, rows, K, MU)
    assert all(o["measured"] == pytest.approx(1.0) for o in got.values())
    assert sum(o["n"] for o in got.values()) == len(rows)
    assert got[1]["model"] == pytest.approx(K / MU)            # a neighbour of d, one path only or a race
    assert got[1]["model"] < got[2]["model"] < got[3]["model"]


def test_with_both_stages_measured_and_constant_the_maximum_is_exact(G):
    res = X.attribution(G, rows_const(G, 1.0, 0.5), K, MU, n=2000)
    for d, r in res.items():
        for key in ("t_all_ms", "t_seg_ms"):
            assert r[key]["both measured"] == pytest.approx(1.5)
            assert r[key]["measured"] == pytest.approx(1.5)
            assert r[key]["model"] > r[key]["installation measured"]   # Exp(mu) against a 0.5 ms constant


def test_the_model_column_is_the_recorded_prediction(G):
    rows = rows_const(G)
    pred = L.predictions(G, K, MU)
    res = X.attribution(G, rows, K, MU, n=60_000)
    for d in L.TARGETS:
        assert res[d]["t_all_ms"]["model"] == pytest.approx(pred[d]["t_all_ms"], rel=0.02)
        assert res[d]["t_seg_ms"]["model"] == pytest.approx(pred[d]["t_seg_ms"], rel=0.02)


def test_the_refit_at_the_calibrated_mean_gives_back_the_predictions(G):
    pred = L.predictions(G, K, MU)
    rf = X.refit(G, MU / K, 1 / MU)
    assert rf["kappa"] == pytest.approx(K)
    for d in L.TARGETS:
        assert rf["by"][d]["t_all_ms"] == pytest.approx(pred[d]["t_all_ms"])
        assert rf["by"][d]["path_chain_ms"] == pytest.approx(pred[d]["path_chain_ms"])


def test_gaps_fall_into_their_bins():
    pts = [(0.2, 1.0, 12.0), (0.7, 2.0, 13.0), (3.0, 3.0, 14.0), (9.0, 5.0, 16.0)]
    got = {(b["lo"], b["n"], b["mean"]) for b in X.by_gap(pts)}
    assert got == {(0, 1, 1.0), (0.5, 1, 2.0), (2, 1, 3.0), (4, 1, 5.0)}


def test_the_second_endpoints_lsp_is_read_from_the_router_log(G, tmp_path):
    f = "LOSA-SNVA"
    k, frr, exp = build(G, f)
    s, t = f.split("-")
    v = next(v for v in sorted(exp["receipt"]))
    first = exp["receipt"][v]
    nearest_lsp = next(l for l in frr if f"\t" in l and v + "\t" in l[:5] and "Rcvd L2 LSP " in l and "seq" in l)
    other = t if RL.own_lsp(G, s) in nearest_lsp else s
    frr = frr + [fline(v, T0 + first + 1500, "ISIS", rcvd(RL.own_lsp(G, other), 0x2C, "eth1"))]
    (tmp_path / f).mkdir()
    (tmp_path / f / "000.frr").write_text("\n".join(frr) + "\n")
    ev = [{"failure": f, "trial": "0", "role": "router", "router": v, "t0_epoch_us": str(T0),
           "theta_after_info_us": str(int((CV.DELTA_MS + 2.0) * 1000))}]
    pts = X.second_lsp_gaps(G, ev, tmp_path)
    assert len(pts) == 1
    gap, excess, after = pts[0]
    assert gap == pytest.approx(1.5) and excess == pytest.approx(2.0) and after == pytest.approx(12.76)


def test_the_report_names_every_part(G, tmp_path):
    text = X.report(G, rows_const(G), {"kappa_node": K, "mu": MU}, {}, [(0.2, 1.0, 12.0), (3.0, 2.5, 14.0)])
    for part in ("A. Receipts", "B. Installation", "C. Mean time", "D. The network chain", "E. After a failure"):
        assert part in text


def test_the_flooding_of_a_locator_advertisement_is_read_from_the_router_log(G):
    from test_locator import synthetic
    cap, frr, want = synthetic(G, "KSCY")
    fl = X.flooding(G, "KSCY", frr, T0)
    assert set(fl["receipt"]) == set(want)
    for v, w in want.items():
        assert fl["receipt"][v] == pytest.approx(w["receipt"])
        assert fl["reflood"][v] is None and fl["iface"][v] == "eth2"
    assert X.flooding(G, "KSCY", frr, T0 + 10_000_000) is None


def test_the_clock_tests_run_on_complete_floods(G):
    import networkx as nx
    floods = []
    for d in L.TARGETS:
        h = nx.single_source_shortest_path_length(G, d)
        rec = {v: 0.5 * h[v] + 0.01 * i for i, v in enumerate(sorted(G)) if v != d}
        floods.append({"d": d, "receipt": rec, "reflood": {v: x + 0.1 for v, x in rec.items()},
                       "iface": {v: "eth1" for v in rec}})
    c = X.clock_tests(G, floods)
    assert c["episodes"] == 3 and c["steps"] > 0
    assert set(c["chi2"]) == {"node", "link"}
    assert c["lambda"]["node"][0] > 0 and c["reflood_median"] == pytest.approx(0.1)
