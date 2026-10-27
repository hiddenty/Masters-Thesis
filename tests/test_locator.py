"""
Tests for Chapter 4's locator campaign (src/locator.py and campaign.py's
--phase locator, added 27 October 2026). The lab is not needed: the episode
is built from synthetic kernel and router-log lines in the formats of
tests/synthetic_episode.py.
"""

import contextlib
import ipaddress
import sys

import networkx as nx
import numpy as np
import pytest

import campaign as C
import convergence as CV
import locator as L
import router_log as RL
import testbed as TB
import topology as T
from synthetic_episode import T0, TAIL, dp_result, dp_send, fline, kline, rcvd, refreshed, sending


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


PAR = {"kappa_node": 0.3761, "mu": 0.4349}


# --- the event ------------------------------------------------------------------

def test_the_prefix_is_new_and_a_locators_length(G):
    """A /48 in a block that no locator, loopback or link subnet covers, so it
    needs a convergence of its own (Chapter 3, Section 3.1.2)."""
    block = ipaddress.IPv6Network(L.BLOCK)
    taken = [ipaddress.IPv6Network(TB.locator(i)) for i in TB.node_index(G).values()]
    taken += [ipaddress.IPv6Network(TB.loopback(i)) for i in TB.node_index(G).values()]
    for i in TB.node_index(G).values():
        p = ipaddress.IPv6Network(L.prefix(i))
        assert p.prefixlen == 48 and p.subnet_of(block)
        assert not any(p.overlaps(q) for q in taken)
        assert ipaddress.IPv6Interface(L.address(i)).network == p


def test_the_address_goes_on_the_loopback_and_comes_off_again():
    add, rm = L.advertise_command("KSCY", 7), L.advertise_command("KSCY", 7, add=False)
    assert add[:4] == ["docker", "exec", f"clab-{TB.LAB_NAME}-kscy", "vtysh"]
    assert "interface lo" in add and add[-1] == "ipv6 address fc00:1:7::1/48"
    assert rm[-1] == "no ipv6 address fc00:1:7::1/48" and rm[:-1] == add[:-1]


def test_counts_name_only_the_chains_destinations():
    assert L.parse_counts("SNVA=30, KSCY=2") == {"SNVA": 30, "KSCY": 2}
    for bad in ("LOSA=3", "SNVA=0", "SNVA=x", ""):
        with pytest.raises(ValueError):
            L.parse_counts(bad)


def test_the_plan_is_every_trial_once_in_a_seeded_order():
    a = L.plan({"SNVA": 3, "CHIN": 2}, np.random.default_rng(1))
    b = L.plan({"SNVA": 3, "CHIN": 2}, np.random.default_rng(1))
    assert a == b
    assert sorted(a) == [("CHIN", 0), ("CHIN", 1), ("SNVA", 0), ("SNVA", 1), ("SNVA", 2)]


def test_the_segments_are_the_chains(G):
    assert L.SOURCE == {"SNVA": "LOSA", "KSCY": "SNVA", "CHIN": "KSCY"}
    assert sum(L.COUNTS.values()) == 90


class Fake:
    """docker exec stand-in: `routes[v]` says whether v still routes the prefix."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = 0

    def __call__(self, cmd, **kw):
        self.calls += 1
        v = cmd[2].rsplit("-", 1)[1].upper()
        return type("R", (), {"stdout": "fc00:1:7::/48 via fe80::1 dev eth1\n" if self.routes.get(v) else "",
                              "returncode": 0})()


def test_holders_are_the_routers_that_still_route_the_prefix(G):
    run = Fake({"DNVR": True, "KSCY": True})
    assert L.holders(G, "KSCY", 7, run) == ["DNVR"]
    assert run.calls == G.number_of_nodes() - 1


def test_the_withdrawal_is_awaited_and_a_router_that_keeps_the_route_is_named(G):
    t = [0.0]
    clock = lambda: t[0]

    def sleep(s):
        t[0] += s
    left, secs = L.wait_withdrawn(G, "KSCY", 7, 1.0, Fake({}), clock, sleep)
    assert (left, secs) == ([], 0.0)
    left, secs = L.wait_withdrawn(G, "KSCY", 7, 1.0, Fake({"ATLA": True}), clock, sleep)
    assert left == ["ATLA"] and secs >= 1.0


# --- one episode -----------------------------------------------------------------

SEQ = 0x31


def synthetic(G, d, *, orig_us=150_000, hop_us=800, install_us=13_000, skip=(), regen=True):
    """d originates `orig_us` after the event, every other router receives
    `hop_us` per hop and installs `install_us` after its receipt (zebra's
    result 200 us before the monitor's line). Returns (capture, router log,
    expected ms from the origination)."""
    i = TB.node_index(G)[d]
    p = L.prefix(i)
    lsp = RL.own_lsp(G, d)
    hops = nx.single_source_shortest_path_length(G, d)
    k, f = [], []
    if regen:
        f.append(fline(d, T0 + orig_us - 60, "ISIS", refreshed(lsp, SEQ)))
    f.append(fline(d, T0 + orig_us, "ISIS", sending(lsp, SEQ, "eth1")))
    k.append(kline(d, T0 + 40_000, f"local fc00:1:{i}::1 dev lo table local proto kernel metric 0 pref medium"))
    expect = {}
    for v in sorted(G):
        if v == d:
            continue
        r = orig_us + hops[v] * hop_us
        f.append(fline(v, T0 + r, "ISIS", rcvd(lsp, SEQ, "eth2")))
        if v in skip:
            continue
        at = r + install_us
        f.append(fline(v, T0 + at - 400, "ZEBRA", dp_send(p)))
        f.append(fline(v, T0 + at - 200, "ZEBRA", dp_result(p)))
        k.append(kline(v, T0 + at, f"{p} nhid 31 via fe80::2 dev eth2 {TAIL}"))
        expect[v] = {"receipt": hops[v] * hop_us / 1000,
                     "install": (at - 200 - orig_us) / 1000 - CV.DELTA_MS}
    head = [f"#!frrlog node={v} file={x} from=0 size=1000 tz=+0000 status=ok"
            for v in sorted(G) for x in TB.LOG_FILES.values()]
    return "\n".join(k) + "\n", "\n".join(head + f) + "\n", expect


def test_an_episode_times_receipts_and_installations_from_the_origination(G):
    cap, frr, want = synthetic(G, "KSCY")
    a = L.episode(G, "KSCY", cap, frr, T0)
    assert a["problems"] == []
    assert a["origination_lag_ms"] == pytest.approx(150.0)
    got = {r["router"]: r for r in a["rows"]}
    assert set(got) == set(G) - {"KSCY"}
    for v, w in want.items():
        assert got[v]["receipt_ms"] == pytest.approx(w["receipt"])
        assert got[v]["install_ms"] == pytest.approx(w["install"])     # zebra's result, the earlier
        assert got[v]["install_after_receipt_ms"] == pytest.approx(12.8)
    assert a["t_all_ms"] == pytest.approx(max(w["install"] for w in want.values()))
    seg = CV.path_routers(G, "SNVA", "KSCY")
    assert seg == ["SNVA", "DNVR"]
    assert a["t_seg_ms"] == pytest.approx(max(want[v]["install"] for v in seg))


def test_a_router_without_an_installation_leaves_the_episode_incomplete(G):
    cap, frr, _ = synthetic(G, "KSCY", skip=("DNVR",))
    a = L.episode(G, "KSCY", cap, frr, T0)
    assert a["t_all_ms"] is None and a["t_seg_ms"] is None
    assert any(p.startswith("DNVR: no installation") for p in a["problems"])
    cap, frr, _ = synthetic(G, "KSCY", skip=("NYCM",))
    a = L.episode(G, "KSCY", cap, frr, T0)
    assert a["t_all_ms"] is None and a["t_seg_ms"] is not None     # NYCM is off the segment


def test_events_before_the_advertisement_do_not_count(G):
    cap, frr, _ = synthetic(G, "SNVA")
    a = L.episode(G, "SNVA", cap, frr, T0 + 400_000)
    assert a["origination_us"] is None and a["rows"] == []
    assert a["problems"] == ["SNVA: no regeneration of its LSP logged after the event",
                             "SNVA: no transmission of its LSP after the event"]


def test_without_a_logged_regeneration_the_first_transmission_still_counts(G):
    cap, frr, _ = synthetic(G, "CHIN", regen=False)
    a = L.episode(G, "CHIN", cap, frr, T0)
    assert a["origination_lag_ms"] == pytest.approx(150.0)
    assert a["t_all_ms"] is not None
    assert a["problems"] == ["CHIN: no regeneration of its LSP logged after the event"]


# --- the model -------------------------------------------------------------------

def test_receipt_means_on_a_line_are_kappa_per_hop():
    G = nx.path_graph(["D", "A", "B", "C"])
    r = L.receipt_means(G, "D", 0.4)
    assert r == pytest.approx({"A": 0.4, "B": 0.8, "C": 1.2})


def test_a_routers_mean_receipt_plus_one_is_the_network_chain_for_it_alone(G):
    k = PAR["kappa_node"]
    r = L.receipt_means(G, "KSCY", k)
    for v in ("DNVR", "NYCM", "LOSA"):
        assert r[v] + 1 == pytest.approx(CV.network_time(G, {"KSCY"}, {v}, k)["mean"])


def test_the_predictions_are_the_chapters_chains(G):
    k, mu = PAR["kappa_node"], PAR["mu"]
    p = L.predictions(G, k, mu)
    assert set(p) == set(L.TARGETS)
    for d in L.TARGETS:
        assert p[d]["t_all_ms"] == pytest.approx(CV.network_time(G, {d}, set(G) - {d}, k)["mean"] / mu)
        n = len(p[d]["path"])
        assert p[d]["path_chain_ms"] == pytest.approx(n * (1 + k) / mu)
        assert p[d]["t_seg_ms"] <= p[d]["path_chain_ms"] + 1e-9            # Proposition 3.1
        assert p[d]["t_seg_ms"] < p[d]["t_all_ms"]
        for v in p[d]["receipt_ms"]:
            assert p[d]["install_ms"][v] == pytest.approx(p[d]["receipt_ms"][v] + 1 / mu)
    # outputs/convergence_report.txt, A and B
    assert [round(p[d]["t_all_ms"], 2) for d in L.TARGETS] == [9.04, 8.46, 9.07]
    assert [round(p[d]["t_seg_ms"], 2) for d in L.TARGETS] == [3.16, 4.76, 4.84]


def test_the_record_names_the_plan_and_the_criteria(G):
    text = L.record_text(G, PAR)
    assert ("python src/campaign.py --phase locator --counts SNVA=30,KSCY=30,CHIN=30 --bench-max 13.5"
            in text)
    for c in ("L1.", "L2.", "L3.", "at most 13.5 ms"):
        assert c in text


# --- the comparison ---------------------------------------------------------------

def rows_for(G, d, t_all, t_seg, kept=True, complete=True):
    out = []
    for n, (a, s) in enumerate(zip(t_all, t_seg)):
        out.append({"advertiser": d, "trial": n, "kept": kept, "router": "X",
                    "receipt_ms": 1.0, "install_ms": 3.0,
                    "t_all_ms": a if complete else None, "t_seg_ms": s})
    return out


def test_the_report_judges_each_criterion(G):
    k, mu = PAR["kappa_node"], PAR["mu"]
    p = L.predictions(G, k, mu)
    rng = np.random.default_rng(3)
    rows = []
    for d in L.TARGETS:     # measured means just under the model: L1 and L2 met
        rows += rows_for(G, d, rng.normal(p[d]["t_all_ms"] - 0.5, 0.3, 30),
                         rng.normal(p[d]["t_seg_ms"] - 0.5, 0.3, 30))
    text, res = L.report(G, rows, PAR)
    assert "L1 met, L2 met, L3 met" in text
    assert all(r["L1"] for r in res if "L1" in r)

    rows = [dict(r) for r in rows]
    for r in rows:
        if r["advertiser"] == "CHIN":
            r["t_all_ms"] += 5.0      # the model 4.5 ms below the measured mean
    text, _ = L.report(G, rows, PAR)
    assert "L1 not met, L2 met, L3 met" in text

    rows = [dict(r) for r in rows if r["advertiser"] != "CHIN"]
    rows += rows_for(G, "CHIN", [9.0] * 30, [4.8] * 30, complete=False)
    text, _ = L.report(G, rows, PAR)
    assert "L3 not met" in text


def test_episodes_that_are_not_kept_are_left_out(G):
    rows = rows_for(G, "SNVA", [9.0] * 5, [3.0] * 5, kept=False)
    text, _ = L.report(G, rows, PAR)
    assert "SNVA: no kept episodes" in text


def test_a_kept_episode_is_completed_and_unflagged():
    assert L.kept({"status": "ok", "flags": ""})
    assert not L.kept({"status": "ok", "flags": "slow"})
    assert not L.kept({"status": "no-recovery", "flags": ""})


def test_the_captures_become_one_row_per_router(G, tmp_path):
    cap, frr, _ = synthetic(G, "SNVA")
    (tmp_path / "cap" / "SNVA").mkdir(parents=True)
    (tmp_path / "cap" / "SNVA" / "000.log").write_text(cap)
    (tmp_path / "cap" / "SNVA" / "000.frr").write_text(frr)
    log = [{"router": "SNVA", "trial": 0, "status": "ok", "flags": "", "event_us": T0},
           {"router": "SNVA", "trial": 1, "status": "aborted", "flags": "", "event_us": ""}]
    import provenance as P
    P.write_csv(tmp_path / "out" / "episodes-locator.csv", log)
    rows = L.process(G, tmp_path / "cap", tmp_path / "out")
    assert len(rows) == G.number_of_nodes() - 1
    assert {r["advertiser"] for r in rows} == {"SNVA"} and all(r["kept"] for r in rows)
    assert rows[0]["t_all_ms"] is not None


def test_a_resumed_runs_log_is_read_too(G, tmp_path):
    import provenance as P
    P.write_csv(tmp_path / "episodes-locator.csv",
                [{"router": "SNVA", "trial": 0, "status": "ok", "flags": "", "event_us": 1}])
    P.write_csv(tmp_path / "episodes-locator-from-031.csv",
                [{"router": "KSCY", "trial": 4, "status": "ok", "flags": "", "event_us": 2}])
    assert set(L.load_log(tmp_path)) == {("SNVA", 0), ("KSCY", 4)}


# --- the campaign's episode ------------------------------------------------------------

@pytest.fixture
def lab(G, monkeypatch, tmp_path):
    """run_locator_episode with the lab replaced: the monitors' capture is
    the synthetic one, written when the monitors stop."""
    calls = []
    cap, frr, _ = synthetic(G, "KSCY", skip=("NYCM",))

    class Mon:
        def __init__(self, G, log):
            self.log, self.not_ready = log, []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.log.parent.mkdir(parents=True, exist_ok=True)
            self.log.write_text(cap)
    monkeypatch.setattr(C, "Monitors", Mon)
    monkeypatch.setattr(C, "pre_check", lambda G: [])
    monkeypatch.setattr(C.RL, "marks", lambda G: {})
    monkeypatch.setattr(C, "cpu_bench_ms", lambda: 9.0)
    monkeypatch.setattr(C, "cpu_times", lambda: None)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    monkeypatch.setattr(C.L, "holders", lambda G, d, i: [])
    monkeypatch.setattr(C.L, "wait_withdrawn", lambda G, d, i: (calls.append("wait") or [], 1.4))

    def collect(G, marks, path):
        calls.append("collect")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(frr)
        return {"lines": 5, "problems": []}
    monkeypatch.setattr(C.RL, "collect", collect)

    def run(cmd, **kw):
        calls.append("remove" if cmd[-1].startswith("no ") else "add")
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
    monkeypatch.setattr(C.subprocess, "run", run)
    return calls


def test_the_logs_are_copied_before_the_address_comes_off(G, lab, tmp_path):
    rec = C.run_locator_episode(G, "KSCY", 3, tmp_path)
    assert lab == ["add", "collect", "remove", "wait"]
    assert rec["status"] == "ok" and rec["withdrawn_s"] == 1.4
    assert rec["included"] == G.number_of_nodes() - 2 and rec["missing"] == "NYCM"
    assert rec["event_us"] != "" and rec["bench_ms"] == 9.0
    assert (tmp_path / "KSCY" / "003.log").exists() and (tmp_path / "KSCY" / "003.frr").exists()
    assert rec["flags"] == "monitor"       # the synthetic capture names no monitor scheduling


def test_a_prefix_still_routed_aborts_before_anything_is_touched(G, lab, monkeypatch, tmp_path):
    monkeypatch.setattr(C.L, "holders", lambda G, d, i: ["ATLA"])
    rec = C.run_locator_episode(G, "KSCY", 0, tmp_path)
    assert rec["status"] == "aborted" and "ATLA already route fc00:1:" in rec["reason"]
    assert lab == []


def test_a_route_left_after_the_withdrawal_is_no_recovery(G, lab, monkeypatch, tmp_path):
    monkeypatch.setattr(C.L, "wait_withdrawn", lambda G, d, i: (["HSTN"], 10.0))
    rec = C.run_locator_episode(G, "KSCY", 0, tmp_path)
    assert rec["status"] == "no-recovery" and rec["reason"].startswith("HSTN still route")


def test_a_failed_vtysh_aborts_and_still_removes_the_address(G, lab, monkeypatch, tmp_path):
    def run(cmd, **kw):
        lab.append("remove" if cmd[-1].startswith("no ") else "add")
        return type("R", (), {"returncode": 1, "stdout": "", "stderr": "% Unknown command"})()
    monkeypatch.setattr(C.subprocess, "run", run)
    rec = C.run_locator_episode(G, "KSCY", 0, tmp_path)
    assert rec["status"] == "aborted" and "Unknown command" in rec["reason"]
    assert lab == ["add", "collect", "remove", "wait"]


# --- the campaign's phase ----------------------------------------------------------------

@pytest.fixture
def main(monkeypatch, tmp_path):
    written, seen = {}, []
    monkeypatch.setattr(C, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(C, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(C.P, "write_csv", lambda path, rows: written.update(path=path, rows=list(rows)))
    monkeypatch.setattr(C, "session_header", lambda *a, **k: tmp_path / "header.txt")
    monkeypatch.setattr(C, "cpu_bench_ms", lambda *a, **k: 11.0)

    def loc(G, d, t, root=None, bench_base=None):
        seen.append((d, t, root))
        return {"router": d, "trial": t, "status": "ok", "events": 0, "included": 10,
                "unparsed": 0, "duration_s": 0.0, "clock_step_ms": "", "reason": ""}
    monkeypatch.setattr(C, "run_locator_episode", loc)
    monkeypatch.setattr(C, "run_episode", lambda *a, **k: pytest.fail("a link episode in the locator phase"))

    def go(*args):
        monkeypatch.setattr(sys, "argv", ["campaign.py", *args])
        return C.main(), written, seen
    return go


def test_the_locator_phase_runs_its_plan_apart_from_the_others(main, tmp_path):
    code, written, seen = main("--phase", "locator", "--counts", "SNVA=2,CHIN=1", "--bench-max", "13.5")
    assert code == 0
    assert written["path"].name == "episodes-locator.csv"
    assert sorted((d, t) for d, t, _ in seen) == [("CHIN", 0), ("SNVA", 0), ("SNVA", 1)]
    assert {r for *_, r in seen} == {tmp_path / "capture" / "locator"}


def test_the_locator_phase_needs_its_own_counts(main):
    for args in (("--phase", "locator"), ("--phase", "locator", "--counts", "LOSA-SNVA=3")):
        with pytest.raises(SystemExit):
            main(*args)


def test_a_slow_vm_starts_no_episode(main, monkeypatch):
    monkeypatch.setattr(C, "cpu_bench_ms", lambda *a, **k: 15.49)
    code, written, seen = main("--phase", "locator", "--counts", "SNVA=2", "--bench-max", "13.5")
    assert code == 4 and seen == [] and written == {}


def test_the_benchmark_limit_is_optional_and_carried_on_a_resume():
    assert not C.bench_too_slow(20.0, None) and not C.bench_too_slow(13.5, 13.5)
    assert C.bench_too_slow(13.6, 13.5)
    assert (C.resume_command(None, C.TRIALS, 7, "locator", "SNVA=30", 10.77, 20, 13.5)
            == "python src/campaign.py --phase locator --counts SNVA=30 --bench-max 13.5 --start 7")


def test_the_dry_run_lists_the_advertisements(main, capsys):
    code, _, seen = main("--phase", "locator", "--counts", "KSCY=2", "--dry-run")
    assert code == 0 and seen == []
    assert "advertise fc00:1:" in capsys.readouterr().out


def test_the_second_hold_runs_repeat_writes_apart_and_holds_like_the_second(monkeypatch, tmp_path):
    written, seen = {}, []
    monkeypatch.setattr(C, "CAPTURE", tmp_path / "capture")
    monkeypatch.setattr(C, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(C.P, "write_csv", lambda path, rows: written.update(path=path, rows=list(rows)))
    monkeypatch.setattr(C, "session_header", lambda *a, **k: tmp_path / "header.txt")
    monkeypatch.setattr(C, "cpu_bench_ms", lambda *a, **k: 11.0)

    def run(G, f, t, root=None, bench_base=None, eta_ms=None):
        seen.append((f, t, eta_ms, root))
        return {"failure": f, "trial": t, "node": "X", "iface": "eth0", "status": "ok",
                "events": 0, "included": 0, "unparsed": 0, "duration_s": 0.0,
                "clock_step_ms": "", "reason": "", "eta_ms": eta_ms}
    monkeypatch.setattr(C, "run_episode", run)
    monkeypatch.setattr(sys, "argv", ["campaign.py", "--phase", "hold2r", "--counts",
                                      "LOSA-SNVA=2", "--controls", "1", "--bench-max", "13.5"])
    assert C.main() == 0
    assert written["path"].name == "episodes-hold2r.csv"
    assert sorted(e for _, _, e, _ in seen) == [0.0, 10.77, 10.77]
    assert {r for *_, r in seen} == {tmp_path / "capture" / "hold2r"}


def test_the_pilot_runs_the_campaigns_episode_and_analyses_it(G, lab, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(L, "ROOT", tmp_path)
    monkeypatch.setattr(C, "cpu_bench_ms", lambda *a: 9.0)
    seen = []
    real = C.run_locator_episode

    def run(G, d, t, root=None, bench_base=None):
        seen.append((d, t, root))
        rec = real(G, d, t, root, bench_base)
        rec["event_us"] = T0          # the synthetic capture's clock
        rec["flags"] = ""
        return rec
    monkeypatch.setattr(C, "run_locator_episode", run)
    assert L.main(["--try", "KSCY", "--episodes", "2"]) == 1      # NYCM's installation is missing
    out = capsys.readouterr().out
    assert [(d, t) for d, t, _ in seen] == [("KSCY", 0), ("KSCY", 1)]
    assert {r for *_, r in seen} == {tmp_path / "capture" / "locator-pilot"}
    assert "T_all incomplete, T_seg (SNVA->KSCY)" in out and "problem: NYCM: no installation" in out
    assert "FAIL" in out


def test_record_process_and_report_end_to_end(G, monkeypatch, tmp_path, capsys):
    """The three commands of the campaign's analysis, on synthetic captures:
    the record first, then the captures into rows, then the report read back
    from the CSV (whose cells come back as text)."""
    import provenance as P
    out, cap = tmp_path / "outputs", tmp_path / "capture" / "locator"
    out.mkdir()
    monkeypatch.setattr(L, "OUT", out)
    monkeypatch.setattr(L, "CAPTURE", cap)
    import objective2_two_set as O2
    monkeypatch.setattr(O2, "calibrated", lambda *a, **k: dict(PAR))
    assert L.main(["--process"]) == 2              # no record yet
    assert L.main(["--record"]) == 0 and (out / "locator_record.txt").exists()
    log = []
    for d in L.TARGETS:
        for t in range(4):
            c, f, _ = synthetic(G, d, install_us=13_000 + 300 * t)
            (cap / d).mkdir(parents=True, exist_ok=True)
            (cap / d / f"{t:03d}.log").write_text(c)
            (cap / d / f"{t:03d}.frr").write_text(f)
            log.append({"router": d, "trial": t, "status": "ok", "flags": "", "event_us": T0})
    P.write_csv(out / "episodes-locator.csv", log)
    assert L.main(["--process"]) == 0
    assert L.main([]) == 0
    text = (out / "locator_report.txt").read_text()
    for d in L.TARGETS:
        assert f"{d} advertises (4 kept episodes, 4 complete, 100%)" in text
    assert "L3 met" in text
    _, res = P.read_csv(out / "locator_results.csv")
    assert {r["advertiser"] for r in res} == set(L.TARGETS)
