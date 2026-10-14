"""The six events of an episode, and capture rules R4a and R6 (revised
2026-10-11), on the September pilot lines and on synthetic episodes."""
import csv
import ipaddress

import pytest

import capture_parse as CP
import episode_events as EE
import install_race as IR
import router_log as RL
import synthetic_episode as SE
import testbed as TB
import topology as T
from test_capture_parse import TRIAL_000, TRIAL_001

CHAIN_FAILURES = ("CHIN-IPLS", "DNVR-KSCY", "DNVR-SNVA", "IPLS-KSCY", "LOSA-SNVA")


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def write(tmp_path, failure, k, f, trial="000"):
    d = tmp_path / failure
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{trial}.log").write_text("\n".join(k) + "\n")
    if f:
        (d / f"{trial}.frr").write_text("\n".join(f) + "\n")
    return d / trial


# --- which routes are expected to change -----------------------------------------

def test_expected_routers_are_the_install_race_sets(G):
    """capture_parse.next_hops shares no code with install_race; the routers
    they find for every failure must agree."""
    rows = list(csv.DictReader(l for l in open(IR.OUT / "install_race.csv")
                               if not l.startswith("#")))
    assert len(rows) == 14
    for r in rows:
        got = {v for v, _ in EE.chain_routes(G, r["failure"])}
        assert got == set(r["U_f"].split()), r["failure"]


@pytest.mark.parametrize("failure, plr, dest", [
    ("LOSA-SNVA", "LOSA", "SNVA"), ("DNVR-SNVA", "SNVA", "KSCY"),
    ("DNVR-KSCY", "DNVR", "KSCY"), ("IPLS-KSCY", "KSCY", "CHIN"),
    ("CHIN-IPLS", "IPLS", "CHIN")])
def test_the_chain_segments_plr_is_found(G, failure, plr, dest):
    loc = ipaddress.IPv6Network(IR.chain_locators(G)[dest])
    assert EE.plrs(G, failure)[(plr, loc)] == dest


def test_expected_interfaces_are_the_generated_ones(G):
    for f in CHAIN_FAILURES:
        for (v, _), r in EE.chain_routes(G, f).items():
            assert TB.interface_map(G)[v][r["post_dev"]] == r["post"]
            assert TB.interface_map(G)[v][r["pre_dev"]] == r["pre"]


# --- R4a and R6 on the September pilot lines ------------------------------------

def pilot(text):
    p = CP.parse_lines(text.splitlines(keepends=True))
    t0 = CP.find_t0(p.events, "DNVR", "eth6")
    return p, t0


def test_r4a_on_the_pilot_trial(G):
    p, t0 = pilot(TRIAL_001)
    routes = EE.chain_routes(G, "DNVR-KSCY")
    found = CP.chain_installs(p.events, t0.t_us, {k: r["post_dev"] for k, r in routes.items()},
                              {k: r["pre_dev"] for k, r in routes.items()})
    got = {(v, str(pfx)): CP.fmt_ms(rec["install"].t_us - t0.t_us)
           for (v, pfx), rec in found.items() if rec["install"]}
    assert got == {("DNVR", "fc00:0:6::/48"): "125.733", ("DNVR", "fc00:0:2::/48"): "125.428",
                   ("SNVA", "fc00:0:6::/48"): "128.074", ("LOSA", "fc00:0:6::/48"): "128.635",
                   ("KSCY", "fc00:0:9::/48"): "121.281"}


def test_r6_takes_chain_locators_only(G):
    """The old first-locator time at DNVR was ATLA's locator (fc00:0:1::/48,
    +125.252); theta_DNVR is CHIN's, the earliest of its two chain routes."""
    p, t0 = pilot(TRIAL_001)
    routes = EE.chain_routes(G, "DNVR-KSCY")
    found = CP.chain_installs(p.events, t0.t_us, {k: r["post_dev"] for k, r in routes.items()})
    theta, spread, n, m = CP.installation_times(found)["DNVR"]
    assert (CP.fmt_ms(theta - t0.t_us), CP.fmt_ms(spread), n, m) == ("125.428", "0.305", 2, 2)
    old = CP.first_locator_times(CP.installs(p.events, t0.t_us))
    assert CP.fmt_ms(old["DNVR"] - t0.t_us) == "125.252"


def test_routes_without_their_installation_in_the_trace_are_found(G):
    """The excerpt keeps only the lines checked by hand in September, so it
    lacks CHIN's locator everywhere and every route at ATLA, NYCM and STTL."""
    p, t0 = pilot(TRIAL_000)
    routes = EE.chain_routes(G, "DNVR-KSCY")
    found = CP.chain_installs(p.events, t0.t_us, {k: r["post_dev"] for k, r in routes.items()})
    missing = {(v, str(pfx)) for (v, pfx), rec in found.items() if rec["install"] is None}
    assert missing == {("ATLA", "fc00:0:9::/48"), ("NYCM", "fc00:0:9::/48"),
                       ("STTL", "fc00:0:6::/48"), ("STTL", "fc00:0:2::/48"),
                       ("DNVR", "fc00:0:2::/48"), ("LOSA", "fc00:0:2::/48"),
                       ("SNVA", "fc00:0:2::/48")}


def test_reprogramming_the_old_next_hop_is_not_an_installation():
    t0 = SE.T0
    lines = [SE.kline("DNVR", t0, "Deleted fc00:bbbb:5::/64 dev eth6 proto kernel metric 256 pref medium"),
             SE.kline("SNVA", t0 + 10_000, f"fc00:0:6::/48 nhid 30 via fe80::1 dev eth7 {SE.TAIL}"),
             SE.kline("SNVA", t0 + 20_000, f"fc00:0:6::/48 nhid 33 via fe80::2 dev eth9 {SE.TAIL}"),
             SE.kline("SNVA", t0 + 30_000, f"fc00:0:6::/48 nhid 32 via fe80::3 dev eth12 {SE.TAIL}"),
             SE.kline("SNVA", t0 + 40_000, f"fc00:0:6::/48 nhid 32 via fe80::3 dev eth12 {SE.TAIL}")]
    p = CP.parse_lines([l + "\n" for l in lines])
    key = ("SNVA", "fc00:0:6::/48")
    [rec] = CP.chain_installs(p.events, t0, {key: "eth12"}, {key: "eth7"}).values()
    assert rec["install"].t_us - t0 == 30_000
    assert [e.dev for e in rec["old"]] == ["eth7"]
    assert [e.dev for e in rec["transient"]] == ["eth9"]
    assert [e.t_us - t0 for e in rec["after"]] == [40_000]


# --- whole episodes ---------------------------------------------------------------

@pytest.mark.parametrize("failure", CHAIN_FAILURES + ("ATLA-WASH",))
def test_a_complete_episode_has_all_six_events(G, tmp_path, failure):
    k, f, want = SE.build(G, failure)
    a = EE.analyse(G, write(tmp_path, failure, k, f))
    assert a["problems"] == []
    rows = {r["router"]: r for r in a["rows"]}
    s, t = failure.split("-")
    assert rows[s]["role"] == "failing endpoint" and rows[t]["role"] == "peer endpoint"
    for e in (s, t):
        assert rows[e]["detection_us"] == want["det"][e]
        assert rows[e]["origination_us"] == want["send"][e]
        assert rows[e]["adj_down_us"] == want["det"][e] + 300
    for v, tr in want["receipt"].items():
        assert rows[v]["receipt_us"] == tr
        assert rows[v]["reflood_us"] - rows[v]["receipt_us"] == want["reflood"]
    for (v, d), at in want["install"].items():
        assert rows[v][f"install_{d}_us"] == at
        assert rows[v][f"zebra_send_{d}_us"] == at - 400
        assert rows[v][f"zebra_result_{d}_us"] == at + 200
    for v in {v for v, _ in want["install"]}:
        mine = [at for (w, _), at in want["install"].items() if w == v]
        assert rows[v]["theta_us"] == min(mine)
        assert rows[v]["spread_us"] == max(mine) - min(mine)
        assert rows[v]["routes_installed"] == rows[v]["routes_expected"] == len(mine)
    for (e, d), at in want["repair"].items():
        assert rows[e][f"repair_{d}_us"] == at
    for v, r in rows.items():
        if r["theta_us"] is not None:
            info = want["send"][v] if v in (s, t) else want["receipt"][v]
            assert r["theta_after_info_us"] == r["theta_us"] - info
            assert r["theta_after_first_info_us"] == r["theta_us"] - info
        assert r["t0_epoch_us"] == SE.T0
    for e in (s, t):
        assert rows[e]["partner_receipt_us"] is None and rows[e]["info_us"] == want["send"][e]


@pytest.mark.parametrize("failure", CHAIN_FAILURES)
def test_an_endpoint_informed_by_the_other_endpoints_lsp(G, tmp_path, failure):
    """The other endpoint's LSP reaching an endpoint before its own
    transmission is its information time; arriving later, it changes
    nothing."""
    s, t = failure.split("-")
    early, late = 100_000, 110_000          # gamma is 100_500, the peer 40 us later
    k, f, want = SE.build(G, failure, partner_us={s: late, t: early})
    a = EE.analyse(G, write(tmp_path, failure, k, f))
    assert a["problems"] == []
    rows = {r["router"]: r for r in a["rows"]}
    assert rows[t]["partner_receipt_us"] == early
    assert rows[t]["partner_relay_us"] == early + want["reflood"]
    assert rows[t]["info_us"] == early
    assert rows[s]["partner_receipt_us"] == late
    assert rows[s]["info_us"] == want["send"][s]
    for e in (s, t):
        if rows[e]["theta_us"] is not None:
            assert rows[e]["theta_after_first_info_us"] == rows[e]["theta_us"] - rows[e]["info_us"]
            assert rows[e]["theta_after_info_us"] == rows[e]["theta_us"] - want["send"][e]


def test_without_router_logs_the_kernel_events_remain(G, tmp_path):
    k, _, want = SE.build(G, "LOSA-SNVA", frr=False)
    a = EE.analyse(G, write(tmp_path, "LOSA-SNVA", k, None))
    assert a["problems"] == ["000.frr missing: no receipt, origination or programming events"]
    rows = {r["router"]: r for r in a["rows"]}
    assert rows["HSTN"]["install_SNVA_us"] == want["install"][("HSTN", "SNVA")]
    assert rows["HSTN"]["receipt_us"] is None


def test_a_missing_installation_is_a_problem(G, tmp_path):
    k, f, _ = SE.build(G, "LOSA-SNVA")
    k = [l for l in k if not (l.startswith("HSTN") and "fc00:0:9::/48" in l)]
    a = EE.analyse(G, write(tmp_path, "LOSA-SNVA", k, f))
    assert a["problems"] == [
        "HSTN: next hop for fc00:0:9::/48 changes but no installation in the capture",
        "FW->DPI: next hop changes but no install in the trace: ['HSTN']"]


def test_the_command_line_writes_one_row_per_router(G, tmp_path, capsys):
    k, f, _ = SE.build(G, "DNVR-KSCY")
    write(tmp_path, "DNVR-KSCY", k, f, "000")
    write(tmp_path, "DNVR-KSCY", k, f, "001")
    out = tmp_path / "events.csv"
    assert EE.main([str(tmp_path / "DNVR-KSCY"), "--csv", str(out)]) == 0
    rows = list(csv.DictReader(l for l in open(out) if not l.startswith("#")))
    assert len(rows) == 2 * G.number_of_nodes()
    assert "2 of 2 episodes complete" in capsys.readouterr().out


def test_an_unreadable_episode_is_reported_and_the_rest_written(G, tmp_path, capsys):
    k, f, _ = SE.build(G, "DNVR-KSCY")
    write(tmp_path, "DNVR-KSCY", k, f, "000")
    write(tmp_path, "DNVR-KSCY", ["not a capture line"], f, "001")
    out = tmp_path / "events.csv"
    assert EE.main([str(tmp_path / "DNVR-KSCY"), "--csv", str(out)]) == 1
    text = capsys.readouterr().out
    assert "001: ERROR ValueError" in text and "1 of 2 episodes complete" in text
    rows = list(csv.DictReader(l for l in open(out) if not l.startswith("#")))
    assert {r["trial"] for r in rows} == {"000"}


# --- loop and repair time on the chain's segments ---------------------------------

def test_a_synthetic_local_loop(G, tmp_path):
    """LOSA installs 20 ms after t0 and HSTN 101.4 ms later: chain traffic
    loops LOSA-HSTN through the PLR (local) from 20.0 to 121.4 ms."""
    k, f, want = SE.build(G, "LOSA-SNVA")
    a = EE.analyse(G, write(tmp_path, "LOSA-SNVA", k, f))
    seg = {g["segment"]: g for g in a["segments"]}
    fw = seg["FW->DPI"]
    t_losa, t_hstn = want["install"][("LOSA", "SNVA")], want["install"][("HSTN", "SNVA")]
    assert (fw["loop_us"], fw["local_us"], fw["remote_us"], fw["repair_us"]) == (
        t_hstn - t_losa, t_hstn - t_losa, 0, t_losa)
    assert seg["DPI->NAT"]["loop_us"] == seg["NAT->LB"]["loop_us"] == 0
    # every zebra request is 400 us before its installation: the same loop,
    # and the repair ends 400 us earlier
    assert (fw["loop_zebra_us"], fw["local_zebra_us"], fw["repair_zebra_us"], fw["error_zebra"]) == (
        t_hstn - t_losa, t_hstn - t_losa, t_losa - 400, "")


def late_hstn(G, k, want, late_us):
    """The synthetic LOSA-SNVA capture with HSTN's installation printed
    `late_us` later, its zebra lines unchanged."""
    key = next(key for key in EE.chain_routes(G, "LOSA-SNVA") if key[0] == "HSTN")
    p, dev = key[1], EE.chain_routes(G, "LOSA-SNVA")[key]["post_dev"]
    at = want["install"][("HSTN", "SNVA")]
    return [l for l in k if not (l.startswith("HSTN") and f"{p} nhid" in l)] + [
        SE.kline("HSTN", SE.T0 + at + late_us, f"{p} nhid 31 via fe80::2 dev {dev} {SE.TAIL}")]


def test_a_late_monitor_is_flagged_and_the_requests_give_the_loop(G, tmp_path, capsys):
    """DNVR-KSCY 001 in the second pilot: STTL's route to KSCY was printed by
    the monitor 2.156 ms after zebra had processed the kernel's
    acknowledgement. Here HSTN's installation is printed 2.4 ms after its
    result. The installation time is the earlier of the two (step 4), so
    the loop is 0.2 ms longer than the true 101.4 ms instead of 2.6 ms;
    the loop from the requests is the true one."""
    k, f, want = SE.build(G, "LOSA-SNVA")
    a = EE.analyse(G, write(tmp_path, "LOSA-SNVA", late_hstn(G, k, want, 2_600), f))
    rows = {r["router"]: r for r in a["rows"]}
    assert rows["HSTN"]["install_minus_result_SNVA_us"] == 2_400
    assert rows["LOSA"]["install_minus_result_SNVA_us"] == -200
    fw = {g["segment"]: g for g in a["segments"]}["FW->DPI"]
    true_loop = want["install"][("HSTN", "SNVA")] - want["install"][("LOSA", "SNVA")]
    assert (fw["loop_us"], fw["loop_zebra_us"]) == (true_loop + 200, true_loop)
    assert rows["HSTN"]["install_SNVA_us"] == want["install"][("HSTN", "SNVA")] + 200
    assert rows["HSTN"]["monitor_SNVA_us"] == want["install"][("HSTN", "SNVA")] + 2_600
    assert a["monitor_lag_us"] == 2_400
    assert "monitor 2.400 ms behind zebra" in EE.brief(a)[0]
    EE.report(a)
    out = capsys.readouterr().out
    assert "(monitor 2.400 ms after zebra's result)" in out
    assert f"from zebra's requests (lower bound): loop {CP.fmt_ms(true_loop)} ms" in out


def test_a_repair_table_request_is_shown_apart(G, tmp_path, capsys):
    """zebra's table-100 request at a PLR soon after the failure is neither
    the programming request nor an earlier one of it."""
    k, f, want = SE.build(G, "LOSA-SNVA")
    p = "fc00:0:9::/48"
    f = f + [SE.fline("LOSA", SE.T0 + 10_400, "ZEBRA", f"0:{p} Dplane route update ctx 0xabc op ROUTE_UPDATE"),
             SE.fline("LOSA", SE.T0 + 10_600, "ZEBRA",
                      f"default(0:100):{p} Processing dplane result ctx 0xabc, op ROUTE_UPDATE result SUCCESS")]
    a = EE.analyse(G, write(tmp_path, "LOSA-SNVA", k, f))
    r = {r["router"]: r for r in a["rows"]}["LOSA"]
    assert (r["zebra_requests_SNVA"], r["zebra_other_table_SNVA"], r["zebra_other_SNVA_us"]) == (
        1, 100, 10_400)
    assert r["zebra_send_SNVA_us"] == want["install"][("LOSA", "SNVA")] - 400
    EE.report(a)
    out = capsys.readouterr().out
    assert "(table 100 request at +10.400)" in out and "earlier main-table request" not in out


def test_the_monitors_scheduling_is_reported(G, tmp_path, capsys):
    k, f, _ = SE.build(G, "LOSA-SNVA")
    k = [f"{v}\t#!monitor sched=fifo50" for v in sorted(G)] + k
    a = EE.analyse(G, write(tmp_path, "LOSA-SNVA", k, f))
    assert a["problems"] == []
    assert {r["monitor"] for r in a["rows"]} == {"fifo50"}
    EE.report(a)
    assert f"  monitors: fifo50 at {G.number_of_nodes()}" in capsys.readouterr().out


def test_without_router_logs_there_is_no_zebra_loop(G, tmp_path):
    k, _, _ = SE.build(G, "LOSA-SNVA", frr=False)
    a = EE.analyse(G, write(tmp_path, "LOSA-SNVA", k, None))
    for g in a["segments"]:
        assert g["loop_zebra_us"] is None and g["error_zebra"] == "no router log"


# Installation times of the 11 October pilot (kernel capture, R4a), in us
# after t0, as printed by episode_events on the VM.
PILOT = {
    ("LOSA-SNVA", "001"): {("LOSA", "SNVA"): 126_214, ("LOSA", "KSCY"): 126_195,
                           ("LOSA", "CHIN"): 126_110, ("HSTN", "SNVA"): 145_014},
    ("DNVR-KSCY", "000"): {("ATLA", "SNVA"): 150_364, ("DNVR", "KSCY"): 128_318,
                           ("DNVR", "CHIN"): 127_408, ("KSCY", "SNVA"): 138_034,
                           ("LOSA", "KSCY"): 132_025, ("LOSA", "CHIN"): 131_783,
                           ("NYCM", "SNVA"): 166_275, ("SNVA", "KSCY"): 129_884,
                           ("SNVA", "CHIN"): 129_575, ("STTL", "KSCY"): 130_189,
                           ("STTL", "CHIN"): 129_985},
}


def pilot_capture(G, failure, installs):
    s, _ = failure.split("-")
    iface = RL.failed_interface(G, failure)
    lines = [SE.kline(s, SE.T0, f"Deleted fc00:bbbb:99::/64 dev {iface} proto kernel metric 256 pref medium")]
    for (v, p), r in EE.chain_routes(G, failure).items():
        lines.append(SE.kline(v, SE.T0 + installs[(v, r["dest"])],
                              f"{p} nhid 31 via fe80::2 dev {r['post_dev']} {SE.TAIL}"))
    return lines


@pytest.mark.parametrize("failure, trial, segment, loop, local, repair", [
    ("LOSA-SNVA", "001", "FW->DPI", 18_800, 18_800, 126_214),
    ("DNVR-KSCY", "000", "DPI->NAT", 3_707, 1_566, 128_318),
])
def test_the_pilot_loops(G, tmp_path, failure, trial, segment, loop, local, repair):
    """LOSA-SNVA 001: LOSA installed 18.8 ms before HSTN, a local loop.
    DNVR-KSCY 000: DNVR-SNVA through the PLR for 1.566 ms, then SNVA-LOSA,
    which no hold at DNVR affects, for 2.141 ms."""
    k = pilot_capture(G, failure, PILOT[(failure, trial)])
    a = EE.analyse(G, write(tmp_path, failure, k, None, trial))
    g = {x["segment"]: x for x in a["segments"]}[segment]
    assert (g["loop_us"], g["local_us"], g["remote_us"], g["repair_us"]) == (
        loop, local, loop - local, repair)


# DNVR-KSCY 001 of the second pilot (11 October 2026, zebra logs only), in us
# after t0: the kernel's installation, zebra's request and its result.
PILOT2 = {("ATLA", "SNVA"): (126_613, 125_595, 126_107),
          ("DNVR", "KSCY"): (126_969, 124_165, 137_071),
          ("DNVR", "CHIN"): (125_019, 124_159, 137_042),
          ("KSCY", "SNVA"): (133_970, 133_625, 134_083),
          ("LOSA", "KSCY"): (136_136, 135_578, 136_482),
          ("LOSA", "CHIN"): (135_778, 135_572, 136_449),
          ("NYCM", "SNVA"): (136_962, 136_353, 137_795),
          ("SNVA", "KSCY"): (130_825, 130_441, 131_823),
          ("SNVA", "CHIN"): (130_771, 130_438, 131_800),
          ("STTL", "KSCY"): (134_698, 130_570, 132_542),
          ("STTL", "CHIN"): (131_451, 130_565, 132_516)}


def test_the_second_pilots_loop_from_the_monitor_and_from_zebra(G, tmp_path):
    """The monitor gives 9.167 ms on DPI->NAT (DNVR-SNVA 3.856 through the
    PLR, then SNVA-LOSA 5.311), as printed on the VM. zebra's requests give
    11.413 ms (6.276 and 5.137): DNVR's request for KSCY came 2.804 ms
    before the monitor printed the route, and STTL's route to KSCY was
    printed 2.156 ms after zebra's result."""
    k = pilot_capture(G, "DNVR-KSCY", {key: t[0] for key, t in PILOT2.items()})
    f = []
    for i, ((v, p), r) in enumerate(EE.chain_routes(G, "DNVR-KSCY").items()):
        _, req, res = PILOT2[(v, r["dest"])]
        ctx = f"0x7f00{i:04x}"
        f += [SE.fline(v, SE.T0 + req, "ZEBRA", f"0:{p} Dplane route update ctx {ctx} op ROUTE_UPDATE"),
              SE.fline(v, SE.T0 + res, "ZEBRA", f"default(0:254):{p} Processing dplane result "
                                                f"ctx {ctx}, op ROUTE_UPDATE result SUCCESS")]
    a = EE.analyse(G, write(tmp_path, "DNVR-KSCY", k, f, "001"))
    g = {x["segment"]: x for x in a["segments"]}["DPI->NAT"]
    assert (g["loop_us"], g["local_us"], g["remote_us"], g["repair_us"]) == (
        9_167, 3_856, 5_311, 126_969)
    assert (g["loop_zebra_us"], g["local_zebra_us"], g["remote_zebra_us"], g["repair_zebra_us"]) == (
        11_413, 6_276, 5_137, 124_165)
    rows = {r["router"]: r for r in a["rows"]}
    assert rows["STTL"]["install_minus_result_KSCY_us"] == 2_156


def test_the_brief_report_and_pooled_statistics(G, tmp_path, capsys):
    """Synthetic episodes: endpoints send at 100.5 and 100.54 ms, each hop
    of flooding takes 0.9 ms, reflooding 0.06 ms, installation 20 ms after
    receipt, and zebra's request comes 0.4 ms before each installation."""
    k, f, want = SE.build(G, "DNVR-KSCY")
    write(tmp_path, "DNVR-KSCY", k, f, "000")
    k, f, _ = SE.build(G, "LOSA-SNVA")
    write(tmp_path, "LOSA-SNVA", k, f, "000")
    assert EE.main([str(tmp_path / "DNVR-KSCY"), str(tmp_path / "LOSA-SNVA"), "--brief"]) == 0
    out = capsys.readouterr().out
    assert "DNVR-KSCY 000  origination DNVR +100.500 KSCY +100.540  all informed by" in out
    assert "DPI->NAT loop" in out and "LOSA-SNVA 000" in out
    line = lambda key: next(l for l in out.splitlines() if l.strip().startswith(key))
    assert line("origination (gamma), after t0").endswith(
        "n=4   min  100.500  median  100.520  max  100.540")
    assert "min    0.900  median    0.900  max    0.900" in line("receipt at an endpoint's neighbour")
    assert "min    0.060  median    0.060  max    0.060" in line("reflood, after receipt")
    assert "min   20.000  median   20.000  max   20.000" in line("installation elsewhere, after receipt")
    assert "min    0.400  median    0.400  max    0.400" in line("zebra request to the installation")
    assert "monitor's line after zebra's result: 0 of" in out
    assert "episodes with the monitor over 1 ms behind zebra: 0; with t0 stamped late: 0" in out
    assert "2 of 2 episodes complete" in out


def probe_file(G, failure, te=(), lost=(), owner_of_te="HSTN"):
    """Tenant A's three probe runs in the icmp6 prober's format, every 5 ms
    from 20 ms before t0 to 150 ms after it. In the FW->DPI run the probes
    sent at the times in `te` (us after t0) expire at `owner_of_te` and
    those in `lost` come back with nothing; besides, WASH answers one probe
    with time exceeded 10 ms before t0, the send at +10 ms fails and LOSA
    answers one probe at +130 ms as unreachable. Every other probe is
    answered by its destination 0.3 ms after it is sent."""
    idx = TB.node_index(G)
    lb = lambda v: TB.loopback(idx[v]).split("/")[0]
    out = []
    for src, dst, label in IR.chain_segments():
        tag = f"{failure},A,{label},{src},{dst},3"
        out.append(f"#!probe={tag} t0_ns={(SE.T0 - 21_000) * 1000} prober=icmp6 "
                   f"interval_us=5000 count=35 id=7")
        for k, t in enumerate(range(-20_000, 150_001, 5_000)):
            send = (SE.T0 + t) * 1000
            line = f"{k} {send} R {lb(dst)} {send + 300_000}"
            if label == "FW->DPI":
                if t in te:
                    line = f"{k} {send} TE {lb(owner_of_te)} {send + 300_000}"
                elif t in lost:
                    line = f"{k} {send} - - -"
                elif t == -10_000:
                    line = f"{k} {send} TE {lb('WASH')} {send + 300_000}"
                elif t == 10_000:
                    line = f"{k} {send} E101 - -"
                elif t == 130_000:
                    line = f"{k} {send} U0 {lb('LOSA')} {send + 300_000}"
            out.append(line)
        out.append(f"#!probe-end t_ns={(SE.T0 + 151_000) * 1000} sent=35 errors=1")
    return "\n".join(out) + "\n"


def in_window(a, b):
    """The probe times (us after t0) from a up to, not including, b."""
    return [t for t in range(-20_000, 150_001, 5_000) if a <= t < b]


def test_probes_are_compared_with_the_predicted_loop(G, tmp_path, capsys):
    """The synthetic LOSA-SNVA loop runs from LOSA's installation (20 ms)
    to HSTN's (121.4 ms), after LOSA's repair, which it activates at
    +0.030 ms. With no loopback routes in the capture the probes are
    compared with the locator walk: 21 go out inside the loop, one is lost
    and the other twenty expire at HSTN, a router of the cycle; the probe
    sent at t0 is lost before LOSA detects the failure and the one at 5 ms
    on its repair."""
    k, f, want = SE.build(G, "LOSA-SNVA")
    a, b = want["install"][("LOSA", "SNVA")], want["install"][("HSTN", "SNVA")]
    assert want["repair"][("LOSA", "SNVA")] == 30
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(
        probe_file(G, "LOSA-SNVA", te=in_window(a + 5_000, b), lost=[0, 5_000, a]))
    g = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}
    fw = g["FW->DPI"]
    assert (fw["probe_runs"], fw["probe_windows"], fw["probe_loop_us"]) == ("icmp6", "locator", 101_400)
    assert (fw["probe_in_loop"], fw["probe_te_in_loop"], fw["probe_lost_in_loop"],
            fw["probe_te_elsewhere"], fw["probe_lost_detection"], fw["probe_lost_repair"],
            fw["probe_lost"], fw["probe_unreachable"], fw["probe_errors"],
            fw["probe_rtt_us"]) == (21, 20, 1, 1, 1, 1, 0, 1, 1, 300)
    assert fw["probe_events"] == ("TE WASH -10.000; lost 0.000 before LOSA detected; "
                                  "lost 5.000 on LOSA's repair; ENETUNREACH 10.000; "
                                  "lost 20.000 in the loop; U0 LOSA 130.000")
    assert (g["DPI->NAT"]["probe_in_loop"], g["DPI->NAT"]["probe_lost"]) == (0, 0)
    EE.report(EE.analyse(G, stem))
    out = capsys.readouterr().out
    assert ("probes: 21 sent in the loop, 20 expired in its cycle, 1 lost; other outcomes: "
            "1 expired elsewhere, 1 lost before the PLR detected the failure, "
            "1 lost on the repair, 1 unreachable, 1 not sent") in out
    assert "windows from the locator routes (loop 101.400 ms); median round trip 0.300 ms" in out
    assert "probes: all delivered" in out


def test_probes_use_the_loopback_routes_windows(G, tmp_path):
    """With the loopback routes installed 0.3 ms after the locators', the
    probes' loop runs from 20.3 to 121.7 ms; the probe sent at 20 ms meets
    it within REACH_US and its expiry at HSTN counts."""
    k, f, want = SE.build(G, "LOSA-SNVA", loopback_lag_us=300)
    a = want["install_loopback"][("LOSA", "SNVA")]
    b = want["install_loopback"][("HSTN", "SNVA")]
    assert (a, b) == (20_300, 121_700)
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(probe_file(G, "LOSA-SNVA", te=in_window(a - 1_000, b)))
    fw = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}["FW->DPI"]
    assert (fw["probe_windows"], fw["probe_loop_us"], fw["loop_us"]) == ("loopback", 101_400, 101_400)
    assert (fw["probe_in_loop"], fw["probe_te_in_loop"], fw["probe_te_elsewhere"]) == (21, 21, 1)


def test_a_probe_sent_long_before_the_loop_is_not_counted_in_it(G, tmp_path):
    k, f, want = SE.build(G, "LOSA-SNVA", loopback_lag_us=1_500)
    a = want["install_loopback"][("LOSA", "SNVA")]
    b = want["install_loopback"][("HSTN", "SNVA")]
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(probe_file(G, "LOSA-SNVA", te=in_window(a - 1_500, b)))
    fw = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}["FW->DPI"]
    assert (fw["probe_in_loop"], fw["probe_te_in_loop"], fw["probe_te_elsewhere"]) == (20, 20, 2)
    assert fw["probe_events"].startswith("TE WASH -10.000; ENETUNREACH 10.000; TE HSTN 20.000")


def test_without_every_loopback_route_the_locator_windows_are_used(G, tmp_path):
    k, f, want = SE.build(G, "LOSA-SNVA", loopback_lag_us=300)
    lb = TB.loopback(TB.node_index(G)["SNVA"]).split("/")[0]
    k = [x for x in k if not (x.startswith("HSTN") and f" {lb} nhid" in x)]
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(probe_file(G, "LOSA-SNVA"))
    fw = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}["FW->DPI"]
    assert fw["probe_windows"] == "locator"


def test_a_probe_expiring_outside_the_cycle_does_not_confirm_the_loop(G, tmp_path):
    k, f, want = SE.build(G, "LOSA-SNVA")
    a, b = want["install"][("LOSA", "SNVA")], want["install"][("HSTN", "SNVA")]
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(
        probe_file(G, "LOSA-SNVA", te=in_window(a, b), owner_of_te="ATLA"))
    fw = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}["FW->DPI"]
    assert (fw["probe_in_loop"], fw["probe_te_in_loop"], fw["probe_te_elsewhere"]) == (21, 0, 22)


def test_a_loop_between_two_probes(G, tmp_path, capsys):
    """A loop shorter than the probe interval may have no probe in it."""
    k, f, want = SE.build(G, "LOSA-SNVA", install_us=21_200)
    for i, line in enumerate(k):
        if line.startswith("HSTN") and "fc00:0:" in line and " nhid " in line and "Deleted" not in line:
            k[i] = SE.kline("HSTN", SE.T0 + 23_000, line.split("] ", 1)[1])
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(probe_file(G, "LOSA-SNVA"))
    a = EE.analyse(G, stem)
    fw = {x["segment"]: x for x in a["segments"]}["FW->DPI"]
    assert (fw["probe_loop_us"], fw["probe_in_loop"]) == (1_800, 0)
    assert EE.probe_text(fw) == ("probes: none sent in the loop; other outcomes: "
                                 "1 expired elsewhere, 1 unreachable, 1 not sent")
    assert "predicted loops with a probe sent in them: 0 of 1; with one expired in the cycle: 0 of 0" in \
        "\n".join(EE.pooled(G, [a]))


def test_busybox_probe_runs_are_named_but_not_compared(G, tmp_path):
    k, f, _ = SE.build(G, "LOSA-SNVA")
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(
        f"#!probe=LOSA-SNVA,A,FW->DPI,LOSA,SNVA,1 t0_ns={SE.T0 * 1000}\n"
        " 1  fc00:aaaa::9  0.200 ms  0.190 ms\n")
    fw = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}["FW->DPI"]
    assert (fw["probe_runs"], fw["probe_in_loop"], fw["probe_windows"]) == ("traceroute6", None, "")


def test_pooled_probe_totals(G, tmp_path, capsys):
    k, f, want = SE.build(G, "LOSA-SNVA")
    a, b = want["install"][("LOSA", "SNVA")], want["install"][("HSTN", "SNVA")]
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(
        probe_file(G, "LOSA-SNVA", te=in_window(a + 5_000, b), lost=[0, 5_000, a]))
    assert EE.main([str(tmp_path / "LOSA-SNVA"), "--brief"]) == 0
    out = capsys.readouterr().out
    assert "FW->DPI loop 101.400" in out and "probes: 21 sent in the loop, 20 expired in its cycle" in out
    assert "chain probes in predicted loops: 21 sent, 20 expired in the loop's cycle, 1 lost, 0 delivered" in out
    assert "predicted loops with a probe sent in them: 1 of 1; with one expired in the cycle: 1 of 1" in out
    assert ("other chain probe outcomes: 1 expired elsewhere, 1 lost before the PLR detected "
            "the failure, 0 lost on the way back, 1 lost on the repair, 0 lost otherwise, "
            "1 unreachable, 1 not sent") in out


def test_a_probe_lost_on_the_way_back(G, tmp_path):
    """Replies from SNVA to LOSA travel on LOSA's loopback route. In the
    synthetic LOSA-SNVA episode SNVA installs it at 20.34 ms and DNVR, whose
    old route to LOSA ran through SNVA, at 121.74 ms, so replies loop
    SNVA-DNVR in between. With HSTN's route to SNVA's loopback moved to
    30 ms the forward loop closes then, and a probe lost at 50 ms is put
    down to its reply."""
    k, f, want = SE.build(G, "LOSA-SNVA", loopback_lag_us=300)
    snva = TB.loopback(TB.node_index(G)["SNVA"]).split("/")[0]
    k = [SE.kline("HSTN", SE.T0 + 30_000, x.split("] ", 1)[1])
         if x.startswith("HSTN") and f" {snva} nhid" in x else x for x in k]
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(probe_file(G, "LOSA-SNVA", lost=[50_000]))
    fw = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}["FW->DPI"]
    assert (fw["probe_windows"], fw["probe_loop_us"], fw["probe_reply_loop_us"]) == (
        "loopback", 9_700, 102_260)
    assert (fw["probe_lost_reply"], fw["probe_lost"], fw["probe_lost_repair"]) == (1, 0, 0)
    assert "lost 50.000, reply into the loop SNVA-DNVR" in fw["probe_events"]
    assert "1 lost on the way back" in EE.probe_text(fw)


def test_a_send_that_fails_before_the_plr_detects(G, tmp_path):
    """IPLS-KSCY 001 of pilot 7: KSCY, the PLR, was also the source, and
    its send at +0.420 ms failed with ENOBUFS before KSCY had noticed the
    carrier loss. Here LOSA activates its repair at +0.030 ms; a send that
    fails at t0 is put before that."""
    k, f, want = SE.build(G, "LOSA-SNVA")
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    text = probe_file(G, "LOSA-SNVA").replace(f" {SE.T0 * 1000} R ", f" {SE.T0 * 1000} E105 ", 1)
    stem.with_suffix(".probe").write_text(text.replace(
        f"{SE.T0 * 1000} E105 fc00:aaaa::9 {SE.T0 * 1000 + 300_000}", f"{SE.T0 * 1000} E105 - -"))
    fw = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}["FW->DPI"]
    assert fw["probe_errors"] == 2
    assert "ENOBUFS 0.000 before LOSA detected" in fw["probe_events"]


def test_a_probe_that_fails_before_t0_shows_t0_is_late(G, tmp_path):
    """The DNVR-SNVA rehearsal of 12 October 2026: SNVA, the peer endpoint,
    could not send 9 ms before DNVR's monitor stamped the failure. Here
    LOSA's probe at -5 ms fails."""
    k, f, _ = SE.build(G, "LOSA-SNVA")
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    send = (SE.T0 - 5_000) * 1000
    snva = TB.loopback(TB.node_index(G)["SNVA"]).split("/")[0]
    text = probe_file(G, "LOSA-SNVA").replace(
        f" {send} R {snva} {send + 300_000}", f" {send} E105 - -", 1)
    stem.with_suffix(".probe").write_text(text)
    a = EE.analyse(G, stem)
    assert a["t0_late_us"] == 5_000 and a["rows"][0]["t0_late_us"] == 5_000
    assert "t0 stamped at least 5.0 ms late: LOSA's probe could not be sent then" in a["problems"]


def test_a_probe_that_fails_after_t0_says_nothing_about_it(G, tmp_path):
    k, f, _ = SE.build(G, "LOSA-SNVA")
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    stem.with_suffix(".probe").write_text(probe_file(G, "LOSA-SNVA"))     # E101 at +10 ms
    a = EE.analyse(G, stem)
    assert a["t0_late_us"] == 0 and not any("t0 stamped" in p for p in a["problems"])


@pytest.mark.parametrize("failure", ["NYCM-WASH", "ATLA-WASH"])
def test_the_controls_are_read_with_their_probes(G, tmp_path, failure):
    """Calibration session 1 (12 October 2026): every ATLA-WASH and
    NYCM-WASH episode stopped with "'int' object is not callable". WASH,
    last in router order, installs at these failures, and its installation
    time had replaced the function that computes installation times."""
    k, f, _ = SE.build(G, failure, loopback_lag_us=300)
    stem = write(tmp_path, failure, k, f)
    stem.with_suffix(".probe").write_text(probe_file(G, failure))
    a = EE.analyse(G, stem)
    assert {r["router"]: r["theta_us"] for r in a["rows"]}["WASH"] is not None
    assert {g["probe_runs"] for g in a["segments"]} == {"icmp6"}


def test_probes_delivered_inside_a_predicted_loop_are_placed(G, tmp_path, capsys):
    """Calibration session 1: of 115 probes sent in predicted loops, 90
    expired in the cycle and 2 were lost; the report did not say whether
    the other 23 came back from the destination or were never sent. A
    probe that comes back is now counted and placed in its window, so that
    edge effects (a probe crossing the cycle before the loop forms, or
    after it breaks) can be told from windows that are wrong."""
    k, f, want = SE.build(G, "LOSA-SNVA")
    a, b = want["install"][("LOSA", "SNVA")], want["install"][("HSTN", "SNVA")]
    stem = write(tmp_path, "LOSA-SNVA", k, f)
    te = [t for t in in_window(a, b) if t not in (a, a + 40_000)]
    stem.with_suffix(".probe").write_text(probe_file(G, "LOSA-SNVA", te=te))
    fw = {x["segment"]: x for x in EE.analyse(G, stem)["segments"]}["FW->DPI"]
    assert (fw["probe_in_loop"], fw["probe_te_in_loop"], fw["probe_delivered_in_loop"]) == (21, 19, 2)
    assert fw["probe_delivered_in_loop_at"] == "+0.000/101.400 +40.000/101.400"
    assert "2 delivered" in EE.probe_text(fw)
    assert EE.main([str(tmp_path / "LOSA-SNVA"), "--brief"]) == 0
    assert ("delivered in a predicted loop, sent: before the window opened 0, in its first ms 1, "
            "in its last ms 0, further inside 1") in capsys.readouterr().out


def test_pooled_probes_by_failure(G, tmp_path, capsys):
    for failure in ("LOSA-SNVA", "DNVR-KSCY"):
        k, f, _ = SE.build(G, failure)
        stem = write(tmp_path, failure, k, f)
        stem.with_suffix(".probe").write_text(probe_file(G, failure, lost=[100_000]))
    EE.main([str(tmp_path / "LOSA-SNVA"), str(tmp_path / "DNVR-KSCY"), "--brief"])
    out = capsys.readouterr().out
    assert "  by failure: loops predicted, with a probe sent in them, confirmed;" in out
    assert any(l.startswith("    DNVR-KSCY ") for l in out.splitlines())
    assert any(l.startswith("    LOSA-SNVA ") for l in out.splitlines())
    assert "lost on a repair or with no explanation" in out

