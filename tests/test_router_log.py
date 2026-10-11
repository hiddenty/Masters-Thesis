"""Router logs: parsing (L1-L3) and the derived events (E1-E5).

The message formats are FRR 10.2.1's own (see tests/synthetic_episode.py for
the format strings). Nothing here needs the lab; the in-container scripts are
run with the local interpreter on a temporary file.
"""
import ipaddress
import subprocess
import sys

import pytest

import campaign as C
import router_log as RL
import synthetic_episode as SE
import testbed as TB
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


def parse(lines):
    return RL.parse_lines([l + "\n" for l in lines])


# --- L1, L2: accounting and timestamps -------------------------------------------

def test_every_line_is_classified():
    lines = ["#!frrlog node=LOSA from=0 size=10 tz=+0000 status=ok",
             SE.fline("LOSA", SE.T0, "ISIS", SE.rcvd_head("eth10")),
             "LOSA\t2026/10/11 07:10:00 ISIS: [QZG7B-NWRZB] stamped to the second",
             "LOSA\t2026/10/11 07:10:00.123 ISIS: [QZG7B-NWRZB] stamped to the millisecond",
             "LOSA\tcontinuation of a multi-line message",
             "",
             "not a router line"]
    p = parse(lines)
    assert p.balanced()
    assert (len(p.entries), len(p.header_lines), len(p.imprecise), len(p.continuations),
            len(p.blanks), len(p.unparsed)) == (1, 1, 2, 1, 1, 1)


def test_stamps_are_utc_microseconds():
    p = parse([SE.fline("LOSA", SE.T0 + 123_456, "ISIS", SE.rcvd_head("eth10"))])
    assert p.entries[0].t_us == SE.T0 + 123_456


def test_the_header_offset_converts_local_time_to_utc():
    """A container left on UTC+1 prints an hour ahead; its header says so."""
    p = parse(["#!frrlog node=LOSA from=0 size=10 tz=+0100 status=ok",
               SE.fline("LOSA", SE.T0, "ISIS", SE.rcvd_head("eth10"), offset_h=1),
               SE.fline("HSTN", SE.T0, "ISIS", SE.rcvd_head("eth9"))])
    assert [e.t_us for e in p.entries] == [SE.T0, SE.T0]


def test_unique_id_and_error_code_prefixes_are_optional():
    base = f"LOSA\t{SE.fstamp(SE.T0)} ISIS: "
    msg = SE.rcvd("0000.0000.0009.00-00", 5, "eth12")
    for line in (base + msg, base + f"[{SE.XID}] " + msg,
                 base + f"[{SE.XID}][EC 100663314] " + msg):
        [e] = parse([line]).entries
        assert e.kind == "rcvd" and e.f["lsp"] == "0000.0000.0009.00-00"


# --- L3: the messages ----------------------------------------------------------

def test_each_message_is_recognised():
    p = parse([SE.fline("HSTN", SE.T0, "ISIS", m) for m in (
        SE.rcvd("0000.0000.0007.00-00", 0x2C, "eth10"),
        SE.sending("0000.0000.0007.00-00", 0x2C, "eth9"),
        SE.refreshed("0000.0000.0004.00-00", 0x31),
        SE.adjchange("LOSA", "eth10"),
        "ISIS (1): LSP L2 refresh timer expired. Refreshing LSP...")]
        + [SE.fline("HSTN", SE.T0, "ZEBRA", m) for m in (
            SE.dp_send("fc00:0:9::/48"), SE.dp_result("fc00:0:9::/48"))])
    kinds = [e.kind for e in p.entries]
    assert kinds == ["rcvd", "send", "regen", "adj", "sched", "dp_send", "dp_result"]
    rcvd, send, regen, adj, sched, dps, dpr = p.entries
    assert (rcvd.f["seq"], rcvd.f["iface"]) == (0x2C, "eth10")
    assert (send.f["seq"], send.f["iface"]) == (0x2C, "eth9")
    assert (regen.f["how"], regen.f["seq"]) == ("Refreshed our", 0x31)
    assert (adj.f["peer"], adj.f["iface"], adj.f["old"], adj.f["new"]) == ("losa", "eth10", "Up", "Down")
    assert sched.f["text"].startswith("LSP L2 refresh timer expired")
    assert dps.f["prefix"] == ipaddress.IPv6Network("fc00:0:9::/48") and dps.f["op"] == "ROUTE_UPDATE"
    assert (dpr.f["table"], dpr.f["result"]) == (254, "SUCCESS")


def test_the_receive_header_line_is_not_a_receipt():
    """process_lsp logs 'Rcvd L2 LSP on <iface>' before it knows the LSP."""
    [e] = parse([SE.fline("HSTN", SE.T0, "ISIS", SE.rcvd_head("eth10"))]).entries
    assert e.kind == "other"


def test_circuit_scoped_sends_and_first_builds_are_read():
    p = parse([SE.fline("HSTN", SE.T0, "ISIS",
                        "ISIS-Upd (1): Sending Circuit scoped L2 LSP 0000.0000.0004.00-00, "
                        "seq 0x00000003, cksum 0x1a2b, lifetime 1199s on eth9"),
               SE.fline("HSTN", SE.T0, "ISIS",
                        "ISIS-Upd (1): Building L2 LSP 0000.0000.0004.00-00, len 211, "
                        "seq 0x00000001, cksum 0x1a2b, lifetime 1200s refresh 900s")])
    assert [e.kind for e in p.entries] == ["send", "regen"]
    assert p.entries[1].f["how"] == "Building"


# --- identifiers -----------------------------------------------------------------

def test_lsp_ids_follow_the_net_of_each_router(G):
    owners = RL.lsp_owner(G)
    assert len(owners) == G.number_of_nodes()
    for v, i in TB.node_index(G).items():
        assert RL.own_lsp(G, v) == f"0000.0000.{i:04d}.00-00"
        assert TB.isis_net(i) == f"49.0001.{RL.sysid(i)}.00"


def test_failed_interface_is_the_one_the_campaign_downs(G):
    for a, b in TB.links(G):
        node, iface, peer = C.link_interface(G, f"{a}-{b}")
        assert RL.failed_interface(G, f"{a}-{b}") == iface


# --- E1-E5 -----------------------------------------------------------------------

def test_events_of_a_complete_episode(G):
    k, f, want = SE.build(G, "LOSA-SNVA")
    x = RL.episode(G, parse(f).entries, "LOSA-SNVA", SE.T0, prefixes=["fc00:0:9::/48"])
    assert x["problems"] == []
    for e in ("LOSA", "SNVA"):
        r = x["endpoints"][e]
        assert r["origination_us"] - SE.T0 == want["send"][e]
        assert r["regen_us"] - SE.T0 == want["send"][e] - 50
        assert r["adj_down_us"] - SE.T0 == want["det"][e] + 300
        assert r["seq"] == SE.SEQ
        assert any("instability timer" in text for _, text in r["sched"])
    for v, t in want["receipt"].items():
        r = x["receipts"][v]
        assert r["t_us"] - SE.T0 == t
        assert r["reflood_us"] - r["t_us"] == want["reflood"]
    dp = x["dplane"][("LOSA", ipaddress.IPv6Network("fc00:0:9::/48"))]
    assert RL.programming(dp)["result"] == "SUCCESS"


def test_an_old_lsp_retransmitted_after_t0_is_not_a_receipt(G):
    """A neighbour may resend the pre-failure LSP after t0; only an LSP at or
    above the endpoint's first post-failure sequence number informs."""
    _, f, want = SE.build(G, "LOSA-SNVA")
    lsp = RL.own_lsp(G, "LOSA")
    early = SE.fline("HSTN", SE.T0 + 50, "ISIS", SE.rcvd(lsp, SE.SEQ - 1, "eth10"))
    x = RL.episode(G, parse(f + [early]).entries, "LOSA-SNVA", SE.T0)
    assert x["receipts"]["HSTN"]["t_us"] - SE.T0 == want["receipt"]["HSTN"]


def test_lsps_before_t0_are_ignored(G):
    _, f, want = SE.build(G, "LOSA-SNVA")
    lsp = RL.own_lsp(G, "SNVA")
    before = SE.fline("ATLA", SE.T0 - 10, "ISIS", SE.rcvd(lsp, SE.SEQ + 5, "eth1"))
    x = RL.episode(G, parse(f + [before]).entries, "LOSA-SNVA", SE.T0)
    assert x["receipts"]["ATLA"]["t_us"] - SE.T0 == want["receipt"]["ATLA"]


def test_the_earlier_endpoint_informs_and_the_later_is_recorded(G):
    _, f, want = SE.build(G, "LOSA-SNVA")
    x0 = RL.episode(G, parse(f).entries, "LOSA-SNVA", SE.T0)
    first = x0["receipts"]["HSTN"]["from"]
    later = "SNVA" if first == "LOSA" else "LOSA"
    extra = SE.fline("HSTN", SE.T0 + want["receipt"]["HSTN"] + 700, "ISIS",
                     SE.rcvd(RL.own_lsp(G, later), SE.SEQ, "eth9"))
    x = RL.episode(G, parse(f + [extra]).entries, "LOSA-SNVA", SE.T0)
    r = x["receipts"]["HSTN"]
    assert (r["from"], r["second_from"]) == (first, later)
    assert r["second_us"] - r["t_us"] == 700


def test_a_missing_regeneration_is_reported_not_guessed(G):
    _, f, _ = SE.build(G, "LOSA-SNVA")
    lsp = RL.own_lsp(G, "LOSA")
    kept = [l for l in f if "Refreshed our" not in l or lsp not in l]
    x = RL.episode(G, parse(kept).entries, "LOSA-SNVA", SE.T0)
    assert "LOSA: no LSP regeneration logged after t0" in x["problems"]
    assert "LOSA: no LSP transmission logged after t0" in x["problems"]


def test_no_receipt_is_a_problem(G):
    _, f, _ = SE.build(G, "LOSA-SNVA")
    kept = [l for l in f if not l.startswith("WASH\t")]
    x = RL.episode(G, parse(kept).entries, "LOSA-SNVA", SE.T0)
    assert x["receipts"]["WASH"] is None
    assert any(p.startswith("WASH: no post-failure LSP") for p in x["problems"])


# --- collection ------------------------------------------------------------------

ZF, IF = TB.LOG_FILES["zebra"], TB.LOG_FILES["isisd"]


def test_marks_read_each_file_and_the_zone(G):
    got = {v: (0, "48211\n9120\n+0000\n") for v in G}
    got["ATLA"] = (1, "Error response from daemon: container not running")
    m = RL.marks(G, run=lambda cmds: {v: got[v] for v in cmds})
    assert m["CHIN"] == {"from": {ZF: 48211, IF: 9120}, "tz": "+0000"}
    assert m["ATLA"]["from"] == {ZF: -1, IF: -1} and "not running" in m["ATLA"]["error"]


def section(path, frm, size, body):
    return f"#!file={path} from={frm} size={size} lines={len(body)}\n" + "".join(
        b + "\n" for b in body)


def test_collect_tags_every_line_of_both_logs_and_reports_trouble(G, tmp_path):
    marks = {v: {"from": {ZF: 100, IF: 50}, "tz": "+0000"} for v in G}
    z = SE.fline("X", SE.T0, "ZEBRA", "z").split("\t", 1)[1]
    i = SE.fline("X", SE.T0, "ISIS", "i").split("\t", 1)[1]
    got = {v: (0, section(ZF, 100, 900, [z, z]) + section(IF, 50, 80, [i])) for v in G}
    got["DNVR"] = (0, section(ZF, 0, 60, [z]) + section(IF, 50, 80, [i]))  # zebra's log shrank
    got["HSTN"] = (0, section(ZF, 100, 900, [z]) + section(IF, 50, -1, []))  # no isisd log
    got["KSCY"] = (1, "OCI runtime exec failed")
    path = tmp_path / "000.frr"
    out = RL.collect(G, marks, path, run=lambda cmds: {v: got[v] for v in cmds})
    p = RL.parse_lines(path.read_text().splitlines(keepends=True))
    assert p.balanced() and not p.unparsed
    assert p.headers[("DNVR", ZF)]["status"] == "reset"
    assert p.headers[("HSTN", IF)]["status"] == "missing"
    assert p.headers[("KSCY", ZF)]["status"] == p.headers[("KSCY", IF)]["status"] == "error"
    assert out["per_router"]["ATLA"] == 3 and out["per_router"]["KSCY"] == 0
    assert len(out["problems"]) == 3
    assert {e.daemon for e in p.entries} == {"ZEBRA", "ISIS"}


def test_collect_passes_each_files_mark_to_the_container(G, tmp_path):
    marks = {v: {"from": {ZF: 100, IF: 50}, "tz": "+0000"} for v in G}
    seen = {}

    def run(cmds):
        seen.update(cmds)
        return {v: (0, section(ZF, 100, 100, []) + section(IF, 50, 50, [])) for v in cmds}
    RL.collect(G, marks, tmp_path / "x.frr", run=run)
    assert seen["LOSA"][-4:] == [ZF, "100", IF, "50"]


def test_the_container_reader_starts_each_file_at_its_mark(tmp_path):
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text("line one\nline two\nline three\n")
    b.write_text("partial last line")
    out = subprocess.run([sys.executable, "-c", RL.PY_READ, str(a), "9", str(b), "999",
                          str(tmp_path / "none"), "5"],
                         capture_output=True, text=True, check=True).stdout
    secs = RL.sections(out)
    assert secs[str(a)] == (9, 29, ["line two", "line three"])
    assert secs[str(b)] == (0, 17, ["partial last line"])     # shrank: read from 0
    assert secs[str(tmp_path / "none")] == (5, -1, [])


def test_the_container_mark_prints_each_size_and_the_zone(tmp_path):
    log = tmp_path / "frr.log"
    log.write_text("x" * 37)
    out = subprocess.run([sys.executable, "-c", RL.PY_MARK, str(log), str(tmp_path / "none")],
                         capture_output=True, text=True, check=True,
                         env={"TZ": "UTC", "PATH": "/usr/bin:/bin"}).stdout.split()
    assert out == ["37", "-1", "+0000"]


def test_zebra_programming_is_the_request_behind_the_installation(G):
    """The programming event is the last main-table request at or before the
    kernel's installation, and its result is the one that carries the same
    context; the withdrawal and an earlier request are counted. A request
    whose result is missing has no result, rather than another's."""
    p = "fc00:0:9::/48"
    z = lambda t, msg: SE.fline("LOSA", SE.T0 + t, "ZEBRA", msg)
    lines = [z(500, f"0:{p} Dplane route update ctx 0xaaaa op ROUTE_DELETE"),
             z(700, f"default(0:254):{p} Processing dplane result ctx 0xaaaa, op ROUTE_DELETE result SUCCESS"),
             z(15_000, f"0:{p} Dplane route update ctx 0xdddd op ROUTE_INSTALL"),
             z(20_000, f"0:{p} Dplane route update ctx 0xbbbb op ROUTE_INSTALL"),
             z(20_100, f"default(0:254):{p} Processing dplane result ctx 0xcccc, op ROUTE_UPDATE result SUCCESS"),
             z(20_300, f"default(0:254):{p} Processing dplane result ctx 0xbbbb, op ROUTE_INSTALL result SUCCESS")]
    x = RL.episode(G, parse(lines).entries, "LOSA-SNVA", SE.T0, prefixes=[p])
    dp = x["dplane"][("LOSA", ipaddress.IPv6Network(p))]
    d = RL.programming(dp, SE.T0 + 20_250)
    assert (d["withdrawn_us"], d["first_us"], d["send_us"], d["result_us"]) == (
        SE.T0 + 500, SE.T0 + 15_000, SE.T0 + 20_000, SE.T0 + 20_300)
    assert (d["requests"], d["op"], d["result"], d["other"]) == (2, "ROUTE_INSTALL", "SUCCESS", [])
    first = RL.programming(dp)          # no installation time: the first request
    assert (first["send_us"], first["result_us"]) == (SE.T0 + 15_000, None)


def test_a_repair_table_request_is_not_a_programming_request(G):
    """DNVR in the second pilot (DNVR-KSCY 000, KSCY's locator): zebra's
    request at +11.035 ms was for table 100, which only its result line
    names; the main-table request behind the installation came at
    +122.231 ms."""
    p = "fc00:0:6::/48"
    z = lambda t, msg: SE.fline("DNVR", SE.T0 + t, "ZEBRA", msg)
    lines = [z(10_754, f"0:254:{p}: Failed to enqueue dataplane install"),
             z(11_035, f"0:{p} Dplane route update ctx 0x789102af6020 op ROUTE_UPDATE"),
             z(11_244, f"default(0:100):{p} Processing dplane result ctx 0x789102af6020, "
                       f"op ROUTE_UPDATE result SUCCESS"),
             z(122_231, f"0:{p} Dplane route update ctx 0x789102af6490 op ROUTE_UPDATE"),
             z(122_442, f"default(0:254):{p} Processing dplane result ctx 0x789102af6490, "
                        f"op ROUTE_UPDATE result SUCCESS")]
    x = RL.episode(G, parse(lines).entries, "DNVR-KSCY", SE.T0, prefixes=[p])
    dp = x["dplane"][("DNVR", ipaddress.IPv6Network(p))]
    for theta in (SE.T0 + 122_409, None):
        d = RL.programming(dp, theta)
        assert (d["send_us"], d["result_us"], d["requests"], d["first_us"]) == (
            SE.T0 + 122_231, SE.T0 + 122_442, 1, SE.T0 + 122_231)
        assert d["other"] == [(100, SE.T0 + 11_035)]


def test_a_reused_context_pairs_each_request_with_its_own_result(G):
    """zebra frees a context after its result and reuses the memory: the
    same pointer appears for the table-100 request and the later main-table
    one."""
    p = "fc00:0:6::/48"
    z = lambda t, msg: SE.fline("DNVR", SE.T0 + t, "ZEBRA", msg)
    lines = [z(11_000, f"0:{p} Dplane route update ctx 0xfeed op ROUTE_UPDATE"),
             z(11_200, f"default(0:100):{p} Processing dplane result ctx 0xfeed, op ROUTE_UPDATE result SUCCESS"),
             z(122_000, f"0:{p} Dplane route update ctx 0xfeed op ROUTE_UPDATE"),
             z(122_400, f"default(0:254):{p} Processing dplane result ctx 0xfeed, op ROUTE_UPDATE result SUCCESS")]
    x = RL.episode(G, parse(lines).entries, "DNVR-KSCY", SE.T0, prefixes=[p])
    qs = RL.requests(x["dplane"][("DNVR", ipaddress.IPv6Network(p))])
    assert [(q["send_us"] - SE.T0, q["table"], q["result_us"] - SE.T0) for q in qs] == [
        (11_000, 100, 11_200), (122_000, 254, 122_400)]


def test_ipv4_routes_in_zebra_lines_are_read_not_fatal(G):
    """The pilot of 11 October stopped on zebra's line for the management
    network's IPv4 default route; such lines are read and simply never match
    a chain locator."""
    lines = [SE.fline("LOSA", SE.T0, "ZEBRA",
                      "0:0.0.0.0/0 Dplane route update ctx 0x55d5c6f0a0d0 op ROUTE_INSTALL"),
             SE.fline("LOSA", SE.T0, "ZEBRA",
                      "default(0:254):0.0.0.0/0 Processing dplane result ctx 0x55d5c6f0a0d0, "
                      "op ROUTE_INSTALL result SUCCESS"),
             SE.fline("LOSA", SE.T0, "ZEBRA",
                      "0:fc00::/200 Dplane route update ctx 0x1 op ROUTE_INSTALL")]
    p = parse(lines)
    assert [e.kind for e in p.entries] == ["dp_send", "dp_result", "unreadable"]
    assert str(p.entries[0].f["prefix"]) == "0.0.0.0/0"
    x = RL.episode(G, p.entries, "LOSA-SNVA", SE.T0, prefixes=["fc00:0:9::/48"])
    assert x["dplane"] == {}


def test_message_shapes_count_lines_of_one_kind_together():
    lines = [SE.fline("LOSA", SE.T0 + i, "ZEBRA",
                      f"ID ({i}) Dplane nexthop update ctx 0x55d5c6f0a{i:03d} op NH_INSTALL")
             for i in range(3)]
    lines += [SE.fline("LOSA", SE.T0, "ZEBRA", SE.dp_send("fc00:0:9::/48")),
              SE.fline("LOSA", SE.T0, "ISIS", SE.rcvd("0000.0000.0009.00-00", 5, "eth12"))]
    p = parse(lines)
    got = RL.shapes(p.entries)
    assert got[0] == (3, "ZEBRA", "other: ID (N) Dplane nexthop update ctx 0x_ op NH_INSTALL")
    assert (1, "ZEBRA", "dp_send") in got and (1, "ISIS", "rcvd") in got
    assert "by daemon ISIS 1  ZEBRA 4" in RL.summary(p)


def test_the_trace_merges_log_and_kernel_lines_in_time(G, tmp_path, capsys):
    import synthetic_episode as SE2
    k, f, _ = SE2.build(G, "DNVR-KSCY")
    d = tmp_path / "DNVR-KSCY"
    d.mkdir()
    (d / "000.log").write_text("\n".join(k) + "\n")
    (d / "000.frr").write_text("\n".join(f) + "\n")
    RL.main([str(d / "000.frr"), "--trace", "DNVR:fc00:0:6::/48", "--window", "50"])
    out = capsys.readouterr().out
    block = out.split("trace DNVR containing 'fc00:0:6::/48':", 1)[1].splitlines()[1:5]
    assert [line.split()[1] for line in block] == ["KERNEL", "ZEBRA", "KERNEL", "ZEBRA"]
    assert block[0].split()[0] == "+0.030" and block[2].split()[0] == "+20.000"
