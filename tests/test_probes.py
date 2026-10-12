"""The probe reader (src/probes.py), on lines in BusyBox traceroute6's own
format: per probe, the responder's address when it changes, the round trip
as "X.XXX ms" and any mark such as !N, or "*" (traceroute.c, print and
print_delta_ms)."""
import pytest

import instrument as I
import probes as PR
import testbed as TB
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


T0 = 1_791_742_728_000_000_000

# SNVA probing KSCY at hop limit 3 (DNVR-KSCY, segment DPI->NAT): four
# arrivals, two probes that ran out of hops at SNVA and DNVR, an
# unreachable mark from DNVR, a lost probe, then arrivals again.
LINE = (" 3  fc00:aaaa::6  0.334 ms  0.301 ms  0.290 ms  0.288 ms"
        "  fc00:aaaa::9  0.120 ms  fc00:aaaa::3  0.150 ms"
        "  0.141 ms !N  *  fc00:aaaa::6  0.402 ms  0.390 ms")
RUN = [f"#!probe=DNVR-KSCY,A,DPI->NAT,SNVA,KSCY,3 t0_ns={T0}",
       "traceroute to fc00:aaaa::6 (fc00:aaaa::6), 3 hops max, 64 byte packets",
       LINE]


def test_a_traceroute_line_is_read_probe_by_probe():
    m = PR.HOPS_LINE.match(LINE)
    assert m["ttl"] == "3"
    got, tail = PR.parse_results(m["rest"])
    assert tail == ""
    assert got == [("fc00:aaaa::6", 0.334, ""), ("fc00:aaaa::6", 0.301, ""),
                   ("fc00:aaaa::6", 0.290, ""), ("fc00:aaaa::6", 0.288, ""),
                   ("fc00:aaaa::9", 0.120, ""), ("fc00:aaaa::3", 0.150, ""),
                   ("fc00:aaaa::3", 0.141, "!N"), (None, None, ""),
                   ("fc00:aaaa::6", 0.402, ""), ("fc00:aaaa::6", 0.390, "")]


def test_runs_with_and_without_the_end_stamp():
    end = T0 + 1_100_000_000
    text = "\n".join(RUN + [f"#!probe-end t_ns={end}", ""]
                     + [r.replace("DPI->NAT,SNVA,KSCY,3", "FW->DPI,LOSA,SNVA,1") for r in RUN[:2]]
                     + [" 1  fc00:aaaa::9  0.200 ms", "#!probe-timeout"])
    a, b = PR.parse(text)
    assert (a.segment, a.src, a.dst, a.hop_limit, a.ttl, len(a.results), a.end_ns) == (
        "DPI->NAT", "SNVA", "KSCY", 3, 3, 10, end)
    assert (b.segment, len(b.results), b.end_ns, b.timed_out) == ("FW->DPI", 1, None, True)
    assert PR.send_times_ns(b) is None


def test_send_times_spread_the_unexplained_time_evenly():
    """Ten probes, one lost (a 1 s wait), 1.1 s in all: the other 100 ms
    less the round trips is shared equally among the ten."""
    run = PR.parse("\n".join(RUN + [f"#!probe-end t_ns={T0 + 1_100_000_000}"]))[0]
    t = PR.send_times_ns(run)
    waits = [r[1] if r[0] else 1000.0 for r in run.results]
    share = (1_100_000_000 - sum(waits) * 1e6) / 10
    assert t[0] == T0
    assert t[1] - t[0] == pytest.approx(share + 0.334e6, abs=1)
    assert t[8] - t[7] == pytest.approx(share + 1000e6, abs=1)     # after the lost probe


def test_labels_name_the_router_and_what_happened(G):
    """Link 0's addresses are written fc00:bbbb:0::1 by the generator and
    printed fc00:bbbb::1 by the kernel; both name the same router."""
    run = PR.parse("\n".join(RUN))[0]
    owner = TB.address_to_node(G)
    seq = PR.labels(run, owner, "fc00:aaaa::6")
    assert seq == ["KSCY"] * 4 + ["SNVA TE", "DNVR TE", "DNVR !N", "*", "KSCY", "KSCY"]
    a, b = sorted(TB.links(G))[0]
    probe = PR.Run("X-Y", "A", "S", a, b, 1, T0, results=[("fc00:bbbb::1", 0.1, "")])
    assert PR.labels(probe, owner, None) == [f"{a} TE"]
    assert PR.runs_of(seq) == [("KSCY", 0, 4), ("SNVA TE", 4, 1), ("DNVR TE", 5, 1),
                               ("DNVR !N", 6, 1), ("*", 7, 1), ("KSCY", 8, 2)]


def test_the_summary_places_odd_probes_after_t0(G):
    run_text = "\n".join(RUN + [f"#!probe-end t_ns={T0 + 1_100_000_000}"])
    out = PR.summary(G, PR.parse(run_text), t0_ns=T0)
    assert out[0].startswith("DPI->NAT  SNVA->KSCY tenant A, hop limit 3: 10 probes")
    assert out[1] == "    KSCY x4 | SNVA TE x1 | DNVR TE x1 | DNVR !N x1 | * x1 | KSCY x2"
    assert out[2].startswith("    not at the destination (estimated send time after t0): #4 SNVA TE +")


def test_busybox_exiting_mid_run_leaves_its_error():
    """BusyBox traceroute6 exits on a failed send and prints why after the
    results already on the line (KSCY to CHIN, IPLS-KSCY 000 of step 6,
    stopped at probe 239)."""
    line = " 4  fc00:aaaa::2  0.401 ms  0.398 ms traceroute6: sendto: Network unreachable"
    got, tail = PR.parse_results(PR.HOPS_LINE.match(line)["rest"])
    assert got == [("fc00:aaaa::2", 0.401, ""), ("fc00:aaaa::2", 0.398, "")]
    assert tail == "traceroute6: sendto: Network unreachable"
    run = PR.parse("\n".join([RUN[0].replace("DPI->NAT,SNVA,KSCY,3", "NAT->LB,KSCY,CHIN,4"), line]))[0]
    assert run.error == "traceroute6: sendto: Network unreachable" and len(run) == 2


ICMP6 = [f"#!probe=DNVR-KSCY,A,DPI->NAT,SNVA,KSCY,3 t0_ns={T0} prober=icmp6 "
         f"interval_us=5000 count=5 id=17",
         f"0 {T0 + 1_000} R fc00:aaaa::6 {T0 + 401_000}",
         f"1 {T0 + 5_001_000} TE fc00:aaaa::3 {T0 + 5_300_000}",
         f"2 {T0 + 10_001_000} E101 - -",
         f"3 {T0 + 15_001_000} - - -",
         f"4 {T0 + 20_001_000} U0 fc00:bbbb::1 {T0 + 20_200_000}",
         f"#!probe-end t_ns={T0 + 20_400_000} sent=5 errors=1"]


def test_the_icmp6_prober_format(G):
    run = PR.parse("\n".join(ICMP6))[0]
    assert (run.prober, run.meta["id"], len(run)) == ("icmp6", "17", 5)
    assert run.probes[1] == (1, T0 + 5_001_000, "TE", "fc00:aaaa::3", T0 + 5_300_000)
    assert run.probes[2] == (2, T0 + 10_001_000, "E101", None, None)
    assert PR.send_times_ns(run) == [T0 + 1_000 + k * 5_000_000 for k in range(5)]
    a, b = sorted(TB.links(G))[0]
    assert PR.labels(run, TB.address_to_node(G), "fc00:aaaa::6") == [
        "KSCY", "DNVR TE", "send ENETUNREACH", "*", f"{a} U0"]
    out = PR.summary(G, [run], t0_ns=T0)
    assert out[0] == "DPI->NAT  SNVA->KSCY tenant A, hop limit 3: 5 probes (icmp6)"
    assert out[2].startswith("    not at the destination (send time after t0): #1 DNVR TE +5.0 ms")


def test_a_prober_that_could_not_open_its_socket():
    text = (f"#!probe=DNVR-KSCY,A,DPI->NAT,SNVA,KSCY,3 t0_ns={T0} prober=icmp6 error=1\n"
            "#!probe-error [Errno 1] Operation not permitted\n")
    run = PR.parse(text)[0]
    assert (run.prober, len(run), run.error) == ("icmp6", 0, "[Errno 1] Operation not permitted")


def test_a_capture_without_t0_does_not_stop_the_rest(G, tmp_path, capsys):
    """The DNVR-SNVA rehearsal of 12 October 2026: one capture had no
    deletion at the failing endpoint, and probes.py stopped there."""
    d = tmp_path / "DNVR-SNVA"
    d.mkdir()
    for trial in ("000", "001"):
        (d / f"{trial}.probe").write_text("\n".join(ICMP6) + "\n")
    (d / "000.log").write_text("SNVA\t#!monitor sched=fifo50\n")
    assert PR.main([str(d / "000.probe"), str(d / "001.probe")]) == 0
    out = capsys.readouterr().out
    assert "000.probe: 1 probe runs (no t0: no deletion on DNVR eth7)" in out
    assert "001.probe: 1 probe runs (no capture, so no t0)" in out

