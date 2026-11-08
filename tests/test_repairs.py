"""
The TI-LFA repairs installed under FRR (src/repairs.py).

Offline: what each router is told to install, against the repair computation
and the committed repair_paths.csv. The live state is checked by the same
node_problems function the verifier runs, so it is exercised here on
synthetic `ip` output, including output that should fail.
"""

import ipaddress

import pytest

import forwarding as F
import provenance as P
import repairs as R
import testbed as TB
import topology as T


@pytest.fixture(scope="module")
def G():
    return T.load_graph()


@pytest.fixture(scope="module")
def idx(G):
    return TB.node_index(G)


# --- what is installed ------------------------------------------------------

def test_every_router_repairs_every_other_router(G):
    """110 (router, destination) pairs, each for the locator and the loopback."""
    total = 0
    for v in G:
        routes = R.expected_routes(G, v)
        assert len(routes) == 2 * (G.number_of_nodes() - 1), v
        assert {w["destination"] for w in routes.values()} == set(G) - {v}
        total += len(routes)
    assert total == 220


def test_repairs_are_the_recorded_ones(G):
    assert R.csv_problems(G) == []


def test_a_tampered_record_is_reported(G, monkeypatch):
    meta, rows = P.read_csv(F.OUT / "repair_paths.csv")
    row = next(r for r in rows if (r["failure"], r["plr"], r["destination"])
               == ("LOSA-SNVA", "LOSA", "SNVA"))
    tampered = [dict(r) for r in rows]
    tampered[rows.index(row)]["segments"] = "-"
    monkeypatch.setattr(P, "read_csv", lambda path: (meta, tampered))
    assert any("LOSA -> SNVA" in p for p in R.csv_problems(G))


def test_no_repair_uses_the_link_it_protects(G):
    for (v, d), r in R.repairs(G).items():
        assert r["first_hop"] != r["protects"], (v, d)
        assert R.interface_to(G, v, r["first_hop"]) != R.interface_to(G, v, r["protects"])


def test_losa_repairs_snva_through_kscy(G, idx):
    """The worked failure: LOSA wraps traffic for SNVA towards KSCY via HSTN,
    and reaches KSCY itself through HSTN unwrapped, since its own route to
    KSCY also crossed LOSA-SNVA."""
    routes = R.expected_routes(G, "LOSA")
    snva = routes[str(ipaddress.ip_network(TB.locator(idx["SNVA"])))]
    kscy = routes[str(ipaddress.ip_network(TB.locator(idx["KSCY"])))]
    assert (snva["dev"], snva["segs"]) == ("eth10", R.decap_sid(idx["KSCY"]))
    assert (kscy["dev"], kscy["via"]) == ("eth10", "fc00:bbbb:9::1")
    assert TB.address_to_node(G)[kscy["via"]] == "HSTN"


def test_the_corrected_atla_repair_is_wrapped_to_nycm(G, idx):
    ipls = R.expected_routes(G, "ATLA")[str(ipaddress.ip_network(TB.locator(idx["IPLS"])))]
    assert ipls["first_hop"] == "WASH"
    assert ipls["segs"] == R.decap_sid(idx["NYCM"])


def test_unwrapped_repairs_go_to_the_first_hops_own_address(G):
    owner = {ipaddress.ip_address(a): n for a, n in TB.address_to_node(G).items()}
    for v in G:
        for prefix, w in R.expected_routes(G, v).items():
            if "via" in w:
                assert owner[ipaddress.ip_address(w["via"])] == w["first_hop"], (v, prefix)


def test_addresses_are_written_as_the_kernel_prints_them(G):
    """Link 0's addresses are fc00:bbbb:0::<s> in the plan and
    fc00:bbbb::<s> in every kernel listing."""
    for v in G:
        for w in R.expected_routes(G, v).values():
            for key in ("via", "segs"):
                if key in w:
                    assert w[key] == str(ipaddress.ip_address(w[key])), (v, w[key])


def test_decapsulation_sids_lie_in_their_own_locators(G, idx):
    sids = set()
    for v, i in idx.items():
        sid = ipaddress.ip_address(R.decap_sid(i))
        assert sid in ipaddress.ip_network(TB.locator(i)), v
        assert sid in ipaddress.ip_network(TB.DATA_PLANE_BLOCK)
        # the function field, bits 48-63, sits at the top of the range
        assert (int(sid) >> 64) & 0xFFFF >= 0xFF00, v
        sids.add(sid)
    assert len(sids) == len(idx)


def test_install_script_is_idempotent_by_construction(G):
    for v in G:
        script = R.install_script(G, v)
        assert "set -e" in script
        assert " route add " not in script, "a second run would fail on add"
        for p, _, _ in R.RULES:
            assert f"while ip -6 rule del pref {p}" in script
        assert f"ip link show {R.DUMMY} >/dev/null 2>&1 || ip link add" in script


def test_rules_send_lookups_to_the_repairs_before_the_reject(G):
    script = R.install_script(G, "LOSA")
    adds = [l for l in script.splitlines() if l.startswith("ip -6 rule add")]
    assert adds == ["ip -6 rule add pref 100 lookup main suppress_prefixlength 0",
                    f"ip -6 rule add pref 200 lookup {R.REPAIR_TABLE}",
                    f"ip -6 rule add pref 300 lookup {R.REJECT_TABLE}"]


def test_decapsulation_sid_is_not_on_the_loopback_device(G):
    """Linux turns a route through the loopback device into a reject route."""
    for v in G:
        decap = [l for l in R.install_script(G, v).splitlines() if "End.DT6" in l]
        assert decap and all(f"dev {R.DUMMY}" in l and "dev lo" not in l
                             for l in decap), v


def test_emitted_scripts_match_the_generator(G):
    for v in G:
        path = R.REPAIRS_DIR / f"{v.lower()}.sh"
        assert path.read_text() == R.install_script(G, v), v
        assert f"# spec_sha256: {T.spec_hash()}" in path.read_text()


# --- the live check, on synthetic output ------------------------------------

def _show(prefix: str) -> str:
    net = ipaddress.ip_network(prefix)
    return str(net.network_address) if net.prefixlen == 128 else str(net)


def _kernel(addr: str) -> str:
    """An address as `ip route` prints it."""
    return str(ipaddress.ip_address(addr))


def healthy_state(G, v: str) -> str:
    i = TB.node_index(G)[v]
    repairs = []
    for prefix, w in R.expected_routes(G, v).items():
        if "segs" in w:
            repairs.append(f"{_show(prefix)}  encap seg6 mode encap segs 1 "
                           f"[ {_kernel(w['segs'])} ] dev {w['dev']} metric 1024 pref medium")
        else:
            repairs.append(f"{_show(prefix)} via {_kernel(w['via'])} dev {w['dev']} "
                           f"metric 1024 onlink pref medium")
    linkdown = [f"/proc/sys/net/ipv6/conf/{f}/ignore_routes_with_linkdown 1"
                for f in TB.interface_map(G)[v]]
    linkdown.append("/proc/sys/net/ipv6/conf/eth0/ignore_routes_with_linkdown 0")
    return "\n".join([
        "@@rules", "0:\tfrom all lookup local",
        "100:\tfrom all lookup main suppress_prefixlength 0",
        "200:\tfrom all lookup 100", "300:\tfrom all lookup 200",
        "32766:\tfrom all lookup main", "32767:\tfrom all lookup default",
        "@@repairs", *repairs,
        "@@decap", f"{R.decap_sid(i)} encap seg6local action End.DT6 table 254 "
                   f"dev {R.DUMMY} metric 1024 pref medium",
        "@@reject", "unreachable fc00::/16 proto 196 metric 20 pref medium",
        "@@mainreject",
        "@@linkdown", *linkdown,
        "@@nhid", "40",
    ]) + "\n"


def test_a_healthy_router_passes(G):
    for v in G:
        assert R.node_problems(G, v, healthy_state(G, v)) == [], v


@pytest.mark.parametrize("damage, expect", [
    (lambda t: t.replace("200:\tfrom all lookup 100\n", ""), "rule 200"),
    (lambda t: t.replace("suppress_prefixlength 0", ""), "rule 100"),
    (lambda t: "\n".join(l for l in t.splitlines()
                         if not l.startswith("fc00:0:9::/48")) + "\n", "no repair for fc00:0:9::/48"),
    (lambda t: t.replace("dev eth10 metric 1024 pref", "dev eth12 metric 1024 pref", 1), "not on eth10"),
    (lambda t: t.replace("End.DT6", "End"), "decapsulation SID"),
    (lambda t: t.replace("unreachable fc00::/16 proto 196", "fc00::/16 via fe80::1"), "table 200"),
    (lambda t: t.replace("@@mainreject", "@@mainreject\nunreachable fc00::/16 proto 196"), "still in the main"),
    (lambda t: t.replace("eth10/ignore_routes_with_linkdown 1", "eth10/ignore_routes_with_linkdown 0"), "eth10"),
])
def test_damage_is_reported(G, damage, expect):
    problems = R.node_problems(G, "LOSA", damage(healthy_state(G, "LOSA")))
    assert any(expect in p for p in problems), problems


def test_management_interface_is_not_checked(G):
    """eth0 carries no repair, so its setting is not a problem."""
    state = healthy_state(G, "LOSA")
    assert "eth0/ignore_routes_with_linkdown 0" in state
    assert R.node_problems(G, "LOSA", state) == []


def test_route_get_answers_are_classified():
    repair = ("fc00:aaaa::9 from :: encap seg6 mode encap segs 1 [ fc00:0:6:fff0:: ] "
              "dev eth10 table 100 src fc00:bbbb:9::2 metric 1024 pref medium")
    plain = "fc00:aaaa::9 from :: via fe80::1 dev eth10 proto isis src fc00:aaaa::7 metric 20 pref medium"
    reject = "unreachable fc00:aaaa::9 from :: dev lo table 200 proto 196 src fc00:aaaa::7 metric 20 pref medium"
    assert R.on_repair(repair) and not R.on_plain_route(repair)
    assert R.on_plain_route(plain) and not R.on_repair(plain)
    assert not R.on_plain_route(reject) and not R.on_plain_route("")


def test_link_zero_lines_from_the_vm_pass(G):
    """The lines that failed the first live check on 11 October: the routes
    were right, and the check compared fc00:bbbb:0::2 with fc00:bbbb::2 as
    text."""
    state = healthy_state(G, "ATLA")
    vm = ["fc00:0:10::/48 via fc00:bbbb::2 dev eth1 metric 1024 onlink pref medium",
          "fc00:aaaa::3 via fc00:bbbb::2 dev eth1 metric 1024 onlink pref medium"]
    for line in vm:
        assert line in state
    assert R.node_problems(G, "ATLA", state) == []
    wrong = state.replace(vm[0], vm[0].replace("fc00:bbbb::2", "fc00:bbbb::1"))
    assert any("fc00:0:10::/48 repair not via" in p
               for p in R.node_problems(G, "ATLA", wrong))


def test_a_repair_on_a_longer_interface_name_is_caught(G):
    """dev eth1 must not accept dev eth10 or eth11."""
    state = healthy_state(G, "ATLA")
    line = "fc00:0:10::/48 via fc00:bbbb::2 dev eth1 metric 1024 onlink pref medium"
    assert line in state
    wrong = state.replace(line, line.replace("dev eth1 ", "dev eth11 "))
    assert any("fc00:0:10::/48 repair not on eth1" in p
               for p in R.node_problems(G, "ATLA", wrong))


def test_a_rule_to_a_longer_table_number_is_caught(G):
    state = healthy_state(G, "LOSA")
    wrong = state.replace("200:\tfrom all lookup 100", "200:\tfrom all lookup 1000")
    assert any("rule 200" in p for p in R.node_problems(G, "LOSA", wrong))


# --- the live test's plan ---------------------------------------------------

def test_chain_failures_are_the_ones_chain_traffic_can_reach():
    _, rows = P.read_csv(F.OUT / "install_race.csv")
    assert set(R.CHAIN_FAILURES) == {r["failure"] for r in rows if r["U_f_chain"]}


def test_demo_watches_either_endpoint_of_losa_snva(G):
    near = R.demo_plan(G, "LOSA-SNVA")
    assert (near["acting"], near["at"], near["detection"]) == ("LOSA", "LOSA", "admin down")
    assert (near["destination"], near["first_hop"], near["pq"]) == ("SNVA", "HSTN", "KSCY")
    far = R.demo_plan(G, "LOSA-SNVA", at="SNVA")
    assert (far["acting"], far["at"], far["detection"]) == ("LOSA", "SNVA", "carrier loss")
    assert (far["destination"], far["first_hop"], far["pq"]) == ("LOSA", "DNVR", "HSTN")


def test_every_demo_pings_across_the_failed_link(G):
    pre = F.next_hops(G)
    for failure in R.CHAIN_FAILURES:
        for at in failure.split("-"):
            plan = R.demo_plan(G, failure, at)
            other = ({*failure.split("-")} - {at}).pop()
            assert pre[plan["destination"]][at] == other, (failure, at)
            assert plan["first_hop"] != other


def test_demo_refuses_a_router_off_the_link(G):
    with pytest.raises(ValueError):
        R.demo_plan(G, "LOSA-SNVA", at="KSCY")
    with pytest.raises(ValueError):
        R.demo_plan(G, "LOSA-KSCY")


# Campaign 7 (7 Nov 2026): repairs.py installs an End SID beside End.DT6 on
# every router, and node_problems checks it, so a healthy router shows one.
_healthy_state_before_end_sid = healthy_state


def healthy_state(G, v):
    i = R.TB.node_index(G)[v]
    return (_healthy_state_before_end_sid(G, v).rstrip("\n")
            + f"\n@@end\n{R.end_sid(i)} encap seg6local action End dev {R.DUMMY} metric 1024 pref medium\n")
