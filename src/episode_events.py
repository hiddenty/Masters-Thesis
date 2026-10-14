"""
The six events of one failure episode, per router (specification draft 3,
Table 1), from the kernel capture and the router logs together.

  detection           kernel deletion of the failed interface's routes at each
                      endpoint; at the failing endpoint this is t0 (R3)
  repair activation   the deletion, at a PLR, of its route to a chain locator
                      through the failed interface
  origination         each endpoint's first transmission of its post-failure
                      LSP (router log, E3); gamma is this time after t0
  receipt             every other router's first post-failure LSP from either
                      endpoint (router log, E4)
  programming         zebra's request and result for each chain-locator route
                      that changes (router log, E5)
  installation        the kernel event establishing the post-failure next hop
                      (capture rules R4a and R6), timed as the earlier of the
                      monitor's line and zebra's result for it (step 4,
                      agreed 11 October 2026)

zebra logs the request just before the kernel acts and the result after the
kernel's acknowledgement; the monitor stamps the kernel's notification when
it prints it. The monitor and the result observe the same change, so the
earlier of the two is the closer, and the request bounds the installation
from below. Before the monitor ran at real-time priority its line came up
to 6.2 ms after zebra's result; at real-time priority, 8-58 us after it in
the few cases where it came after at all.

Each chain segment's loop time (local or remote) and time on the repair
follow from the installation times by capture_parse's walk, done twice: on
the installation times and on zebra's request times, the lower bound.

All times are integer microseconds after t0. The rows are the calibration's
input: receipt gaps for lambda, installation minus receipt for mu, the
endpoints' origination for gamma, and the per-route spread for A8.

    python src/episode_events.py capture/LOSA-SNVA/000
    python src/episode_events.py capture/LOSA-SNVA --csv outputs/episode_events.csv
    python src/episode_events.py capture/LOSA-SNVA capture/DNVR-KSCY --brief
"""

from __future__ import annotations

import argparse
import errno
import ipaddress
import sys
from pathlib import Path

import capture_parse as CP
import install_race as IR
import probes as PR
import provenance as P
import router_log as RL
import testbed as TB
import topology as T

WEIGHT = "weight"
DETECTION_WINDOW_US = 2_000_000   # the peer's carrier loss is looked for this long after t0
T0_LATE_US = 1_000                # a probe send failing this long before t0 marks t0 as late
STALL_HINT_US = 1_000             # the monitor this far behind zebra's result marks a stall


def interface_to(G, v: str, peer: str) -> str:
    for ifname, p in TB.interface_map(G)[v].items():
        if p == peer:
            return ifname
    raise KeyError(f"{v} has no link to {peer}")


def chain_routes(G, failure: str) -> dict:
    """(router, locator) -> destination, next hops and interfaces, for every
    router whose next hop towards a chain destination changes when the link
    fails. Next hops come from capture_parse.next_hops, which shares no code
    with the O1 and O2 modules."""
    s, t = failure.split("-")
    Gf = G.copy()
    Gf.remove_edge(s, t)
    locs = IR.chain_locators(G)
    out = {}
    for d in IR.chain_destinations():
        pre, post = CP.next_hops(G, d, WEIGHT), CP.next_hops(Gf, d, WEIGHT)
        for v in sorted(G):
            if v == d or pre[v] == post[v]:
                continue
            out[(v, ipaddress.IPv6Network(locs[d]))] = {
                "dest": d, "pre": pre[v], "post": post[v],
                "pre_dev": interface_to(G, v, pre[v]),
                "post_dev": interface_to(G, v, post[v])}
    return out


def plrs(G, failure: str) -> dict:
    """(endpoint, locator) -> destination, for each endpoint whose route to a
    chain destination crosses the failed link."""
    s, t = failure.split("-")
    locs = IR.chain_locators(G)
    out = {}
    for d in IR.chain_destinations():
        pre = CP.next_hops(G, d, WEIGHT)
        for e, other in ((s, t), (t, s)):
            if e != d and pre[e] == other:
                out[(e, ipaddress.IPv6Network(locs[d]))] = d
    return out


def detection(events, node: str, iface: str, t0_us: int):
    """The first deletion on the failed interface at an endpoint."""
    for ev in CP.by_time(events):
        if (ev.node == node and ev.deleted and ev.dev == iface
                and t0_us - DETECTION_WINDOW_US <= ev.t_us <= t0_us + DETECTION_WINDOW_US):
            return ev
    return None


def analyse(G, stem: Path, failure: str | None = None) -> dict:
    failure = failure or stem.parent.name
    s, t = failure.split("-")
    iface = RL.failed_interface(G, failure)
    cap = CP.parse_lines(stem.with_suffix(".log").read_text().splitlines(keepends=True))
    t0 = CP.find_t0(cap.events, s, iface)
    routes = chain_routes(G, failure)
    expected = {k: r["post_dev"] for k, r in routes.items()}
    pre_dev = {k: r["pre_dev"] for k, r in routes.items()}
    found = CP.chain_installs(cap.events, t0.t_us, expected, pre_dev)

    frr_path = stem.with_suffix(".frr")
    log = RL.parse_lines(frr_path.read_text().splitlines(keepends=True)) if frr_path.exists() else None
    idx = TB.node_index(G)
    x = (RL.episode(G, log.entries, failure, t0.t_us,
                    prefixes=[str(p) for _, p in routes] + [TB.loopback(i) for i in idx.values()])
         if log else {"endpoints": {}, "receipts": {}, "dplane": {}, "problems": []})

    def install_time(key, monitor_us):
        """A route's installation time (step 4, agreed 11 October 2026): the
        earlier of the monitor's line and zebra's result for the request at
        or before that line. Both observe the kernel's change, the monitor
        when it gets the CPU, zebra when it has read the acknowledgement."""
        r = RL.programming(x["dplane"].get(key), monitor_us)["result_us"]
        return monitor_us if r is None else min(monitor_us, r)

    theta_of = {key: install_time(key, rec["install"].t_us)
                for key, rec in found.items() if rec["install"]}
    per = {}
    for key in found:
        per.setdefault(key[0], []).append(theta_of.get(key))
    times = {}
    for v, ts in per.items():
        got = [u for u in ts if u is not None]
        times[v] = (min(got) if got else None, max(got) - min(got) if got else None,
                    len(got), len(ts))

    problems = [f"{v}: next hop for {p} changes but no installation in the capture"
                for (v, p), rec in found.items() if rec["install"] is None]
    problems += [f"{v}: {p} programmed through a next hop the model does not have"
                 for (v, p), rec in found.items() if rec["transient"]]
    if log is None:
        problems.append(f"{frr_path.name} missing: no receipt, origination or programming events")
    else:
        if not log.balanced() or log.unparsed or log.imprecise:
            problems.append(f"{frr_path.name}: {len(log.unparsed)} unparsed and "
                            f"{len(log.imprecise)} imprecise lines")
        problems += x["problems"]

    rel = lambda us: None if us is None else us - t0.t_us
    det = {e: detection(cap.events, e, iface, t0.t_us) for e in (s, t)}
    repair = {}
    for (e, p), d in plrs(G, failure).items():
        ev = next((ev for ev in CP.by_time(cap.events)
                   if ev.node == e and ev.deleted and ev.prefix == p and ev.dev == iface
                   and ev.t_us >= t0.t_us - DETECTION_WINDOW_US), None)
        repair[(e, d)] = rel(ev.t_us) if ev else None
        if ev is None:
            problems.append(f"{e}: no deletion of its route to {d} through {iface}")

    progs = {key: RL.programming(x["dplane"].get(key),
                                 rec["install"].t_us if rec["install"] else None)
             for key, rec in found.items()}
    rows = []
    for v in sorted(G):
        role = "failing endpoint" if v == s else "peer endpoint" if v == t else "router"
        end = x["endpoints"].get(v, {})
        rcp = x["receipts"].get(v) or {}
        theta, spread, n_inst, n_exp = times.get(v, (None, None, 0, 0))
        row = {"failure": failure, "trial": stem.name, "router": v, "role": role,
               "monitor": cap.monitor.get(v, ""),
               "detection_us": rel(det[v].t_us) if v in det and det[v] else None,
               "adj_down_us": rel(end.get("adj_down_us")),
               "regen_us": rel(end.get("regen_us")),
               "origination_us": rel(end.get("origination_us")),
               "receipt_us": rel(rcp.get("t_us")),
               "receipt_from": rcp.get("from"), "receipt_iface": rcp.get("iface"),
               "reflood_us": rel(rcp.get("reflood_us")),
               "theta_us": rel(theta), "spread_us": spread,
               "routes_installed": n_inst, "routes_expected": n_exp}
        # Installation after the router's own information: receipt, or at an
        # endpoint its own first transmission. isisd schedules SPF only on an
        # LSP change, so an endpoint is expected to install no earlier than
        # it sends (no head start during the origination lag).
        info = row["origination_us"] if v in (s, t) else row["receipt_us"]
        row["theta_after_info_us"] = (row["theta_us"] - info
                                      if row["theta_us"] is not None and info is not None else None)
        # At an endpoint the other endpoint's LSP can arrive first and start
        # the route computation (router_log.episode); info_us is the earlier
        # of the two, the information time the calibration uses.
        row["partner_receipt_us"] = rel(end.get("partner_rcvd_us"))
        row["partner_iface"] = end.get("partner_iface")
        row["partner_relay_us"] = rel(end.get("partner_relay_us"))
        first = [u for u in (info, row["partner_receipt_us"]) if u is not None] if v in (s, t) else [info]
        row["info_us"] = min(first) if first and first[0] is not None else None
        row["theta_after_first_info_us"] = (row["theta_us"] - row["info_us"]
                                            if row["theta_us"] is not None and row["info_us"] is not None
                                            else None)
        row["t0_epoch_us"] = t0.t_us
        for d in IR.chain_destinations():
            key = next(((w, p) for (w, p), r in routes.items()
                        if w == v and r["dest"] == d), None)
            rec = found.get(key) if key else None
            mon_d = rec["install"].t_us if rec and rec["install"] else None
            theta_d = theta_of.get(key) if key else None
            prog = progs.get(key) or RL.programming(None)
            other = prog["other"][0] if prog["other"] else (None, None)
            row[f"install_{d}_us"] = rel(theta_d)
            row[f"monitor_{d}_us"] = rel(mon_d)
            row[f"zebra_send_{d}_us"] = rel(prog["send_us"])
            row[f"zebra_result_{d}_us"] = rel(prog["result_us"])
            row[f"zebra_requests_{d}"] = prog["requests"]
            row[f"zebra_first_{d}_us"] = rel(prog["first_us"])
            row[f"zebra_other_table_{d}"] = other[0]
            row[f"zebra_other_{d}_us"] = rel(other[1])
            # Positive when the monitor printed the installation after zebra
            # had processed the kernel's acknowledgement, so that theta is
            # zebra's result; a lower bound on the monitor's lag.
            row[f"install_minus_result_{d}_us"] = (
                mon_d - prog["result_us"]
                if mon_d is not None and prog["result_us"] is not None else None)
            if theta_d is not None and prog["send_us"] is not None and theta_d < prog["send_us"]:
                problems.append(f"{v}: route to {d} installed before zebra's request for it")
            row[f"reprogrammed_{d}"] = len(rec["old"]) + len(rec["after"]) if rec else 0
            row[f"repair_{d}_us"] = repair.get((v, d))
        rows.append(row)
    probe_path = stem.with_suffix(".probe")
    probe_runs = PR.parse(probe_path.read_text()) if probe_path.exists() else []
    owner = TB.address_to_node(G)

    # A probe from an endpoint of the failed link that could not be sent
    # before t0 shows the link was already down then: the failing endpoint's
    # monitor stamped the failure late by at least that much (the DNVR-SNVA
    # rehearsal of 12 October 2026: SNVA's sends failed 9 ms before t0).
    early = [(send_ns // 1000, r.src) for r in probe_runs
             if r.prober == "icmp6" and r.src in (s, t)
             for _, send_ns, o, _, _ in r.probes
             if o.startswith("E") and send_ns // 1000 < t0.t_us]
    t0_late_us = t0.t_us - min(early)[0] if early else 0
    if t0_late_us > T0_LATE_US:
        problems.append(f"t0 stamped at least {t0_late_us / 1000:.1f} ms late: "
                        f"{min(early)[1]}'s probe could not be sent then")
    for row in rows:
        row["t0_late_us"] = t0_late_us

    # The walk on the installation times, and again on zebra's request
    # times, which bound them from below: the kernel acts after the request.
    kernel_t = dict(theta_of)
    zebra_t = {key: progs[key]["send_us"] for key in kernel_t
               if progs[key]["send_us"] is not None}
    segments = segment_exposure(G, failure, kernel_t, t0.t_us)
    by_zebra = {g["segment"]: g for g in segment_exposure(G, failure, zebra_t, t0.t_us)}

    # The probes go to the destination's loopback, not into its locator. The
    # two routes come from one SPF run and one zebra batch but are programmed
    # one after the other, so the probes are compared with the walk on the
    # loopback routes' own installation times when the capture has all of
    # them, and with the locator walk otherwise. The replies come back on
    # the source's loopback route, walked the same way.
    detected_back = {e: ev.t_us for e, ev in det.items() if ev is not None}
    for seg in segments:
        seg["trial"] = stem.name
        if seg.get("error"):
            problems.append(f"{seg['segment']}: {seg['error']}")
        z = by_zebra[seg["segment"]]
        missing = sorted(v for (v, p) in kernel_t
                         if (v, p) not in zebra_t and str(p) == seg["locator"])
        if log is None:
            err = "no router log"
        elif missing:
            err = f"no zebra request for the installation at {', '.join(missing)}"
        else:
            err = z["error"]
        for k in ("loop", "local", "remote", "repair"):
            seg[f"{k}_zebra_us"] = None if err else z[f"{k}_us"]
        seg["spans_zebra"] = "" if err else z["spans"]
        seg["error_zebra"] = err
        run = next((r for r in probe_runs if r.tenant == "A" and r.segment == seg["segment"]
                    and r.src == seg["src"] and r.dst == seg["dst"]), None)
        fwd = back = None
        if run is not None and run.prober == "icmp6":
            fwd = loopback_spans(G, failure, cap.events, t0.t_us, seg["src"], seg["dst"], install_time)
            back = loopback_spans(G, failure, cap.events, t0.t_us, seg["dst"], seg["src"], install_time)
        spans = fwd if fwd is not None else (seg.get("_spans") or [])
        detected = {e: t0.t_us + us for (e, d), us in repair.items()
                    if d == seg["dst"] and us is not None}
        seg.update(probe_columns(run, spans, owner, t0.t_us, detected,
                                 back or [], detected_back))
        if seg["probe_runs"] == "icmp6":
            seg["probe_windows"] = "loopback" if fwd is not None else "locator"
            seg["probe_loop_us"] = sum(tb - ta for k, _, ta, tb in spans if k == "loop")
            seg["probe_reply_loop_us"] = (None if back is None else
                                          sum(tb - ta for k, _, ta, tb in back if k == "loop"))
    # How far the monitor, at real-time priority, fell behind zebra's result:
    # a millisecond or more means the VM held it back, and the routing
    # daemons with it (a stall), whichever failure this is.
    lags = [r[f"install_minus_result_{d}_us"] for r in rows for d in IR.chain_destinations()
            if r.get(f"install_minus_result_{d}_us") is not None]
    monitor_lag_us = max(lags) if lags else None
    return {"failure": failure, "t0": t0, "t0_late_us": t0_late_us,
            "monitor_lag_us": monitor_lag_us, "iface": iface, "rows": rows,
            "segments": segments, "problems": problems, "log": log, "capture": cap,
            "monitor": dict(cap.monitor)}


SEGMENT_HORIZON_US = 6_000_000      # the campaign's capture window (CONVERGE_S)


def loopback_spans(G, failure: str, events, t0_us: int, src: str, dst: str,
                   install_time=None):
    """The capture walk for traffic from src to dst's loopback, on that
    route's installation times at every router whose next hop towards dst
    changes (R4a: the first IS-IS add through the post-failure interface,
    then `install_time`, (router, prefix), monitor time -> installation
    time); None when the capture lacks any of them."""
    s, t = failure.split("-")
    Gf = G.copy()
    Gf.remove_edge(s, t)
    pre, post = CP.next_hops(G, dst, WEIGHT), CP.next_hops(Gf, dst, WEIGHT)
    prefix = ipaddress.IPv6Network(TB.loopback(TB.node_index(G)[dst]))
    movers = [v for v in sorted(G) if v != dst and pre[v] != post[v]]
    found = CP.chain_installs(events, t0_us,
                              {(v, prefix): interface_to(G, v, post[v]) for v in movers},
                              {(v, prefix): interface_to(G, v, pre[v]) for v in movers})
    times = {v: (rec["install"].t_us if install_time is None
                  else install_time((v, prefix), rec["install"].t_us))
             for (v, _), rec in found.items() if rec["install"]}
    if len(times) != len(movers):
        return None
    return list(CP.segment_exposure(src, dst, pre, post, times, (s, t), t0_us,
                                    t0_us + SEGMENT_HORIZON_US)["spans"])


def segment_exposure(G, failure: str, times: dict, t0_us: int,
                     horizon_us: int = SEGMENT_HORIZON_US) -> list[dict]:
    """Loop and repair time on each segment of the chain, from installation
    times {(router, locator): t_us}, by capture_parse's walk (which shares no
    code with the model). Until a PLR installs, the walk ends at it and the
    traffic is on the repair. A loop whose cycle contains a PLR of the
    segment's destination is local, since a hold at that PLR breaks it; any
    other loop is remote. analyse() runs it twice, on the kernel's
    installation times and on zebra's requests for them (the probes have
    their own walk, loopback_spans). These are times between route events;
    the probes are what confirm a loop in the data plane."""
    s, t = failure.split("-")
    Gf = G.copy()
    Gf.remove_edge(s, t)
    locs = IR.chain_locators(G)
    plr_of: dict[str, set] = {}
    for (e, _), d in plrs(G, failure).items():
        plr_of.setdefault(d, set()).add(e)
    out = []
    for src, dst, label in IR.chain_segments():
        loc = ipaddress.IPv6Network(locs[dst])
        t_inst = {v: at for (v, p), at in times.items()
                  if ipaddress.IPv6Network(p) == loc and at is not None}
        row = {"failure": failure, "segment": label, "src": src, "dst": dst,
               "locator": str(loc), "loop_us": None, "local_us": None, "remote_us": None,
               "repair_us": None, "spans": "", "error": ""}
        try:
            x = CP.segment_exposure(src, dst, CP.next_hops(G, dst, WEIGHT),
                                    CP.next_hops(Gf, dst, WEIGHT), t_inst, (s, t),
                                    t0_us, t0_us + horizon_us)
        except ValueError as exc:
            row["error"] = str(exc)
            out.append(row)
            continue
        local = sum(tb - ta for kind, cyc, ta, tb in x["spans"]
                    if kind == "loop" and plr_of.get(dst, set()) & set(cyc))
        names = {"drop": "repair", "loop": "loop", "delivered": "delivered"}
        row.update(loop_us=x["loop_us"], local_us=local, remote_us=x["loop_us"] - local,
                   repair_us=x["drop_us"], _spans=x["spans"],
                   spans="; ".join(
                       f"{names[k]}{'' if d is None else ' ' + ('-'.join(d) if isinstance(d, tuple) else d)}"
                       f" {CP.fmt_ms(ta - t0_us)}..{CP.fmt_ms(tb - t0_us)}"
                       for k, d, ta, tb in x["spans"]))
        out.append(row)
    return out


# --- probes -----------------------------------------------------------------------

REACH_US = 1_000
"""How long before a loop opens a probe may be sent and still meet it: the
time to cross the hops between its source and the cycle. The echo replies'
round trips (probe_rtt_us) show how much of it is used."""


def probe_columns(run, spans, owner: dict, t0_us: int, detected: dict | None = None,
                  back=(), detected_back: dict | None = None) -> dict:
    """What the segment's probes (tenant A, src/prober.py) met, by send
    time, against the windows of a walk (`spans`): how many were sent during
    a predicted loop, or up to REACH_US before it opened, and how many of
    those ran out of hops at a router of its cycle or came back with
    nothing; and over the rest of the run, how many expired elsewhere, were
    unreachable or could not be sent, and how many were lost, split by
    where the loss fits: sent while the walk had the traffic on a PLR's
    repair but before that PLR had detected the failure (`detected`, PLR
    -> the time its route through the failed interface went); with the
    reply leaving into a loop, or towards a PLR that had not yet detected
    the failure, on the way back (`back`, the walk from the destination to
    the source's loopback, and `detected_back`, endpoint -> its detection);
    on the forward repair after detection; or otherwise. The reply leaves
    the destination a fraction of a millisecond after the send, so the
    reply's windows also open REACH_US early. Runs of BusyBox traceroute6
    have no reliable send times and are not compared."""
    detected = detected or {}
    detected_back = detected_back or {}
    cols = {"probe_runs": "", "probe_windows": "", "probe_loop_us": None,
            "probe_reply_loop_us": None,
            "probe_in_loop": None, "probe_te_in_loop": None, "probe_lost_in_loop": None,
            "probe_delivered_in_loop": None, "probe_delivered_in_loop_at": "",
            "probe_te_elsewhere": None, "probe_lost_detection": None, "probe_lost_reply": None,
            "probe_lost_repair": None, "probe_lost": None, "probe_unreachable": None,
            "probe_errors": None, "probe_rtt_us": None, "probe_events": ""}
    if run is None:
        return cols
    cols["probe_runs"] = run.prober
    if run.prober != "icmp6":
        return cols
    import statistics
    names = {PR.norm(a): v for a, v in owner.items()}
    n = dict(in_loop=0, te_in_loop=0, lost_in_loop=0, delivered_in_loop=0, te_elsewhere=0,
             lost_detection=0, lost_reply=0, lost_repair=0, lost=0, unreachable=0, errors=0)
    events, rtt, delivered_at = [], [], []
    for k, send_ns, o, addr, recv_ns in run.probes:
        t = send_ns // 1000
        who = names.get(PR.norm(addr), addr) if addr else None
        span = next((x for x in spans if x[0] == "loop" and x[2] - REACH_US <= t < x[3]), None)
        if o == "R":
            rtt.append((recv_ns - send_ns) // 1000)
        if span is not None:
            n["in_loop"] += 1
            if o == "TE" and who in span[1]:
                n["te_in_loop"] += 1
                continue
            if o == "R":
                # delivered although sent in the window: where in it, and
                # how long the window was ("+0.400/3.190", ms)
                n["delivered_in_loop"] += 1
                delivered_at.append(f"{(t - span[2]) / 1000:+.3f}/{(span[3] - span[2]) / 1000:.3f}")
        if o == "TE":
            n["te_elsewhere"] += 1
            events.append(f"TE {who} {CP.fmt_ms(t - t0_us)}")
        elif o == "-":
            when = CP.fmt_ms(t - t0_us)
            on = next((x for x in spans if x[0] == "drop" and x[2] <= t < x[3]), None)
            rl = next((x for x in back if x[0] == "loop" and x[2] - REACH_US <= t < x[3]), None)
            rd = next((x for x in back if x[0] == "drop" and x[2] <= t < x[3]
                       and t < detected_back.get(x[1], t0_us)), None)
            if span is not None:
                n["lost_in_loop"] += 1
                events.append(f"lost {when} in the loop")
            elif on is not None and t < detected.get(on[1], t0_us):
                n["lost_detection"] += 1
                events.append(f"lost {when} before {on[1]} detected")
            elif rl is not None:
                n["lost_reply"] += 1
                events.append(f"lost {when}, reply into the loop {'-'.join(rl[1])}")
            elif rd is not None:
                n["lost_reply"] += 1
                events.append(f"lost {when}, reply towards {rd[1]} before it detected")
            elif on is not None:
                n["lost_repair"] += 1
                events.append(f"lost {when} on {on[1]}'s repair")
            else:
                n["lost"] += 1
                events.append(f"lost {when}")
        elif o.startswith("U"):
            n["unreachable"] += 1
            events.append(f"{o} {who} {CP.fmt_ms(t - t0_us)}")
        elif o.startswith("E"):
            n["errors"] += 1
            on = next((x for x in spans if x[0] == "drop" and x[2] <= t < x[3]), None)
            early = (f" before {on[1]} detected"
                     if on is not None and t < detected.get(on[1], t0_us) else "")
            events.append(f"{errno.errorcode.get(int(o[1:]), o)} {CP.fmt_ms(t - t0_us)}{early}")
    cols.update({f"probe_{k}": v for k, v in n.items()})
    cols["probe_rtt_us"] = int(statistics.median(rtt)) if rtt else None
    cols["probe_delivered_in_loop_at"] = " ".join(delivered_at)
    cols["probe_events"] = "; ".join(events[:8]) + (f"; ... {len(events) - 8} more"
                                                   if len(events) > 8 else "")
    return cols


def probe_text(g: dict) -> str:
    if g.get("probe_runs") != "icmp6":
        return ""
    parts = []
    if g["probe_in_loop"]:
        parts.append(f"{g['probe_in_loop']} sent in the loop, {g['probe_te_in_loop']} expired "
                     f"in its cycle" + (f", {g['probe_lost_in_loop']} lost"
                                        if g["probe_lost_in_loop"] else "")
                     + (f", {g['probe_delivered_in_loop']} delivered"
                        if g.get("probe_delivered_in_loop") else ""))
    elif g.get("probe_loop_us"):
        parts.append("none sent in the loop")
    extra = [f"{g[f'probe_{k}']} {label}" for k, label in
             (("te_elsewhere", "expired elsewhere"),
              ("lost_detection", "lost before the PLR detected the failure"),
              ("lost_reply", "lost on the way back"),
              ("lost_repair", "lost on the repair"), ("lost", "lost"),
              ("unreachable", "unreachable"), ("errors", "not sent")) if g[f"probe_{k}"]]
    if extra:
        parts.append(("other outcomes: " if parts else "") + ", ".join(extra))
    return "probes: " + ("; ".join(parts) if parts else "all delivered")


# --- report ---------------------------------------------------------------------

def ms(us):
    return RL.fmt_ms(us) if us is not None else "-"


def dur(us):
    """A duration in ms, without the sign that marks times after t0."""
    return RL.fmt_ms(us).lstrip("+") if us is not None else "-"


def report(a: dict) -> None:
    t0 = a["t0"]
    print(f"\n{a['failure']} {a['rows'][0]['trial']}: t0 {t0.node} {a['iface']} "
          f"(capture line {t0.lineno}); times in ms after t0")
    if a["log"] is not None:
        print(f"  router log: {RL.summary(a['log'])}")
    from collections import Counter
    modes = Counter(a["monitor"].values())
    print("  monitors: " + (", ".join(f"{m} at {n}" for m, n in sorted(modes.items()))
                            if modes else "scheduling not recorded (captures before the monitor named it)"))
    print(f"  {'router':7}{'detect':>9}{'adj down':>10}{'sent':>10}{'receipt':>10}"
          f"{'from':>6}{'reflood':>9}{'theta':>10}{'theta-info':>11}{'spread':>8}")
    for r in a["rows"]:
        refl = (r["reflood_us"] - r["receipt_us"]
                if r["reflood_us"] is not None and r["receipt_us"] is not None else None)
        inst = f"{r['routes_installed']}/{r['routes_expected']}" if r["routes_expected"] else ""
        print(f"  {r['router']:7}{ms(r['detection_us']):>9}{ms(r['adj_down_us']):>10}"
              f"{ms(r['origination_us']):>10}{ms(r['receipt_us']):>10}"
              f"{(r['receipt_from'] or '-'):>6}{dur(refl):>9}{ms(r['theta_us']):>10}"
              f"{ms(r['theta_after_info_us']):>11}{dur(r['spread_us']):>8}  {inst}")
    print("  theta-info: installation after receipt; at an endpoint, after its own first transmission")
    dests = IR.chain_destinations()
    print("  chain routes (installation, the earlier of the monitor's line and zebra's result; "
          "zebra request, result):")
    for r in a["rows"]:
        for d in dests:
            if r[f"install_{d}_us"] is None and r[f"zebra_send_{d}_us"] is None:
                continue
            extra = f"  re-programmed {r[f'reprogrammed_{d}']}" if r[f"reprogrammed_{d}"] else ""
            early = (f"  ({r[f'zebra_requests_{d}'] - 1} earlier main-table request(s), "
                     f"first at {ms(r[f'zebra_first_{d}_us'])})"
                     if r[f"zebra_requests_{d}"] > 1 else "")
            if r[f"zebra_other_{d}_us"] is not None:
                early += (f"  (table {r[f'zebra_other_table_{d}']} request at "
                          f"{ms(r[f'zebra_other_{d}_us'])})")
            late = r[f"install_minus_result_{d}_us"]
            if late is not None and late > 0:
                extra += f"  (monitor {dur(late)} ms after zebra's result)"
            print(f"    {r['router']:6} to {d:5} installed {ms(r[f'install_{d}_us']):>9}"
                  f"   zebra {ms(r[f'zebra_send_{d}_us'])}, {ms(r[f'zebra_result_{d}_us'])}"
                  f"{early}{extra}")
    for r in a["rows"]:
        for d in dests:
            if r[f"repair_{d}_us"] is not None:
                print(f"  repair at {r['router']} for {d}: route through {a['iface']} "
                      f"deleted at {ms(r[f'repair_{d}_us'])}")
    print("  chain segments (from the installation times):")
    for g in a["segments"]:
        if g["error"]:
            print(f"    {g['segment']:9} {g['src']}->{g['dst']}: not computed ({g['error']})")
            continue
        print(f"    {g['segment']:9} {g['src']}->{g['dst']}: loop {dur(g['loop_us'])} ms "
              f"(local {dur(g['local_us'])}, remote {dur(g['remote_us'])}), "
              f"on repair {dur(g['repair_us'])} ms")
        if g["loop_us"]:
            print(f"      {g['spans']}")
        if probe_text(g):
            rt = f"median round trip {dur(g['probe_rtt_us'])} ms"
            if g["loop_us"] or g["probe_loop_us"]:
                print(f"      {probe_text(g)}")
                print(f"        windows from the {g['probe_windows']} routes (loop "
                      f"{dur(g['probe_loop_us'])} ms); {rt}")
            else:
                print(f"      {probe_text(g)}; {rt}")
            if g["probe_events"]:
                print(f"        {g['probe_events']}")
        if g.get("error_zebra") == "no router log":
            pass
        elif g.get("error_zebra"):
            print(f"      from zebra's requests: not computed ({g['error_zebra']})")
        elif g.get("loop_zebra_us") is not None and (g["loop_us"] or g["loop_zebra_us"]):
            print(f"      from zebra's requests (lower bound): loop {dur(g['loop_zebra_us'])} ms "
                  f"(local {dur(g['local_zebra_us'])}, remote {dur(g['remote_zebra_us'])}), "
                  f"on repair {dur(g['repair_zebra_us'])} ms")
            if g["loop_zebra_us"]:
                print(f"      {g['spans_zebra']}")
    for p in a["problems"]:
        print(f"  PROBLEM {p}")


def brief(a: dict) -> list[str]:
    """One episode in two lines, and its problems."""
    rows = {r["router"]: r for r in a["rows"]}
    s, t = a["failure"].split("-")
    others = [r for r in a["rows"] if r["role"] == "router"]
    got = [r["receipt_us"] for r in others if r["receipt_us"] is not None]
    informed = (f"all informed by {ms(max(got))}" if got and len(got) == len(others)
                else f"{len(got)}/{len(others)} informed")
    th = [r["theta_us"] for r in a["rows"] if r["theta_us"] is not None]
    inst = f"installs {ms(min(th))}..{ms(max(th))}" if th else "no installation"
    late = [r[f"install_minus_result_{d}_us"] for r in a["rows"] for d in IR.chain_destinations()
            if r.get(f"install_minus_result_{d}_us") is not None]
    loops = [f"{g['segment']} loop {dur(g['loop_us'])} (local {dur(g['local_us'])}, "
             f"remote {dur(g['remote_us'])}; from zebra {dur(g.get('loop_zebra_us'))})"
             + (f", {probe_text(g)}" if probe_text(g) else "")
             for g in a["segments"] if g.get("loop_us")]
    loops += [f"{g['segment']} {probe_text(g)}" for g in a["segments"]
              if not g.get("loop_us") and probe_text(g) and "all delivered" not in probe_text(g)]
    from collections import Counter
    mon = ", ".join(f"{m} at {n}" for m, n in sorted(Counter(a["monitor"].values()).items()))
    lag = a.get("monitor_lag_us")
    behind = f"  monitor {dur(lag)} ms behind zebra" if lag is not None and lag > STALL_HINT_US else ""
    out = [f"{a['failure']} {a['rows'][0]['trial']}  origination {s} {ms(rows[s]['origination_us'])} "
           f"{t} {ms(rows[t]['origination_us'])}  {informed}  {inst}{behind}",
           f"    {'; '.join(loops) or 'no loop on the chain'}  zebra's result first "
           f"{sum(x > 0 for x in late)}/{len(late)}  monitors {mon or 'not recorded'}"]
    return out + [f"    PROBLEM {p}" for p in a["problems"]]


def stat(xs_us: list) -> str:
    import statistics as st
    if not xs_us:
        return "n=0"
    xs = [x / 1000 for x in xs_us]
    return (f"n={len(xs):<3} min {min(xs):8.3f}  median {st.median(xs):8.3f}  "
            f"max {max(xs):8.3f}")


def pooled(G, analyses: list[dict]) -> list[str]:
    """The quantities of capture rules and calibration step 1, pooled over
    episodes; all in ms."""
    keys = ("origination (gamma), after t0", "peer endpoint's detection, after t0",
            "isisd adjacency loss, after t0", "receipt, after the first origination",
            "last receipt, after the first origination",
            "receipt at an endpoint's neighbour, after that endpoint's transmission",
            "reflood, after receipt", "installation at an endpoint, after its own transmission",
            "installation elsewhere, after receipt", "zebra request to the installation",
            "per-route spread, routers with two or more routes")
    v = {k: [] for k in keys}
    late = routes = before = with_both = 0
    for a in analyses:
        rows = {r["router"]: r for r in a["rows"]}
        s, t = a["failure"].split("-")
        Gf = G.copy()
        Gf.remove_edge(s, t)
        sends = {e: rows[e]["origination_us"] for e in (s, t)
                 if rows[e]["origination_us"] is not None}
        first = min(sends.values()) if sends else None
        for e in (s, t):
            if rows[e]["origination_us"] is not None:
                v[keys[0]].append(rows[e]["origination_us"])
            if rows[e]["adj_down_us"] is not None:
                v[keys[2]].append(rows[e]["adj_down_us"])
            if rows[e]["theta_after_info_us"] is not None:
                v[keys[7]].append(rows[e]["theta_after_info_us"])
        if rows[t]["detection_us"] is not None:
            v[keys[1]].append(rows[t]["detection_us"])
        rec = []
        for r in a["rows"]:
            if r["role"] == "router" and r["receipt_us"] is not None:
                rec.append(r["receipt_us"])
                if first is not None:
                    v[keys[3]].append(r["receipt_us"] - first)
                frm = r["receipt_from"]
                if frm in sends and Gf.has_edge(frm, r["router"]):
                    v[keys[5]].append(r["receipt_us"] - sends[frm])
                if r["reflood_us"] is not None:
                    v[keys[6]].append(r["reflood_us"] - r["receipt_us"])
                if r["theta_after_info_us"] is not None:
                    v[keys[8]].append(r["theta_after_info_us"])
            if r["spread_us"] is not None and r["routes_installed"] > 1:
                v[keys[10]].append(r["spread_us"])
            for d in IR.chain_destinations():
                k, z = r.get(f"install_{d}_us"), r.get(f"zebra_send_{d}_us")
                if k is not None and z is not None:
                    v[keys[9]].append(k - z)
                m = r.get(f"install_minus_result_{d}_us")
                if m is not None:
                    routes += 1
                    late += m > 0
        th = [r["theta_us"] for r in a["rows"] if r["theta_us"] is not None]
        if rec and first is not None:
            v[keys[4]].append(max(rec) - first)
        if rec and th:
            with_both += 1
            before += max(rec) < min(th)
    width = max(len(k) for k in keys)
    out = [f"pooled over {len(analyses)} episodes, in ms (t0: the failing endpoint's detection)"]
    out += [f"  {k:{width}}  {stat(v[k])}" for k in keys]
    out.append(f"  monitor's line after zebra's result: {late} of {routes} routes")
    out.append(f"  every router informed before the first installation: {before} of "
               f"{with_both} episodes")
    lagged = sum(1 for a in analyses if (a.get("monitor_lag_us") or 0) > STALL_HINT_US)
    late = sum(1 for a in analyses if (a.get("t0_late_us") or 0) > T0_LATE_US)
    out.append(f"  episodes with the monitor over {STALL_HINT_US / 1000:g} ms behind zebra: {lagged}; "
               f"with t0 stamped late: {late}")
    pr = [g for a in analyses for g in a["segments"] if g.get("probe_runs") == "icmp6"]
    if pr:
        tot = {k: sum(g.get(f"probe_{k}") or 0 for g in pr) for k in
               ("in_loop", "te_in_loop", "lost_in_loop", "delivered_in_loop", "te_elsewhere",
                "lost_detection", "lost_reply", "lost_repair", "lost", "unreachable", "errors")}
        loops = [g for g in pr if g["probe_loop_us"]]
        sent = [g for g in loops if g["probe_in_loop"]]
        caught = [g for g in sent if g["probe_te_in_loop"]]
        out.append(f"  chain probes in predicted loops: {tot['in_loop']} sent, "
                   f"{tot['te_in_loop']} expired in the loop's cycle, {tot['lost_in_loop']} lost, "
                   f"{tot['delivered_in_loop']} delivered")
        where = {"before": 0, "first": 0, "last": 0, "inside": 0}
        for g in pr:
            for item in (g.get("probe_delivered_in_loop_at") or "").split():
                off, length = (float(x) for x in item.split("/"))
                where["before" if off < 0 else "first" if off < 1 else
                      "last" if length - off < 1 else "inside"] += 1
        if tot["delivered_in_loop"]:
            out.append(f"  delivered in a predicted loop, sent: before the window opened "
                       f"{where['before']}, in its first ms {where['first']}, in its last ms "
                       f"{where['last']}, further inside {where['inside']}")
        out.append(f"  predicted loops with a probe sent in them: {len(sent)} of {len(loops)}; "
                   f"with one expired in the cycle: {len(caught)} of {len(sent)}")
        out.append(f"  other chain probe outcomes: {tot['te_elsewhere']} expired elsewhere, "
                   f"{tot['lost_detection']} lost before the PLR detected the failure, "
                   f"{tot['lost_reply']} lost on the way back, "
                   f"{tot['lost_repair']} lost on the repair, {tot['lost']} lost otherwise, "
                   f"{tot['unreachable']} unreachable, {tot['errors']} not sent")
        by: dict[str, dict] = {}
        rare = []
        for a in analyses:
            for g in a["segments"]:
                if g.get("probe_runs") != "icmp6":
                    continue
                d = by.setdefault(a["failure"], dict.fromkeys(
                    ("loops", "sent", "caught", "delivered", "detect", "back", "repair",
                     "other", "errors"), 0))
                if g.get("probe_loop_us"):
                    d["loops"] += 1
                    d["sent"] += bool(g["probe_in_loop"])
                    d["caught"] += bool(g["probe_te_in_loop"])
                d["delivered"] += g.get("probe_delivered_in_loop") or 0
                d["detect"] += g["probe_lost_detection"]
                d["back"] += g["probe_lost_reply"]
                d["repair"] += g["probe_lost_repair"]
                d["other"] += g["probe_lost"]
                d["errors"] += g["probe_errors"]
                for e in (g.get("probe_events") or "").split("; "):
                    if e.startswith("lost ") and ("'s repair" in e or len(e.split()) == 2):
                        rare.append(f"{a['failure']} {a['rows'][0]['trial']} {g['segment']} {e}")
        if len(by) > 1:
            out.append("  by failure: loops predicted, with a probe sent in them, confirmed; probes "
                       "delivered in a loop; lost before detection, on the way back, on the repair, "
                       "otherwise; not sent")
            for f, d in sorted(by.items()):
                out.append(f"    {f:10} {d['loops']:4} {d['sent']:4} {d['caught']:4}   "
                           f"{d['delivered']:4}   {d['detect']:4} {d['back']:4} {d['repair']:4} "
                           f"{d['other']:4}   {d['errors']:4}")
        if rare:
            out.append(f"  lost on a repair or with no explanation ({len(rare)}): "
                       + "; ".join(rare[:12]) + (" ..." if len(rare) > 12 else ""))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", nargs="+",
                    help="capture/<failure>/<trial> (no suffix) or capture/<failure>; several allowed")
    ap.add_argument("--failure", help="default: the capture directory's name")
    ap.add_argument("--csv", help="write every row here")
    ap.add_argument("--brief", action="store_true",
                    help="two lines per episode, then statistics pooled over all of them")
    args = ap.parse_args(argv)
    G = T.load_graph()
    stems = []
    for p in map(Path, args.path):
        stems += (sorted(x.with_suffix("") for x in p.glob("*.log")) if p.is_dir()
                  else [p.with_suffix("") if p.suffix in (".log", ".frr") else p])
    if not stems:
        ap.error(f"no captures under {' '.join(args.path)}")
    rows, segs, bad, done = [], [], 0, []
    for stem in stems:
        try:
            a = analyse(G, stem, args.failure)
        except Exception as exc:          # one unreadable episode must not hide the rest
            import traceback
            where = traceback.extract_tb(exc.__traceback__)[-1]
            print(f"\n{stem}: ERROR {type(exc).__name__}: {exc} "
                  f"({Path(where.filename).name}:{where.lineno})")
            bad += 1
            continue
        if args.brief:
            print("\n".join(brief(a)))
        else:
            report(a)
        done.append(a)
        rows += a["rows"]
        segs += a["segments"]
        bad += bool(a["problems"])
    if args.csv and rows:
        out = Path(args.csv)
        P.write_csv(out, rows)
        seg_path = out.with_name(out.stem + "_segments" + out.suffix)
        P.write_csv(seg_path, [{k: v for k, v in g.items() if not k.startswith("_")}
                               for g in segs])
        print(f"\nwritten {out}: {len(rows)} rows, {seg_path}: {len(segs)} rows")
    if args.brief and done:
        print()
        print("\n".join(pooled(G, done)))
    print(f"\n{len(stems) - bad} of {len(stems)} episodes complete")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
