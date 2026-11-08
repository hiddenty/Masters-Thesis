"""Export every router's installation time for every locator, and each router's LSP receipts,
from the study's captures. Inputs for Analysis L (the load model) and Analysis G (the refit).

Run from the repository root, with the venv active:
    THESIS_DATA=study python analysis/load/export_timelines.py --phase calibration --phase evaluation

It uses the repository's own parsers, so a route's installation time follows the chapter's rule:
R4a for the route (first IS-IS programming through the interface to the post-failure next hop),
taken as the earlier of the monitor's line and zebra's result (step 4, 11 Oct 2026).
The only change from episode_events.py is that every locator is covered, not only the chain's.

Writes into study/outputs/:
  timelines_installs.csv  phase, failure, trial, router, dest, locator, pre_nh, post_nh,
                          install_us, monitor_us, zebra_result_us, status
                          (times in us after t0; status ok | missing | transient)
  timelines_receipts.csv  phase, failure, trial, router, role, detection_us, origination_us,
                          first_us, first_from, second_us, second_from
                          (endpoints: first = own origination, second = the partner's LSP)
  timelines_episodes.csv  phase, failure, trial, t0_epoch_us, status, flags, kept, problems
"""
from __future__ import annotations

import argparse
import csv
import ipaddress
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import capture_parse as CP   # noqa: E402
import router_log as RL      # noqa: E402
import testbed as TB         # noqa: E402
import topology as T         # noqa: E402

WEIGHT = "weight"


def interface_to(G, v, peer):
    for ifname, p in TB.interface_map(G)[v].items():
        if p == peer:
            return ifname
    raise KeyError(f"{v} has no link to {peer}")


def all_routes(G, failure):
    """(router, locator) -> dest, next hops and interfaces, for every router whose next hop
    towards any destination changes when the link fails."""
    s, t = failure.split("-")
    Gf = G.copy()
    Gf.remove_edge(s, t)
    idx = TB.node_index(G)
    out = {}
    for d in sorted(G):
        pre, post = CP.next_hops(G, d, WEIGHT), CP.next_hops(Gf, d, WEIGHT)
        for v in sorted(G):
            if v == d or pre[v] == post[v]:
                continue
            out[(v, ipaddress.IPv6Network(TB.locator(idx[d])))] = {
                "dest": d, "pre": pre[v], "post": post[v],
                "pre_dev": interface_to(G, v, pre[v]), "post_dev": interface_to(G, v, post[v])}
    return out


def read_episodes(outputs: Path, phase: str) -> dict:
    """(failure, trial) -> the episode's row, over every session file of the phase."""
    rows = {}
    for p in sorted(outputs.glob(f"episodes-{phase}*.csv")):
        with open(p) as f:
            for r in csv.DictReader(line for line in f if not line.startswith("#")):
                rows[(r["failure"], int(r["trial"]))] = r
    return rows


def analyse(G, stem: Path, failure: str):
    s, t = failure.split("-")
    iface = RL.failed_interface(G, failure)
    cap = CP.parse_lines(stem.with_suffix(".log").read_text().splitlines(keepends=True))
    t0 = CP.find_t0(cap.events, s, iface)
    routes = all_routes(G, failure)
    expected = {k: r["post_dev"] for k, r in routes.items()}
    pre_dev = {k: r["pre_dev"] for k, r in routes.items()}
    found = CP.chain_installs(cap.events, t0.t_us, expected, pre_dev)

    idx = TB.node_index(G)
    frr = stem.with_suffix(".frr")
    log = RL.parse_lines(frr.read_text().splitlines(keepends=True)) if frr.exists() else None
    x = (RL.episode(G, log.entries, failure, t0.t_us,
                    prefixes=[str(p) for _, p in routes] + [TB.loopback(i) for i in idx.values()])
         if log else {"endpoints": {}, "receipts": {}, "dplane": {}, "problems": ["no .frr file"]})

    rel = lambda us: None if us is None else us - t0.t_us
    installs = []
    for key, rec in found.items():
        r = routes[key]
        mon = rec["install"].t_us if rec["install"] else None
        res = RL.programming(x["dplane"].get(key), mon)["result_us"] if mon is not None else None
        theta = None if mon is None else (mon if res is None else min(mon, res))
        status = "missing" if mon is None else ("transient" if rec["transient"] else "ok")
        installs.append({"router": key[0], "dest": r["dest"], "locator": str(key[1]),
                         "pre_nh": r["pre"], "post_nh": r["post"], "install_us": rel(theta),
                         "monitor_us": rel(mon), "zebra_result_us": rel(res), "status": status})

    receipts = []
    det = {}
    for e in (s, t):
        ev = next((v for v in CP.by_time(cap.events)
                   if v.node == e and v.deleted and v.dev == iface
                   and abs(v.t_us - t0.t_us) <= 2_000_000), None)
        det[e] = ev.t_us if ev else None
    for e in (s, t):
        end = x["endpoints"].get(e, {})
        receipts.append({"router": e, "role": "endpoint", "detection_us": rel(det[e]),
                         "origination_us": rel(end.get("origination_us")),
                         "first_us": rel(end.get("origination_us")), "first_from": e,
                         "second_us": rel(end.get("partner_rcvd_us")),
                         "second_from": t if e == s else s})
    for v, rc in x["receipts"].items():
        receipts.append({"router": v, "role": "router", "detection_us": None, "origination_us": None,
                         "first_us": rel(rc["t_us"]) if rc else None,
                         "first_from": rc["from"] if rc else None,
                         "second_us": rel(rc["second_us"]) if rc else None,
                         "second_from": rc["second_from"] if rc else None})
    return t0.t_us, installs, receipts, x["problems"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", action="append", required=True)
    ap.add_argument("--data", default=os.environ.get("THESIS_DATA", "study"))
    a = ap.parse_args(argv)
    G = T.load_graph()
    base = ROOT / a.data
    outputs = base / "outputs"
    files = {k: open(outputs / f"timelines_{k}.csv", "w", newline="")
             for k in ("installs", "receipts", "episodes")}
    w_inst = csv.writer(files["installs"]); w_rcp = csv.writer(files["receipts"])
    w_ep = csv.writer(files["episodes"])
    w_inst.writerow(["phase", "failure", "trial", "router", "dest", "locator", "pre_nh", "post_nh",
                     "install_us", "monitor_us", "zebra_result_us", "status"])
    w_rcp.writerow(["phase", "failure", "trial", "router", "role", "detection_us", "origination_us",
                    "first_us", "first_from", "second_us", "second_from"])
    w_ep.writerow(["phase", "failure", "trial", "t0_epoch_us", "status", "flags", "kept", "problems"])
    n = bad = 0
    for phase in a.phase:
        meta = read_episodes(outputs, phase)
        for stem in sorted((base / "capture" / phase).glob("*/*.log")):
            failure, trial = stem.parent.name, int(stem.stem)
            m = meta.get((failure, trial), {})
            status, flags = m.get("status", "not in episodes file"), m.get("flags", "")
            kept = int(status == "ok" and not flags)
            try:
                t0, inst, rcp, problems = analyse(G, stem.with_suffix(""), failure)
            except Exception as exc:                     # recorded, never silently dropped
                w_ep.writerow([phase, failure, trial, "", status, flags, 0, f"parse error: {exc}"])
                bad += 1
                continue
            for r in inst:
                w_inst.writerow([phase, failure, trial] + [r[k] for k in
                                ("router", "dest", "locator", "pre_nh", "post_nh", "install_us",
                                 "monitor_us", "zebra_result_us", "status")])
            for r in rcp:
                w_rcp.writerow([phase, failure, trial] + [r[k] for k in
                               ("router", "role", "detection_us", "origination_us", "first_us",
                                "first_from", "second_us", "second_from")])
            w_ep.writerow([phase, failure, trial, t0, status, flags, kept, " | ".join(problems)])
            n += 1
    for f in files.values():
        f.close()
    print(f"{n} episodes exported, {bad} with parse errors, into {outputs}/timelines_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
