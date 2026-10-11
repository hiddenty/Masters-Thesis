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
                      (capture rules R4a and R6)

All times are integer microseconds after t0. The rows are the calibration's
input: receipt gaps for lambda, installation minus receipt for mu, the
endpoints' origination for gamma, and the per-route spread for A8.

    python src/episode_events.py capture/LOSA-SNVA/000
    python src/episode_events.py capture/LOSA-SNVA --csv outputs/episode_events.csv
"""

from __future__ import annotations

import argparse
import ipaddress
import sys
from pathlib import Path

import capture_parse as CP
import install_race as IR
import provenance as P
import router_log as RL
import testbed as TB
import topology as T

WEIGHT = "weight"
DETECTION_WINDOW_US = 2_000_000   # the peer's carrier loss is looked for this long after t0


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
    times = CP.installation_times(found)

    frr_path = stem.with_suffix(".frr")
    log = RL.parse_lines(frr_path.read_text().splitlines(keepends=True)) if frr_path.exists() else None
    x = (RL.episode(G, log.entries, failure, t0.t_us,
                    prefixes=[str(p) for _, p in routes])
         if log else {"endpoints": {}, "receipts": {}, "dplane": {}, "problems": []})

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

    rows = []
    for v in sorted(G):
        role = "failing endpoint" if v == s else "peer endpoint" if v == t else "router"
        end = x["endpoints"].get(v, {})
        rcp = x["receipts"].get(v) or {}
        theta, spread, n_inst, n_exp = times.get(v, (None, None, 0, 0))
        row = {"failure": failure, "trial": stem.name, "router": v, "role": role,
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
        for d in IR.chain_destinations():
            key = next(((w, p) for (w, p), r in routes.items()
                        if w == v and r["dest"] == d), None)
            rec = found.get(key) if key else None
            dp = x["dplane"].get(key, {}) if key else {}
            row[f"install_{d}_us"] = rel(rec["install"].t_us) if rec and rec["install"] else None
            row[f"zebra_send_{d}_us"] = rel(dp.get("send_us"))
            row[f"zebra_result_{d}_us"] = rel(dp.get("result_us"))
            row[f"reprogrammed_{d}"] = len(rec["old"]) + len(rec["after"]) if rec else 0
            row[f"repair_{d}_us"] = repair.get((v, d))
        rows.append(row)
    return {"failure": failure, "t0": t0, "iface": iface, "rows": rows,
            "problems": problems, "log": log, "capture": cap}


# --- report ---------------------------------------------------------------------

def ms(us):
    return RL.fmt_ms(us) if us is not None else "-"


def report(a: dict) -> None:
    t0 = a["t0"]
    print(f"\n{a['failure']} {a['rows'][0]['trial']}: t0 {t0.node} {a['iface']} "
          f"(capture line {t0.lineno}); times in ms after t0")
    if a["log"] is not None:
        print(f"  router log: {RL.summary(a['log'])}")
    print(f"  {'router':7}{'detect':>9}{'adj down':>10}{'sent':>10}{'receipt':>10}"
          f"{'from':>6}{'reflood':>9}{'theta':>10}{'theta-info':>11}{'spread':>8}")
    for r in a["rows"]:
        refl = (r["reflood_us"] - r["receipt_us"]
                if r["reflood_us"] is not None and r["receipt_us"] is not None else None)
        inst = f"{r['routes_installed']}/{r['routes_expected']}" if r["routes_expected"] else ""
        print(f"  {r['router']:7}{ms(r['detection_us']):>9}{ms(r['adj_down_us']):>10}"
              f"{ms(r['origination_us']):>10}{ms(r['receipt_us']):>10}"
              f"{(r['receipt_from'] or '-'):>6}{ms(refl):>9}{ms(r['theta_us']):>10}"
              f"{ms(r['theta_after_info_us']):>11}{ms(r['spread_us']):>8}  {inst}")
    print("  theta-info: installation after receipt; at an endpoint, after its own first transmission")
    dests = IR.chain_destinations()
    print("  chain routes (kernel installation; zebra request, result):")
    for r in a["rows"]:
        for d in dests:
            if r[f"install_{d}_us"] is None and r[f"zebra_send_{d}_us"] is None:
                continue
            extra = f"  re-programmed {r[f'reprogrammed_{d}']}" if r[f"reprogrammed_{d}"] else ""
            print(f"    {r['router']:6} to {d:5} installed {ms(r[f'install_{d}_us']):>9}"
                  f"   zebra {ms(r[f'zebra_send_{d}_us'])}, {ms(r[f'zebra_result_{d}_us'])}{extra}")
    for r in a["rows"]:
        for d in dests:
            if r[f"repair_{d}_us"] is not None:
                print(f"  repair at {r['router']} for {d}: route through {a['iface']} "
                      f"deleted at {ms(r[f'repair_{d}_us'])}")
    for p in a["problems"]:
        print(f"  PROBLEM {p}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", help="capture/<failure>/<trial> (no suffix) or capture/<failure>")
    ap.add_argument("--failure", help="default: the capture directory's name")
    ap.add_argument("--csv", help="write every row here")
    args = ap.parse_args(argv)
    G = T.load_graph()
    path = Path(args.path)
    stems = (sorted(p.with_suffix("") for p in path.glob("*.log")) if path.is_dir()
             else [path.with_suffix("") if path.suffix in (".log", ".frr") else path])
    if not stems:
        ap.error(f"no captures under {path}")
    rows, bad = [], 0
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
        report(a)
        rows += a["rows"]
        bad += bool(a["problems"])
    if args.csv:
        P.write_csv(Path(args.csv), rows)
        print(f"\nwritten {args.csv}: {len(rows)} rows")
    print(f"\n{len(stems) - bad} of {len(stems)} episodes complete")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
