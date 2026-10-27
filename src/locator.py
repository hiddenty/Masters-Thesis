"""
Chapter 4's locator campaign (work plan, decision D1, 27 October 2026).

The event of Chapter 3, Section 3.1: router d advertises a prefix, and every
other router floods d's LSP, runs SPF and installs its route to the prefix.
The routers' own locators stay as they are, because the TI-LFA repairs and
the decapsulation SIDs depend on them. d advertises instead a prefix of a
locator's length (/48) in a block that no router's route covers
(fc00:1::/32), on its loopback, which IS-IS already carries as a passive
interface at metric 0. A SID inside an existing locator would need no
convergence at all (Section 3.1.2), so the prefix must be new.

What an episode measures, all from the kernel captures and the router logs,
in one clock (the routers share the VM's kernel):

  origination  d's first transmission of its own LSP after the event: state 0
  receipt      each other router's first copy of that LSP (or a later one)
  installation each other router's route to the prefix: the earlier of the
               monitor's line and zebra's result for it (step 4, 11 Oct 2026)

Times are from d's origination, less the installation floor delta, as for
the failure episodes (convergence.measured). T_all is the last installation
over every router but d; T_seg the last over the routers on the chain
segment that ends at d (the segment's source to d, d excluded).

    python src/locator.py --record    predictions and criteria, before the run
    python src/locator.py --process   the captures -> outputs/locator_events.csv
    python src/locator.py             the comparison; outputs/locator_results.csv,
                                      outputs/locator_report.txt
    python src/locator.py --try KSCY [--episodes 2]
                                      pilot episodes before the campaign, under
                                      capture/locator-pilot/ and outside its plan and log

The episodes themselves run from src/campaign.py:

    python src/campaign.py --phase locator --counts SNVA=30,KSCY=30,CHIN=30 --bench-max 13.5
"""

from __future__ import annotations

import io
import ipaddress
import subprocess
import sys
import time
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np

import capture_parse as CP
import convergence as CV
import provenance as P
import router_log as RL
import testbed as TB
import topology as T

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
CAPTURE = ROOT / "capture" / "locator"

# the destinations of tenant A's three segments, and each segment's source
TARGETS = ("SNVA", "KSCY", "CHIN")
SOURCE = {d: s for s, d in CV.CHAIN}
COUNTS = {d: 30 for d in TARGETS}
BLOCK = "fc00:1::/32"
BENCH_MAX_MS = 13.5        # run 1 11.1 ms, run 3 11.59 ms, run 2 (too slow) 15.5 ms

CAPTURE_S = 3.0            # after the event: lsp-gen-interval is 1 s, installation ~ 0.1 s
WITHDRAW_S = 10.0          # longest wait for the withdrawal at every router
SETTLE_S = 2.0             # after the withdrawal, so the next LSP is not batched with it
EXCESS_MAX_MS = 2.0        # L1: largest excess of the model over the measured mean after
                           # failures, 1.6 ms (outputs/convergence_report.txt C), rounded up
COMPLETE_MIN = 0.95        # L3
BOOT = 4000


# --- the event ----------------------------------------------------------------

def prefix(i: int) -> str:
    return f"fc00:1:{i}::/48"


def address(i: int) -> str:
    return f"fc00:1:{i}::1/48"


def container(v: str) -> str:
    return f"clab-{TB.LAB_NAME}-{v.lower()}"


def advertise_command(v: str, i: int, add: bool = True) -> list[str]:
    """d adds (or removes) the address on its loopback; isisd then advertises
    (or withdraws) the prefix in its LSP."""
    return ["docker", "exec", container(v), "vtysh",
            "-c", "configure terminal", "-c", "interface lo",
            "-c", ("" if add else "no ") + f"ipv6 address {address(i)}"]


def present_command(v: str, i: int) -> list[str]:
    return ["docker", "exec", container(v), "ip", "-6", "route", "show", prefix(i)]


def holders(G, d: str, i: int, run=subprocess.run) -> list[str]:
    """The routers other than d that still have a route to the prefix."""
    out = []
    for v in sorted(G):
        if v == d:
            continue
        r = run(present_command(v, i), capture_output=True, text=True, timeout=20)
        if r.stdout.strip():
            out.append(v)
    return out


def wait_withdrawn(G, d: str, i: int, timeout_s: float = WITHDRAW_S, run=subprocess.run,
                   clock=time.monotonic, sleep=time.sleep) -> tuple[list[str], float]:
    """Poll until no router but d has the route; return the routers that still
    do at the timeout (empty when withdrawn) and the seconds it took."""
    start = clock()
    while True:
        left = holders(G, d, i, run)
        if not left or clock() - start >= timeout_s:
            return left, round(clock() - start, 2)
        sleep(0.2)


def plan(counts: dict[str, int], rng) -> list[tuple[str, int]]:
    """(router, trial) in an order drawn from the phase's own seed stream."""
    items = [(d, t) for d in TARGETS if d in counts for t in range(counts[d])]
    return [items[k] for k in rng.permutation(len(items))]


def parse_counts(text: str) -> dict[str, int]:
    """"SNVA=30,KSCY=30" -> {router: episodes}, routers from TARGETS."""
    out = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        d, _, n = part.partition("=")
        if d not in TARGETS:
            raise ValueError(f"{d!r} is not one of the locator campaign's routers: {', '.join(TARGETS)}")
        if not n.isdigit() or int(n) < 1:
            raise ValueError(f"{part!r}: the count must be a positive whole number")
        out[d] = int(n)
    if not out:
        raise ValueError("no counts given")
    return out


# --- one episode --------------------------------------------------------------

def episode(G, d: str, cap_text: str, frr_text: str, event_us: int,
            delta_ms: float = CV.DELTA_MS) -> dict:
    """Origination, receipts and installations for one advertisement, in ms
    from d's origination; installations also less delta."""
    i = TB.node_index(G)[d]
    pfx = ipaddress.IPv6Network(prefix(i))
    cap = CP.parse_lines(cap_text.splitlines(keepends=True))
    log = RL.parse_lines(frr_text.splitlines(keepends=True))
    own = RL.own_lsp(G, d)
    ordered = RL.by_time(log.entries)
    problems = []

    regen = next((x for x in ordered if x.node == d and x.kind == "regen"
                  and x.f["lsp"] == own and x.t_us >= event_us), None)
    floor = regen.f["seq"] if regen else 0
    if regen is None:
        problems.append(f"{d}: no regeneration of its LSP logged after the event")
    orig = next((x for x in ordered if x.node == d and x.kind == "send" and x.f["lsp"] == own
                 and x.t_us >= event_us and x.f["seq"] >= floor), None)
    if orig is None:
        problems.append(f"{d}: no transmission of its LSP after the event")
        return {"router": d, "origination_us": None, "rows": [], "problems": problems,
                "t_all_ms": None, "t_seg_ms": None}
    o_us, seq = orig.t_us, orig.f["seq"]

    adds = {}
    for ev in CP.by_time(cap.events):
        if (ev.node != d and not ev.deleted and ev.prefix == pfx and ev.table == "main"
                and ev.t_us >= event_us):
            adds.setdefault(ev.node, ev.t_us)
    rows = []
    for v in sorted(G):
        if v == d:
            continue
        rcvd = next((x for x in ordered if x.node == v and x.kind == "rcvd" and x.f["lsp"] == own
                     and x.t_us >= event_us and x.f["seq"] >= seq), None)
        mon = adds.get(v)
        dp = {"sends": [x for x in ordered if x.node == v and x.kind == "dp_send"
                        and x.f["prefix"] == pfx and x.t_us >= event_us],
              "results": [x for x in ordered if x.node == v and x.kind == "dp_result"
                          and x.f["prefix"] == pfx and x.t_us >= event_us]}
        res = RL.programming(dp, mon)["result_us"] if mon is not None else None
        theta = None if mon is None else (mon if res is None else min(mon, res))
        if rcvd is None:
            problems.append(f"{v}: no copy of {d}'s new LSP received")
        if theta is None:
            problems.append(f"{v}: no installation of {prefix(i)} in the capture")
        rows.append({"router": v,
                     "receipt_ms": None if rcvd is None else (rcvd.t_us - o_us) / 1000,
                     "install_ms": None if theta is None else (theta - o_us) / 1000 - delta_ms,
                     "install_after_receipt_ms": (None if rcvd is None or theta is None
                                                  else (theta - rcvd.t_us) / 1000)})
    inst = {r["router"]: r["install_ms"] for r in rows}
    seg = CV.path_routers(G, SOURCE[d], d)
    t_all = max(inst.values()) if all(x is not None for x in inst.values()) else None
    t_seg = max(inst[v] for v in seg) if all(inst[v] is not None for v in seg) else None
    return {"router": d, "origination_us": o_us, "origination_lag_ms": (o_us - event_us) / 1000,
            "rows": rows, "problems": problems, "t_all_ms": t_all, "t_seg_ms": t_seg}


# --- the model ----------------------------------------------------------------

def receipt_means(G, d: str, kappa: float) -> dict[str, float]:
    """E[R_v], the expected time from d's origination to v's receipt under the
    node clock (Chapter 3, T1), in units of 1/mu, by first-step analysis on
    the informed set alone (installations do not move it)."""
    lam = 1.0 / float(kappa)
    nbrs = {v: frozenset(G.neighbors(v)) for v in G}

    @lru_cache(maxsize=None)
    def h(I: frozenset, v: str) -> float:
        if v in I:
            return 0.0
        front = [y for y in G if y not in I and nbrs[y] & I]
        q = lam * len(front)
        return (1.0 + sum(lam * h(I | {y}, v) for y in front)) / q

    sys.setrecursionlimit(max(1000, 4 * len(G) + 100))
    return {v: h(frozenset({d}), v) for v in G if v != d}


def predictions(G, kappa: float, mu: float) -> dict:
    """Everything the record fixes before the run, in ms from d's origination
    and less delta: the network chain over every router and over the
    segment's routers, the path chain, and each router's mean receipt and
    installation."""
    out = {}
    for d in TARGETS:
        seg = CV.path_routers(G, SOURCE[d], d)
        net_all = CV.network_time(G, {d}, set(G) - {d}, kappa)["mean"]
        net_seg = CV.network_time(G, {d}, set(seg), kappa)["mean"]
        lin = CV.linear_chain(len(seg), kappa)
        r = receipt_means(G, d, kappa)
        out[d] = {"segment": f"{SOURCE[d]}->{d}", "path": seg,
                  "t_all_ms": net_all / mu, "t_seg_ms": net_seg / mu,
                  "path_chain_ms": lin["mean"] / mu, "path_chain_sd_ms": lin["var"] ** 0.5 / mu,
                  "receipt_ms": {v: x / mu for v, x in r.items()},
                  "install_ms": {v: (x + 1.0) / mu for v, x in r.items()}}
    return out


CRITERIA = f"""Criteria, fixed before the run (kept episodes: completed and not flagged):
  L1. Network chain. For each advertising router, the network chain's mean time
      to the last installation, over every other router and over the segment's
      routers, lies between the lower end of the measured mean's 95% interval
      and {EXCESS_MAX_MS:.1f} ms above the measured mean (after failures the model
      was 0.0 to 1.6 ms above the mean in nine of ten comparisons).
  L2. Path chain (Proposition 3.1). For each segment, the path chain's mean
      N(1 + kappa)/mu is at or above the lower end of the measured mean's 95%
      interval of T_seg.
  L3. Completeness. In at least {COMPLETE_MIN:.0%} of the kept episodes at each router,
      every other router's installation and d's origination are found.
  The session starts only if its CPU benchmark is at most {BENCH_MAX_MS} ms."""


def record_text(G, par: dict) -> str:
    k, mu = par["kappa_node"], par["mu"]
    pred = predictions(G, k, mu)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("Chapter 4's locator campaign (work plan D1, 27 October 2026): router d advertises")
        print(f"a /48 in {BLOCK} on its loopback; every other router installs its route to it.")
        print("Plan: python src/campaign.py --phase locator --counts "
              + ",".join(f"{d}={n}" for d, n in COUNTS.items()) + f" --bench-max {BENCH_MAX_MS}")
        print(f"  {sum(COUNTS.values())} episodes\n")
        print(f"Predictions at kappa {k:.4f}, mu {mu:.4f}/ms (1/mu {1 / mu:.2f} ms), node clock;")
        print("ms from d's origination, installations less delta:")
        for d, p in pred.items():
            print(f"  {d}: every other router, network chain {p['t_all_ms']:.2f} | segment {p['segment']}"
                  f" (path {' '.join(p['path'])}, N = {len(p['path'])}): network chain"
                  f" {p['t_seg_ms']:.2f}, path chain {p['path_chain_ms']:.2f} (sd {p['path_chain_sd_ms']:.2f})")
            print("      mean receipt / installation: " + ", ".join(
                f"{v} {p['receipt_ms'][v]:.2f}/{p['install_ms'][v]:.2f}" for v in sorted(p["receipt_ms"])))
        print("\n" + CRITERIA)
    return buf.getvalue()


# --- the campaign's records -----------------------------------------------------

def load_log(outputs: Path | None = None) -> dict:
    """The campaign's episode log, with any resumed run's beside it
    (campaign.episodes_csv)."""
    outputs = OUT if outputs is None else outputs
    out = {}
    for path in [outputs / "episodes-locator.csv",
                 *sorted(outputs.glob("episodes-locator-from-*.csv"))]:
        if path.exists():
            _, rows = P.read_csv(path)
            out.update({(r["router"], int(r["trial"])): r for r in rows})
    return out


def kept(log_row: dict) -> bool:
    return log_row.get("status") == "ok" and not log_row.get("flags")


def process(G, root: Path | None = None, outputs: Path | None = None) -> list[dict]:
    root = CAPTURE if root is None else root
    log = load_log(outputs)
    rows = []
    for (d, t), lr in sorted(log.items()):
        stem = root / d / f"{t:03d}"
        if lr.get("status") != "ok" or not stem.with_suffix(".log").exists():
            continue
        frr = stem.with_suffix(".frr")
        a = episode(G, d, stem.with_suffix(".log").read_text(),
                    frr.read_text() if frr.exists() else "", int(lr["event_us"]))
        base = {"advertiser": d, "trial": t, "kept": kept(lr),
                "origination_lag_ms": a.get("origination_lag_ms"),
                "t_all_ms": a["t_all_ms"], "t_seg_ms": a["t_seg_ms"],
                "problems": "; ".join(a["problems"])[:300]}
        for r in a["rows"] or [{"router": "", "receipt_ms": None, "install_ms": None,
                                "install_after_receipt_ms": None}]:
            rows.append({**base, **r})
    return rows


def mean_ci(x, rng, n: int = BOOT) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    b = rng.choice(x, (n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def report(G, rows: list[dict], par: dict) -> tuple[str, list[dict]]:
    k, mu = par["kappa_node"], par["mu"]
    pred = predictions(G, k, mu)
    rng = np.random.default_rng(20261027)
    out = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Chapter 4's locator campaign against the predictions recorded before it "
              f"(kappa {k:.4f}, mu {mu:.4f}/ms)\n")
        met = {"L1": True, "L2": True, "L3": True}
        for d in TARGETS:
            ep = {}
            for r in rows:
                if r["advertiser"] == d and r["kept"]:
                    ep.setdefault(r["trial"], r)
            n = len(ep)
            if not n:
                print(f"  {d}: no kept episodes")
                met = {key: False for key in met}
                continue
            complete = [e for e in ep.values() if e["t_all_ms"] not in (None, "")]
            share = len(complete) / n
            p = pred[d]
            print(f"  {d} advertises ({n} kept episodes, {len(complete)} complete, {share:.0%})")
            for key, model, label in (("t_all_ms", p["t_all_ms"], "every other router"),
                                      ("t_seg_ms", p["t_seg_ms"], f"segment {p['segment']}")):
                x = [float(e[key]) for e in ep.values() if e[key] not in (None, "")]
                m, lo, hi = mean_ci(x, rng)
                ok = lo <= model <= m + EXCESS_MAX_MS
                met["L1"] &= ok
                out.append({"advertiser": d, "quantity": key, "episodes": len(x), "measured_ms": m,
                            "lo_ms": lo, "hi_ms": hi, "model_ms": model, "L1": ok})
                print(f"    {label:28s} measured {m:.2f} ms ({lo:.2f}-{hi:.2f}), network chain "
                      f"{model:.2f} ms, difference {model - m:+.2f} -> L1 {'met' if ok else 'not met'}")
                if key == "t_seg_ms":
                    ok2 = p["path_chain_ms"] >= lo
                    met["L2"] &= ok2
                    out[-1].update({"path_chain_ms": p["path_chain_ms"], "L2": ok2})
                    print(f"    {'':28s} path chain {p['path_chain_ms']:.2f} ms -> L2 {'met' if ok2 else 'not met'}")
            ok3 = share >= COMPLETE_MIN
            met["L3"] &= ok3
            print(f"    completeness {share:.0%} -> L3 {'met' if ok3 else 'not met'}")
            print("    mean receipt and installation by router, measured (model), ms:")
            for v in sorted(p["receipt_ms"]):
                rr = [float(r["receipt_ms"]) for r in rows if r["advertiser"] == d and r["kept"]
                      and r["router"] == v and r["receipt_ms"] not in (None, "")]
                ii = [float(r["install_ms"]) for r in rows if r["advertiser"] == d and r["kept"]
                      and r["router"] == v and r["install_ms"] not in (None, "")]
                out.append({"advertiser": d, "quantity": f"router {v}", "episodes": len(ii),
                            "receipt_ms": float(np.mean(rr)) if rr else None,
                            "receipt_model_ms": p["receipt_ms"][v],
                            "install_ms_mean": float(np.mean(ii)) if ii else None,
                            "install_model_ms": p["install_ms"][v]})
                if rr and ii:
                    print(f"      {v:5s} receipt {np.mean(rr):5.2f} ({p['receipt_ms'][v]:5.2f})  "
                          f"installation {np.mean(ii):5.2f} ({p['install_ms'][v]:5.2f})")
        print("\n  " + ", ".join(f"{k} {'met' if v else 'not met'}" for k, v in met.items()))
    return buf.getvalue(), out


# --- pilot episodes, before the campaign ----------------------------------------

def show(G, d: str, a: dict) -> str:
    """One episode's analysis, for the pilot."""
    lines = [f"  {d}: origination {a.get('origination_lag_ms') or float('nan'):.1f} ms after the event"]
    for r in a["rows"]:
        rc, ins = r["receipt_ms"], r["install_ms"]
        lines.append(f"    {r['router']:5s} receipt {'-' if rc is None else f'{rc:6.2f}'}  "
                     f"installation less delta {'-' if ins is None else f'{ins:6.2f}'} ms")
    fmt = lambda x: "incomplete" if x is None else f"{x:.2f} ms"
    lines.append(f"    T_all {fmt(a['t_all_ms'])}, T_seg ({SOURCE[d]}->{d}) {fmt(a['t_seg_ms'])}")
    lines += [f"    problem: {p}" for p in a["problems"]]
    return "\n".join(lines)


def try_pilot(d: str, episodes: int = 2) -> int:
    """Run `episodes` advertisements at d with the campaign's own episode
    (campaign.run_locator_episode) and analyse each at once. Exit 0 when
    every one completed, unflagged, with every router's installation found."""
    import campaign as C
    G = T.load_graph()
    root = ROOT / "capture" / "locator-pilot"
    bench = C.cpu_bench_ms()
    print(f"\n  Locator pilot at {d}: {episodes} episode{'s' if episodes != 1 else ''}, "
          f"prefix {prefix(TB.node_index(G)[d])}; cpu benchmark {bench} ms\n")
    ok = True
    for t in range(episodes):
        rec = C.run_locator_episode(G, d, t, root, bench)
        print(f"  #{t}: {rec['status']}{' (' + rec['reason'] + ')' if rec['reason'] else ''}; "
              f"{rec['included']} of {G.number_of_nodes() - 1} installations captured; "
              f"withdrawn in {rec['withdrawn_s']} s; flags {rec['flags'] or 'none'}")
        stem = root / d / f"{t:03d}"
        if rec["status"] != "ok" or not stem.with_suffix(".log").exists():
            ok = False
            continue
        frr = stem.with_suffix(".frr")
        a = episode(G, d, stem.with_suffix(".log").read_text(),
                    frr.read_text() if frr.exists() else "", int(rec["event_us"]))
        print(show(G, d, a))
        ok &= not rec["flags"] and a["t_all_ms"] is not None
    print(f"\n  {'PASS' if ok else 'FAIL'}: the files are under capture/locator-pilot/{d}/\n")
    return 0 if ok else 1


def main(argv=None) -> int:
    import argparse
    import objective2_two_set as O2
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", action="store_true", help="write the predictions before the run")
    ap.add_argument("--process", action="store_true", help="turn the captures into locator_events.csv")
    ap.add_argument("--try", dest="pilot", metavar="ROUTER", choices=TARGETS,
                    help="pilot episodes at ROUTER before the campaign")
    ap.add_argument("--episodes", type=int, default=2, help="--try: how many (default 2)")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    if a.pilot:
        return try_pilot(a.pilot, a.episodes)
    G = T.load_graph()
    par = O2.calibrated()
    if a.record:
        text = record_text(G, par)
        print(text, end="")
        if not a.no_write:
            P.write_text(OUT / "locator_record.txt", text, comment="#")
            print("\n  written  outputs/locator_record.txt")
        return 0
    if not (OUT / "locator_record.txt").exists():
        print("outputs/locator_record.txt is missing: the predictions must be recorded before the run")
        return 2
    if a.process:
        rows = process(G)
        if not rows:
            print("no completed episodes with a capture under capture/locator")
            return 2
        if not a.no_write:
            P.write_csv(OUT / "locator_events.csv", rows,
                        list(dict.fromkeys(k for r in rows for k in r)))
            print(f"  written  outputs/locator_events.csv ({len(rows)} rows)")
        return 0
    _, rows = P.read_csv(OUT / "locator_events.csv")
    for r in rows:
        r["kept"] = str(r["kept"]) == "True"
        r["trial"] = int(r["trial"])
    text, res = report(G, rows, par)
    print(text, end="")
    if not a.no_write:
        P.write_csv(OUT / "locator_results.csv", res, list(dict.fromkeys(k for r in res for k in r)))
        P.write_text(OUT / "locator_report.txt", text, comment="#")
        print("\n  written  outputs/locator_results.csv  outputs/locator_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
