"""
Why the network chain over-predicts the locator campaign (Chapter 4, step 7,
27 October 2026). Descriptive: nothing here was recorded before the run, and
criterion L1 stays "not met" as reported (outputs/locator_report.txt).

The chain has two stages, flooding (each hop Exp(lambda), the node clock)
and installation (Exp(mu) after receipt, above the floor delta). This splits
the error between them:

  A. Receipts by hop distance from d, measured against the model's E[R_v].
  B. Installation after receipt, less delta, in the locator campaign and in
     the failure campaigns that fitted mu (calibration and evaluation).
  C. T_all and T_seg with each stage in turn replaced by what the campaign
     measured (receipts per episode; installation drawn from the pooled
     excess), by simulation on Abilene.
  D. The network chain with the locator's own mean installation excess in
     place of 1/mu, lambda unchanged.
  E. After a failure each router receives two new LSPs, one from each
     endpoint. From a failure campaign's router logs: the installation excess
     against the gap between the first and the second.
  F. The receipt clock on this event (T1, the node clock, against the link
     clock), with the calibration's tests (calibrate.item4 and fit_lambda),
     from the locator campaign's router logs: each router sends from its
     reflood of d's LSP, d from its origination.

    python src/locator_explain.py [--captures capture/hold] [--events hold]
                                  [--locator capture/locator]
                                  -> outputs/locator_explain.txt
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import networkx as nx
import numpy as np

import math
from collections import Counter, defaultdict

from scipy import stats

import calibrate as C
import convergence as CV
import locator as L
import testbed as TB
import provenance as P
import router_log as RL
import topology as T

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
SEED = 20261027
DRAWS = 100_000
GAP_BINS = ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, float("inf")))


def kept_rows(rows) -> list[dict]:
    return [r for r in rows if str(r["kept"]) == "True" and r["router"]]


def describe(x) -> dict:
    x = np.asarray(x, float)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    return {"n": len(x), "mean": m, "sd": sd, "cv": sd / m if m else float("nan"),
            "median": float(np.median(x)), "q95": float(np.quantile(x, 0.95))}


# --- A. receipts ---------------------------------------------------------------------

def receipts_by_hop(G, rows, kappa: float, mu: float) -> dict[int, dict]:
    """Mean receipt by hop distance from d: measured, and the model's E[R_v]
    over the same (d, v) observations."""
    hops = {d: nx.single_source_shortest_path_length(G, d) for d in L.TARGETS}
    model = {d: L.receipt_means(G, d, kappa) for d in L.TARGETS}
    out: dict[int, dict] = {}
    for r in rows:
        d, v = r["advertiser"], r["router"]
        h = hops[d][v]
        o = out.setdefault(h, {"measured": [], "model": []})
        o["measured"].append(float(r["receipt_ms"]))
        o["model"].append(model[d][v] / mu)
    return {h: {"n": len(o["measured"]), "measured": float(np.mean(o["measured"])),
                "model": float(np.mean(o["model"]))} for h, o in sorted(out.items())}


# --- B. installation ------------------------------------------------------------------

def locator_excess(rows, delta: float = CV.DELTA_MS) -> np.ndarray:
    return np.array([float(r["install_after_receipt_ms"]) - delta for r in rows])


def failure_excess(path: Path, delta: float = CV.DELTA_MS) -> np.ndarray:
    """Installation after information, less delta, at the routers that are
    not endpoints of the failed link, from a campaign's events file."""
    _, rows = P.read_csv(path)
    return np.array([float(r["theta_after_info_us"]) / 1000 - delta for r in rows
                     if r["role"] == "router" and r["theta_after_info_us"] not in ("", None)])


# --- C. which stage carries the error ----------------------------------------------------

def model_receipts(G, d: str, kappa: float, mu: float, n: int, rng) -> np.ndarray:
    """Draws of every router's receipt under the node clock (ms), columns in
    sorted(G) order (convergence.simulate's recursion)."""
    nodes = sorted(G)
    idx = {v: i for i, v in enumerate(nodes)}
    F = rng.exponential(float(kappa), (n, len(nodes))) / mu
    R = np.full((n, len(nodes)), np.inf)
    R[:, idx[d]] = 0.0
    for _ in nodes:
        for v in nodes:
            if v == d:
                continue
            best = np.min(np.stack([R[:, idx[u]] for u in G.neighbors(v)]), axis=0)
            R[:, idx[v]] = np.minimum(R[:, idx[v]], best + F[:, idx[v]])
    return R


def attribution(G, rows, kappa: float, mu: float, n: int = DRAWS, seed: int = SEED) -> dict:
    """Mean T_all and T_seg for each advertiser: the model; measured receipts
    with exponential installation; model receipts with the measured
    installation excess; both measured, drawn independently; and measured."""
    rng = np.random.default_rng(seed)
    exc = locator_excess(rows)
    nodes = sorted(G)
    out = {}
    for d in L.TARGETS:
        mine = [r for r in rows if r["advertiser"] == d]
        if not mine:
            continue
        M = [v for v in nodes if v != d]
        seg = CV.path_routers(G, L.SOURCE[d], d)
        eps: dict = {}
        for r in mine:
            eps.setdefault(r["trial"], {})[r["router"]] = float(r["receipt_ms"])
        full = [e for e in eps.values() if all(v in e for v in M)]
        Rm = np.array([[e[v] for v in M] for e in full])
        Rmeas = Rm[rng.integers(0, len(Rm), n)]
        Rmod = model_receipts(G, d, kappa, mu, n, rng)[:, [nodes.index(v) for v in M]]
        Bexp = rng.exponential(1 / mu, (n, len(M)))
        Bemp = rng.choice(exc, (n, len(M)))
        cols = {"t_all_ms": list(range(len(M))), "t_seg_ms": [M.index(v) for v in seg]}
        res = {}
        for key, c in cols.items():
            res[key] = {"model": float(np.max(Rmod[:, c] + Bexp[:, c], axis=1).mean()),
                        "receipts measured": float(np.max(Rmeas[:, c] + Bexp[:, c], axis=1).mean()),
                        "installation measured": float(np.max(Rmod[:, c] + Bemp[:, c], axis=1).mean()),
                        "both measured": float(np.max(Rmeas[:, c] + Bemp[:, c], axis=1).mean()),
                        "measured": float(np.mean([float(next(r for r in mine if r["trial"] == t)[key])
                                                   for t in eps]))}
        out[d] = res
    return out


# --- D. the chain at the locator's own installation mean ----------------------------------

def refit(G, lam: float, excess_mean: float) -> dict:
    mu = 1.0 / excess_mean
    k = mu / lam
    out = {}
    for d in L.TARGETS:
        seg = CV.path_routers(G, L.SOURCE[d], d)
        out[d] = {"t_all_ms": CV.network_time(G, {d}, set(G) - {d}, k)["mean"] / mu,
                  "t_seg_ms": CV.network_time(G, {d}, set(seg), k)["mean"] / mu,
                  "path_chain_ms": CV.linear_chain(len(seg), k)["mean"] / mu}
    return {"mu": mu, "kappa": k, "by": out}


# --- E. the second endpoint's LSP after a failure -------------------------------------------

def second_lsp_gaps(G, events_rows, captures: Path, delta: float = CV.DELTA_MS) -> list[tuple]:
    """(gap between a router's first and second post-failure LSP, ms;
    installation excess, ms) for every router that is not an endpoint,
    from the router logs under captures/<failure>/<trial>.frr."""
    by: dict = {}
    for r in events_rows:
        by.setdefault((r["failure"], int(r["trial"])), []).append(r)
    out = []
    for (f, t), rs in sorted(by.items()):
        p = captures / f / f"{t:03d}.frr"
        if not p.exists():
            continue
        e = RL.episode(G, RL.parse_lines(p.read_text().splitlines(True)).entries, f,
                       int(rs[0]["t0_epoch_us"]))
        for r in rs:
            if r["role"] != "router" or r["theta_after_info_us"] in ("", None):
                continue
            rc = e["receipts"].get(r["router"])
            if not rc or rc.get("second_us") is None:
                continue
            out.append(((rc["second_us"] - rc["t_us"]) / 1000,
                        float(r["theta_after_info_us"]) / 1000 - delta,
                        float(r["theta_after_info_us"]) / 1000))
    return out


def by_gap(points) -> list[dict]:
    a = np.array([(g, x) for g, x, *_ in points], float).reshape(-1, 2)
    rows = []
    for lo, hi in GAP_BINS:
        m = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if m.any():
            rows.append({"lo": lo, "hi": hi, "n": int(m.sum()), "mean": float(a[m, 1].mean()),
                         "median": float(np.median(a[m, 1]))})
    return rows


# --- F. the receipt clock on a locator advertisement -----------------------------------------

def flooding(G, d: str, frr_text: str, event_us: int) -> dict | None:
    """d's origination, and each other router's receipt, reflood and receiving
    interface for d's new LSP, in ms from the origination; None without an
    origination (locator.episode's rules)."""
    log = RL.parse_lines(frr_text.splitlines(keepends=True))
    ordered = RL.by_time(log.entries)
    own = RL.own_lsp(G, d)
    regen = next((x for x in ordered if x.node == d and x.kind == "regen" and x.f["lsp"] == own
                  and x.t_us >= event_us), None)
    floor = regen.f["seq"] if regen else 0
    orig = next((x for x in ordered if x.node == d and x.kind == "send" and x.f["lsp"] == own
                 and x.t_us >= event_us and x.f["seq"] >= floor), None)
    if orig is None:
        return None
    o, seq = orig.t_us, orig.f["seq"]
    rec, refl, iface = {}, {}, {}
    for v in sorted(G):
        if v == d:
            continue
        r = next((x for x in ordered if x.node == v and x.kind == "rcvd" and x.f["lsp"] == own
                  and x.t_us >= event_us and x.f["seq"] >= seq), None)
        if r is None:
            continue
        rec[v] = (r.t_us - o) / 1000
        iface[v] = r.f["iface"]
        s = next((x for x in ordered if x.node == v and x.kind == "send" and x.f["lsp"] == own
                  and x.t_us >= r.t_us and x.f["seq"] >= r.f["seq"]), None)
        refl[v] = None if s is None else (s.t_us - o) / 1000
    return {"d": d, "receipt": rec, "reflood": refl, "iface": iface}


def clock_tests(G, floods: list[dict]) -> dict:
    """The calibration's receipt-clock tests on locator advertisements: the
    winner test (who is informed next, by sending neighbours; chi-square
    against each form), the deliverer test, lambda in each form (receipts
    over exposure), and the hop and reflood delays."""
    imap = TB.interface_map(G)
    by_deg = defaultdict(lambda: {"won": 0, "node": 0.0, "link": 0.0})
    deliver = Counter()
    steps = n = node = link = 0.0
    hops, reflood = [], []
    used = 0
    for fl in floods:
        rec = fl["receipt"]
        if len(rec) != len(G) - 1:
            continue
        used += 1
        src = {fl["d"]: 0.0, **{v: (fl["reflood"][v] if fl["reflood"][v] is not None else rec[v])
                               for v in rec}}
        for v in rec:
            if fl["reflood"][v] is not None:
                reflood.append(fl["reflood"][v] - rec[v])
            z = imap[v].get(fl["iface"][v])
            if z is not None and z != fl["d"] and fl["reflood"].get(z) is not None:
                hops.append(rec[v] - fl["reflood"][z])
        k, a, b = C.receipt_exposure({"G": G, "source": src, "receipt": rec})
        n, node, link = n + k, node + a, link + b
        for y, r in sorted(rec.items(), key=lambda kv: kv[1]):
            live, frontier = C._frontier(G, src, rec, r, strict=True)
            sender = imap[y].get(fl["iface"][y])
            senders = sorted((src[w], w) for w in G[y] if w in live)
            if len(senders) >= 2 and sender is not None:
                deliver["first" if sender == senders[0][1] else "later"] += 1
            if y not in frontier or len(frontier) < 2:
                continue
            deg = {z: sum(1 for w in G[z] if w in live) for z in frontier}
            m = sum(deg.values())
            steps += 1
            by_deg[deg[y]]["won"] += 1
            for z in frontier:
                by_deg[deg[z]]["node"] += 1 / len(frontier)
                by_deg[deg[z]]["link"] += deg[z] / m
    chi = {}
    for form in C.FORMS:
        o = np.array([v["won"] for v in by_deg.values()], float)
        e = np.array([v[form] for v in by_deg.values()])
        x2 = float(((o - e) ** 2 / e).sum())
        chi[form] = (x2, float(stats.chi2.sf(x2, len(o) - 1)))
    return {"episodes": used, "steps": int(steps), "by_degree": {k: dict(v) for k, v in sorted(by_deg.items())},
            "chi2": chi, "deliverer": dict(deliver),
            "lambda": {"node": C.poisson_rate(n, node), "link": C.poisson_rate(n, link)},
            "hop_median": float(np.median(hops)) if hops else float("nan"),
            "reflood_median": float(np.median(reflood)) if reflood else float("nan")}


def read_floods(G, rows, root: Path) -> list[dict]:
    """Every kept locator episode's flooding, from its router log."""
    log = L.load_log(OUT)
    out = []
    for (d, t), lr in sorted(log.items()):
        if not L.kept(lr):
            continue
        p = root / d / f"{t:03d}.frr"
        if not p.exists():
            continue
        fl = flooding(G, d, p.read_text(), int(lr["event_us"]))
        if fl is not None:
            out.append(fl)
    return out


# --- the report ----------------------------------------------------------------------------

def report(G, rows, par: dict, failure_files: dict[str, Path], gaps=None, clock=None) -> str:
    k, mu = par["kappa_node"], par["mu"]
    lam = mu / k
    rows = kept_rows(rows)
    exc = locator_excess(rows)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Why the network chain over-predicts the locator campaign (descriptive; kappa {k:.4f}, "
              f"mu {mu:.4f}/ms, delta {CV.DELTA_MS} ms)\n")
        print("A. Receipts by hop distance from d, ms: measured (model E[R_v]), measured/model")
        tot_m = tot_x = 0.0
        for h, o in receipts_by_hop(G, rows, k, mu).items():
            print(f"  {h} hop{'s' if h > 1 else ' '}  {o['measured']:5.2f} ({o['model']:5.2f})  "
                  f"{o['measured'] / o['model']:.2f}   n={o['n']}")
            tot_m += o["measured"] * o["n"]
            tot_x += o["model"] * o["n"]
        print(f"  all     measured/model {tot_m / tot_x:.2f}")
        print("\nB. Installation after receipt, less delta, ms (the model: Exp, mean 1/mu = "
              f"{1 / mu:.2f}, cv 1)")
        lines = [("locator campaign", describe(exc))]
        lines += [(name, describe(failure_excess(p))) for name, p in failure_files.items() if p.exists()]
        for name, s in lines:
            print(f"  {name:28s} n={s['n']:5d}  mean {s['mean']:.2f}  sd {s['sd']:.2f}  cv {s['cv']:.2f}  "
                  f"median {s['median']:.2f}  95th {s['q95']:.2f}")
        print(f"  locator excess below zero (installation sooner than delta after receipt): "
              f"{int((exc < 0).sum())} of {len(exc)}")
        print("\nC. Mean time, ms, with each stage replaced by the campaign's own (simulation; "
              "installation drawn from the pooled excess, independently across routers)")
        print(f"  {'':16s}{'model':>8s}{'rec. meas.':>12s}{'inst. meas.':>13s}{'both':>8s}{'measured':>10s}")
        for d, res in attribution(G, rows, k, mu).items():
            for key, label in (("t_all_ms", f"{d} T_all"), ("t_seg_ms", f"{d} T_seg")):
                x = res[key]
                print(f"  {label:16s}{x['model']:8.2f}{x['receipts measured']:12.2f}"
                      f"{x['installation measured']:13.2f}{x['both measured']:8.2f}{x['measured']:10.2f}")
        rf = refit(G, lam, float(exc.mean()))
        print(f"\nD. The network chain with 1/mu = {1 / rf['mu']:.2f} ms (the locator's mean excess), "
              f"lambda {lam:.3f}/ms unchanged (kappa {rf['kappa']:.3f})")
        for d, x in rf["by"].items():
            print(f"  {d}: T_all {x['t_all_ms']:.2f}, T_seg {x['t_seg_ms']:.2f}, path chain {x['path_chain_ms']:.2f}")
        if gaps:
            a = np.array(gaps, float)
            print(f"\nE. After a failure: installation excess against the gap between a router's first and "
                  f"second new LSP ({len(a)} router-episodes)")
            for g in by_gap(gaps):
                hi = "" if g["hi"] == float("inf") else f"{g['hi']:g}"
                print(f"  second {g['lo']:g}-{hi} ms after the first: n={g['n']:4d}  mean {g['mean']:.2f}  "
                      f"median {g['median']:.2f}")
            print(f"  correlation {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.2f}; installation after the second "
                  f"LSP's arrival in {int((a[:, 2] > a[:, 0]).sum())} of {len(a)}")
        if clock:
            lam = clock["lambda"]
            print(f"\nF. The receipt clock on the locator advertisements ({clock['episodes']} kept episodes; "
                  f"each router sends from its reflood)")
            print(f"  {clock['steps']} receipts with two or more frontier routers")
            for k, v in clock["by_degree"].items():
                print(f"    {k} sending neighbour(s): won {v['won']}, node form expects {v['node']:.1f}, "
                      f"link form {v['link']:.1f}")
            for form in C.FORMS:
                x2, pv = clock["chi2"][form]
                print(f"    chi-square against the {form} form {x2:.1f}, p {pv:.2g}")
            dl = clock["deliverer"]
            print(f"  deliverer: the first sending neighbour {dl.get('first', 0)}, a later one {dl.get('later', 0)}")
            print(f"  lambda, node form {lam['node'][0]:.3f}/ms ({lam['node'][1]:.3f}-{lam['node'][2]:.3f}); "
                  f"link form {lam['link'][0]:.3f}/ms ({lam['link'][1]:.3f}-{lam['link'][2]:.3f}); "
                  f"calibration, node form, {par['mu'] / par['kappa_node']:.3f}/ms")
            print(f"  median hop (receipt after the delivering neighbour's reflood) {clock['hop_median']:.3f} ms; "
                  f"median reflood after receipt {clock['reflood_median']:.3f} ms")
    return buf.getvalue()


def main(argv=None) -> int:
    import argparse
    import objective2_two_set as O2
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--captures", type=Path, default=ROOT / "capture" / "hold",
                    help="a failure campaign's captures, for E (default capture/hold)")
    ap.add_argument("--events", default="hold", help="that campaign's events file: outputs/<name>_events.csv")
    ap.add_argument("--locator", type=Path, default=ROOT / "capture" / "locator",
                    help="the locator campaign's captures, for F (default capture/locator)")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    G = T.load_graph()
    _, rows = P.read_csv(OUT / "locator_events.csv")
    gaps = None
    ev = OUT / f"{a.events}_events.csv"
    if a.captures.exists() and ev.exists():
        _, er = P.read_csv(ev)
        gaps = second_lsp_gaps(G, er, a.captures) or None
    clock = None
    if a.locator.exists():
        floods = read_floods(G, rows, a.locator)
        clock = clock_tests(G, floods) if floods else None
    text = report(G, rows, O2.calibrated(),
                  {"failures, calibration": OUT / "calibration_events.csv",
                   "failures, evaluation": OUT / "evaluation_events.csv",
                   f"failures, {a.events} run": ev}, gaps, clock)
    if gaps is None:
        text += f"\n(E skipped: no router logs under {a.captures})\n"
    else:
        text += (f"\n(E from the router logs of the episodes in outputs/{a.events}_events.csv, "
                 f"under {a.captures.name}/)\n")
    if clock is None:
        text += f"(F skipped: no router logs under {a.locator})\n"
    print(text, end="")
    if not a.no_write:
        P.write_text(OUT / "locator_explain.txt", text, comment="#")
        print("\n  written  outputs/locator_explain.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
