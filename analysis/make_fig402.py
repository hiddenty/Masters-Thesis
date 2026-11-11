"""Figure 4.2: convergence after a prefix advertisement (Exp. 3), measured against the model.

Run from the repository root on the VM:

    python analysis/make_fig402.py

It reads study/outputs/locator_events.csv if it exists; otherwise it rebuilds the per-router times from the
captures under study/capture/locator with src/locator.py's own parser and the study's delta. The model values
come from src/locator.py's predictions at the study's rates (study/outputs/calibration_parameters.csv); the
open diamonds use the installation mean measured in Exp. 3 itself (criterion L4). It prints every number it
draws and the values Chapter 4 quotes, so you can check them, and writes figures/f402_locator.png.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import locator as L  # noqa: E402
import topology as T  # noqa: E402

OUTS = ROOT / "study" / "outputs"
CAP = ROOT / "study" / "capture" / "locator"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def rd(path):
    with open(path) as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def num(x):
    return None if x in (None, "", "None") else float(x)


par = {}
for r in rd(OUTS / "calibration_parameters.csv"):
    try:
        par[r["estimate"]] = float(r["value"])
    except ValueError:
        pass
lam, mu, kappa, delta = par["lambda_node"], par["mu"], par["kappa_node"], par["delta"]
G = T.load_graph()

events = OUTS / "locator_events.csv"
if events.exists():
    rows = rd(events)
    for r in rows:
        r["kept"] = str(r["kept"]) == "True"
        r["trial"] = int(r["trial"])
    print(f"read {events} ({len(rows)} rows)")
else:
    if not CAP.exists():
        sys.exit(f"neither {events} nor {CAP} exists: run this from the repository root")
    log = L.load_log(OUTS)
    rows = []
    for (d, t), lr in sorted(log.items()):
        stem = CAP / d / f"{t:03d}"
        if lr.get("status") != "ok" or not stem.with_suffix(".log").exists():
            continue
        frr = stem.with_suffix(".frr")
        e = L.episode(G, d, stem.with_suffix(".log").read_text(), frr.read_text() if frr.exists() else "",
                      int(lr["event_us"]), delta_ms=delta)
        for r in e["rows"]:
            rows.append({"advertiser": d, "trial": t, "kept": L.kept(lr), "t_all_ms": e["t_all_ms"],
                         "t_seg_ms": e["t_seg_ms"], **r})
    print(f"rebuilt {len(rows)} router rows from {CAP} (delta {delta:.2f} ms)")

# the installation mean of Exp. 3 itself, beyond delta (Chapter 4 quotes 1.06 ms)
exc = [num(r["install_after_receipt_ms"]) - delta for r in rows
       if r["kept"] and num(r.get("install_after_receipt_ms")) is not None]
mu_own = 1.0 / np.mean(exc)
pred = L.predictions(G, kappa, mu)
own = L.predictions(G, mu_own / lam, mu_own)
print(f"installation beyond delta in Exp. 3: {np.mean(exc):.2f} ms on average ({len(exc)} installations)")

rng = np.random.default_rng(20261027)        # the seed of src/locator.py's report, in the same order
res = {}
for d in L.TARGETS:
    ep = {}
    for r in rows:
        if r["advertiser"] == d and r["kept"]:
            ep.setdefault(r["trial"], r)
    for key in ("t_all_ms", "t_seg_ms"):
        x = [num(e[key]) for e in ep.values() if num(e[key]) is not None]
        res[d, key] = L.mean_ci(x, rng)

print("\nFigure 4.2, ms from d's origination, installations less delta: measured mean (95%) | model")
for d in L.TARGETS:
    p, q = pred[d], own[d]
    for key, lab in (("t_seg_ms", f"segment {p['segment']}"), ("t_all_ms", "every other router")):
        m, lo, hi = res[d, key]
        line = (f"  {d} {lab:22s} {m:.2f} ({lo:.2f}-{hi:.2f}) | network chain {p[key]:.2f} ({p[key] - m:+.2f}),"
                f" own rate {q[key]:.2f} ({q[key] - m:+.2f})")
        if key == "t_seg_ms":
            line += f", path chain {p['path_chain_ms']:.2f} ({p['path_chain_ms'] - m:+.2f})"
        print(line)
print("Chapter 4 quotes: network chain +0.42, +0.74, +0.83 on the segments and +2.4 to +2.6 over every other\n"
      "router; path chain 0.4 above LOSA->SNVA and about 1.9 above the other two; own rate within 0.10-0.22.")

# ---------------------------------------------------------------- the figure
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True,
    "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
INK, INK2 = "#0b0b0b", "#52514e"
fig, ax = plt.subplots(figsize=(5.8, 3.0))
ticks, labels = [], []
x = 0
for d in L.TARGETS:
    p, q = pred[d], own[d]
    for key in ("t_seg_ms", "t_all_ms"):
        m, lo, hi = res[d, key]
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", color=INK2, ms=5, capsize=2.5, elinewidth=1)
        ax.plot(x + 0.22, p[key], "D", color=INK, ms=5)
        ax.plot(x + 0.22, q[key], "D", mfc="white", mec=INK, ms=5)
        if key == "t_seg_ms":
            ax.plot([x - 0.3, x + 0.3], [p["path_chain_ms"]] * 2, color=INK, ls=(0, (4, 2)), lw=1.4)
        ticks.append(x)
        labels.append(f"segment\n{p['segment'].replace('->', '→')}" if key == "t_seg_ms"
                      else f"every other\nrouter")
        x += 1.3
    x += 0.6
ax.set_xticks(ticks, labels, fontsize=7.5)
for i, d in enumerate(L.TARGETS):
    ax.text((ticks[2 * i] + ticks[2 * i + 1]) / 2, -0.20, f"{d} advertises", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, weight="bold")
ax.set_ylim(0, None)
ax.set_ylabel("Time to the last installation (ms)")
ax.grid(axis="x", visible=False)
ax.legend(handles=[Line2D([], [], marker="o", color=INK2, ls="", label="measured, Exp. 3"),
                   Line2D([], [], color=INK, ls=(0, (4, 2)), lw=1.4, label="path chain"),
                   Line2D([], [], marker="D", color=INK, ls="", label="network chain, failure rates"),
                   Line2D([], [], marker="D", mfc="white", mec=INK, ls="", label="network chain, Exp. 3's own rate")],
          loc="upper center", bbox_to_anchor=(0.5, -0.29), ncol=2)
fig.savefig(FIG / "f402_locator.png")
print(f"\n  written {FIG / 'f402_locator.png'}")
