"""Table 4.7 and the data of Figure 4.3, from study/outputs/load_summary.csv.

    python analysis/load/table47_fig43.py

Busiest matrix, 50 ms buffers, 400-byte packets; every value is the mean per
failure over the five failures that move the chain. Table 4.7 is at the load
level where the busiest link after the failure carries 100% of its capacity.
Writes study/outputs/table47.csv and study/outputs/fig43.csv.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "study" / "outputs"
ARMS = [("controls", "0.0", "None"), ("rfc8333", "7.93", "RFC 8333 local delay, 7.93 ms"),
        ("rfc8333", "5000.0", "RFC 8333 local delay, 5,000 ms"), ("chained", "7.93", "Chained delays, 7.93 ms"),
        ("sr", "7.93", "SR micro-loop avoidance, 7.93 ms"), ("sr", "1500.0", "SR micro-loop avoidance, 1,500 ms"),
        ("sr", "5000.0", "SR micro-loop avoidance, 5,000 ms"), ("proposed", "7.93", "Proposed algorithm, 7.93 ms")]
FAILURES = ["LOSA-SNVA", "DNVR-KSCY", "IPLS-KSCY", "CHIN-IPLS", "DNVR-SNVA"]
MX, BUF, SIZE = "busiest", "50.0", "400"

rows = list(csv.DictReader(l for l in open(OUT / "load_summary.csv") if not l.startswith("#")))
idx = {(r["failure"], r["arm"], r["timer_ms"], r["matrix"], r["level"], r["buffer_ms"], r["size_B"]): r for r in rows}


def mean(col, arm, timer, level):
    return sum(float(idx[(f, arm, timer, MX, level, BUF, SIZE)][col]) for f in FAILURES) / len(FAILURES)


base = mean("header_B_mean", "controls", "0.0", "100")
with open(OUT / "table47.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["algorithm", "stream_lost_in_loops_packets", "background_lost_in_loops_MB",
                "header_bytes_added_MB", "share_encapsulated_pct", "background_lost_to_congestion_MB",
                "peak_queue_ms"])
    for arm, timer, label in ARMS:
        w.writerow([label,
                    "%.2f" % mean("st_lost_loop_pk_mean", arm, timer, "100"),
                    "%.2f" % (mean("bg_lost_loop_B_mean", arm, timer, "100") / 1e6),
                    "%.2f" % ((mean("header_B_mean", arm, timer, "100") - base) / 1e6),
                    "%.1f" % (100 * mean("encap_share_net_mean", arm, timer, "100")),
                    "%.2f" % (mean("bg_cong_excess_B_mean", arm, timer, "100") / 1e6),
                    "%.1f" % mean("peak_queue_ms_mean", arm, timer, "100")])

with open(OUT / "fig43.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["load_pct"] + [label for _, _, label in ARMS])
    for level in ["50", "80", "90", "95", "100", "105"]:
        w.writerow([level] + ["%.2f" % (mean("bg_cong_excess_B_mean", a, t, level) / 1e6) for a, t, _ in ARMS])

for name in ("table47.csv", "fig43.csv"):
    print(f"\n{name}")
    print(open(OUT / name).read())
