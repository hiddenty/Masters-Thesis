"""Summarise the CPU control runs on DNVR-KSCY.

Each condition's captures sit in <control dir>/<condition>/NNN.log, for
example capture/control-2026-09-28/B-no-tilfa/007.log. For every trial it
measures two things from the install trace:

  first install  t0 to the earliest first-locator install anywhere
  spread         earliest to latest first-locator install across nodes

Per condition it prints the median and range of both, and each node's
median install rank. It reads files only and changes nothing.

    python cpu_control.py capture/control-2026-09-28
"""
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from capture_parse import (failed_subnet, find_t0, first_locator_times,  # noqa: E402
                           fmt_ms, installs, parse_lines)

FAILING_NODE, FAILED_IFACE = "DNVR", "eth6"


def trial(path):
    p = parse_lines(path.read_text().splitlines(keepends=True))
    t0 = find_t0(p.events, FAILING_NODE, FAILED_IFACE)
    subnet = failed_subnet(p.events, t0, FAILING_NODE, FAILED_IFACE)
    first = first_locator_times(installs(p.events, t0.t_us, exclude=[subnet] if subnet else []))
    order = sorted(first, key=first.get)
    return {"first": min(first.values()) - t0.t_us,
            "spread": max(first.values()) - min(first.values()),
            "rank": {node: i + 1 for i, node in enumerate(order)},
            "odd_lines": len(p.unparsed) + len(p.continuations)}


def summary(values):
    return (f"{fmt_ms(statistics.median_low(values)):>8}  "
            f"[{fmt_ms(min(values))}, {fmt_ms(max(values))}]")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    conditions = sorted(d for d in root.iterdir() if d.is_dir() and any(d.glob("*.log")))
    if not conditions:
        sys.exit(f"no condition directories with .log files under {root}")

    results = {}
    for cond in conditions:
        results[cond.name] = [trial(log) for log in sorted(cond.glob("*.log"))]

    print(f"{'condition':<14}{'n':>3}   {'first install, ms':<28}{'spread, ms':<28}odd lines")
    for name, trials in results.items():
        print(f"{name:<14}{len(trials):>3}   "
              f"{summary([t['first'] for t in trials]):<28}"
              f"{summary([t['spread'] for t in trials]):<28}"
              f"{sum(t['odd_lines'] for t in trials)}")

    nodes = sorted({n for trials in results.values() for t in trials for n in t["rank"]})
    print(f"\nmedian install rank per node\n{'node':<6}" + "".join(f"{n:>14}" for n in results))
    for node in nodes:
        cells = []
        for trials in results.values():
            ranks = [t["rank"][node] for t in trials if node in t["rank"]]
            cells.append(f"{statistics.median_low(ranks):>14}" if ranks else f"{'-':>14}")
        print(f"{node:<6}" + "".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
