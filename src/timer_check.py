"""
How late the VM's timers fire, from captures already taken and live.

The stall watch flagged all three DNVR-SNVA gate trials of 12 October 2026
(17:15) at 15.5 to 16.1 ms, close to 1/64 s (15.625 ms), the default timer
tick of Windows. If timers in the VM fire that late, every timed step of an
episode can be late by as much: isisd's 100 ms instability timer behind
gamma, the probers' 5 ms schedule, zebra's batching. The stall watch only
started with that gate, so this module looks for the same lateness in what
the earlier captures already hold, and measures it live under conditions
that can be changed on the host.

1. isisd's instability timer, at both endpoints of the failed link. With
   lsp-sched debugging on, isisd logs each scheduling of its LSP
   regeneration ("Scheduling for execution in N ms due to the instability
   timer", N truncated to whole ms) and each expiry of that timer ("Still
   unstable, postpone LSP L2 refresh", or "LSP L2 refresh timer expired").
   An expiry minus (its scheduling plus N ms) is how late the timer fired;
   up to 1 ms of that is the truncation. Each episode gives two or more.
2. The probers' schedules. A probe is due every interval (5 ms) on the
   monotonic clock and each send is stamped; a gap well over the interval
   is a late wake-up, after which the probes due meanwhile go out back to
   back.
3. Live: the main thread sleeps 1 ms at a time, as the campaign's stall
   watch does, outside any episode, in phases between which the conditions
   on the host can be changed. It reads its prompts from the terminal, so
   it goes last in a pasted block. --quick runs one phase without prompts
   and says whether the timers are precise: no more than LATE_SHARE of the
   sleeps more than LATE_MS late. --conditions runs one phase idle and one
   with a process keeping one vCPU busy, whose scheduler tick then runs:
   VMware's hosted products raise the host's timer rate when a VM needs a
   higher timer interrupt rate than the host's default (VMware,
   "Timekeeping in VMware Virtual Machines"), and a tickless guest that is
   idle asks for little.

On 12 October 2026 (18:48) every live phase was coarse, in front,
minimized, covered and with Firefox open: 1 ms sleeps woke a median 1.2 to
14.3 ms late, with hundreds at 14-17.5 ms. In session 1, isisd's timer
was over 2 ms late or a probe over 5 ms late near the failure in 15 of
positions 1-18, 5 of positions 19-72, and every episode from position 74,
after the four-minute pause at position 73, to 180.

    python src/timer_check.py capture/calibration/* --log outputs/episodes-calibration.csv --csv outputs/calibration_timers.csv
    python src/timer_check.py capture/DNVR-SNVA --each
    python src/timer_check.py --quick
    python src/timer_check.py --conditions
    python src/timer_check.py --live
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import time
from pathlib import Path

import capture_parse as CP
import probes as PR
import provenance as P
import router_log as RL
import topology as T

SCHEDULE = re.compile(r"Scheduling (?:for execution )?in (\d+) ms")
EXPIRY = re.compile(r"Still unstable|refresh timer expired")
NEAR_T0_US = (-200_000, 500_000)    # the part of an episode that the calibration uses
LATE_US = 2_000                     # a gap this much over the interval is a late wake-up
LATE_MS = LATE_US / 1000            # the same for the 1 ms sleeps of the live check and the stall watch
LATE_SHARE = 0.01                   # precise timers: no more than this share of sleeps late
PROBE_LATE_SHARE = 0.02             # an episode whose probers woke late this often ran on coarse timers
TICK_MS = (14.0, 17.5)              # around 1/64 s


def isis_timer_lateness(sched: list[tuple[int, str]]) -> list[int]:
    """How late (us) each expiry of the regeneration timer came after the
    scheduling before it, from one endpoint's lsp-sched lines in time
    order. A scheduling "now" (no delay) is not a timer and is skipped."""
    out, pending = [], None
    for t_us, text in sched:
        m = SCHEDULE.search(text)
        if m:
            pending = (t_us, int(m[1]) * 1000)
        elif EXPIRY.search(text) and pending is not None:
            out.append(t_us - pending[0] - pending[1])
            pending = None
    return out


def send_gaps(runs, t0_us: int) -> list[tuple[int, int, int]]:
    """(gap, interval, the later send's time after t0), all in us, for
    consecutive sends of every icmp6 run."""
    out = []
    for r in runs:
        if r.prober != "icmp6" or r.error or len(r.probes) < 2:
            continue
        iv = int(r.meta.get("interval_us", 0))
        sends = [p[1] // 1000 for p in r.probes]
        out += [(b - a, iv, b - t0_us) for a, b in zip(sends, sends[1:])]
    return out


def episode(G, stem: Path) -> dict:
    """isisd's timer lateness and the probers' gaps for one episode."""
    failure = stem.parent.name
    s, _ = failure.split("-")
    cap = CP.parse_lines(stem.with_suffix(".log").read_text().splitlines(keepends=True))
    t0 = CP.find_t0(cap.events, s, RL.failed_interface(G, failure))
    out = {"failure": failure, "trial": stem.name, "isis_us": [], "gaps": []}
    frr = stem.with_suffix(".frr")
    if frr.exists():
        log = RL.parse_lines(frr.read_text().splitlines(keepends=True))
        x = RL.episode(G, log.entries, failure, t0.t_us)
        for e in sorted(x["endpoints"]):
            out["isis_us"] += isis_timer_lateness(x["endpoints"][e]["sched"])
    probe = stem.with_suffix(".probe")
    if probe.exists():
        out["gaps"] = send_gaps(PR.parse(probe.read_text()), t0.t_us)
    return out


def pct(xs: list, p: float):
    """The p-th quantile by rank (p in 0..1), or None for no values."""
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))]


def late_gaps(gaps, near: bool = False) -> list[int]:
    """How far (us) each gap over the interval plus LATE_US exceeded the
    interval; near: only gaps ending in NEAR_T0_US."""
    lo, hi = NEAR_T0_US
    return [g - iv for g, iv, at in gaps if g > iv + LATE_US and (not near or lo <= at <= hi)]


def fmt(us) -> str:
    return "-" if us is None else f"{us / 1000:.1f}"


def episode_line(e: dict, label: str) -> str:
    lg, near = late_gaps(e["gaps"]), late_gaps(e["gaps"], near=True)
    return (f"  {label:22} isisd late by {' '.join(fmt(x) for x in e['isis_us']) or '-'} ms;"
            f" probe gaps {len(e['gaps'])}, over the interval by 2 ms or more {len(lg)}"
            f" (near the failure {len(near)}), longest excess {fmt(max(lg) if lg else None)} ms")


def classify(e: dict) -> str:
    """One character per episode: "." timers on time, "i" isisd's timer
    over 2 ms late, "p" more than PROBE_LATE_SHARE of probe gaps late,
    "x" both, "?" neither measure available."""
    isis = any(x > LATE_US for x in e["isis_us"])
    probe = bool(e["gaps"]) and len(late_gaps(e["gaps"])) > PROBE_LATE_SHARE * len(e["gaps"])
    if not e["isis_us"] and not e["gaps"]:
        return "?"
    return "x" if isis and probe else "i" if isis else "p" if probe else "."


def csv_row(e: dict) -> dict:
    lg, near = late_gaps(e["gaps"]), late_gaps(e["gaps"], near=True)
    return {"position": e.get("pos") or "", "failure": e["failure"], "trial": e["trial"],
            "isis_late_ms": " ".join(f"{x / 1000:.3f}" for x in e["isis_us"]),
            "isis_late_max_ms": f"{max(e['isis_us']) / 1000:.3f}" if e["isis_us"] else "",
            "probe_gaps": len(e["gaps"]), "probe_gaps_late": len(lg),
            "probe_gaps_late_near": len(near),
            "probe_excess_max_near_ms": f"{max(near) / 1000:.3f}" if near else "",
            "class": classify(e)}


def by_position(rows: list[dict], width: int = 60) -> list[str]:
    """The classes in plan order, `width` positions to a line."""
    pos = {e["pos"]: classify(e) for e in rows if e.get("pos")}
    if not pos:
        return []
    top = max(pos)
    out = ["  by position (. on time, i isisd late, p probers late, x both, ? no measure, "
           "blank not captured):"]
    for a in range(1, top + 1, width):
        out.append(f"    {a:>3}-{min(a + width - 1, top):<3} "
                   + "".join(pos.get(k, " ") for k in range(a, min(a + width, top + 1))))
    return out


def summary(done: list[dict]) -> list[str]:
    isis = [x for e in done for x in e["isis_us"]]
    gaps = [g for e in done for g in e["gaps"]]
    lg, near = late_gaps(gaps), late_gaps(gaps, near=True)
    on_time = sum(1 for g, iv, _ in gaps if abs(g - iv) <= 1_000)
    tick = sum(1 for x in isis if TICK_MS[0] * 1000 <= x <= TICK_MS[1] * 1000)
    out = [f"  isisd's instability timer, late by (ms): n={len(isis)} median {fmt(pct(isis, .5))} "
           f"90th {fmt(pct(isis, .9))} max {fmt(max(isis) if isis else None)}; over 2 ms "
           f"{sum(x > 2_000 for x in isis)}, over 5 ms {sum(x > 5_000 for x in isis)}, "
           f"at {TICK_MS[0]:g}-{TICK_MS[1]:g} ms {tick}"]
    if gaps:
        out.append(f"  probe send gaps: n={len(gaps)}, within 1 ms of the interval "
                   f"{100 * on_time / len(gaps):.1f}%; over it by 2 ms or more {len(lg)} in "
                   f"{sum(1 for e in done if late_gaps(e['gaps']))} episodes, longest excess "
                   f"{fmt(max(lg) if lg else None)} ms")
        out.append(f"    near the failure ({NEAR_T0_US[0] // 1000} to +{NEAR_T0_US[1] // 1000} ms): "
                   f"{len(near)} in {sum(1 for e in done if late_gaps(e['gaps'], near=True))} episodes, "
                   f"longest excess {fmt(max(near) if near else None)} ms")
    return out


def positions(log: Path) -> dict:
    """(failure, trial) -> plan position, from a campaign episode log; a
    resumed run's log (episodes-<phase>-from-NNN.csv) starts at NNN."""
    m = re.search(r"-from-(\d+)\.csv$", log.name)
    first = int(m[1]) if m else 1
    rows = list(csv.DictReader(l for l in open(log) if not l.startswith("#!")))
    return {(r["failure"], int(r["trial"])): first + i for i, r in enumerate(rows)}


def stems_of(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(x.with_suffix("") for x in p.glob("*.log"))
        elif p.with_suffix(".log").exists():
            out.append(p.with_suffix(""))
    return out


def captures(paths: list[str], log: str | None = None, each: bool = False,
             csv_out: str | None = None) -> int:
    G = T.load_graph()
    stems = stems_of(paths)
    if not stems:
        print(f"  no captures under {' '.join(paths)}")
        return 1
    pos = positions(Path(log)) if log else {}
    rows, bad = [], []
    for stem in stems:
        try:
            e = episode(G, stem)
        except Exception as exc:              # one unreadable episode must not hide the rest
            bad.append(f"{stem}: {type(exc).__name__}: {exc}")
            continue
        e["pos"] = pos.get((e["failure"], int(e["trial"])))
        rows.append(e)
    rows.sort(key=lambda e: (e["pos"] is None, e["pos"] or 0, e["failure"], e["trial"]))
    where = Path(paths[0]).parent if len(paths) > 1 else Path(paths[0])
    print(f"timer check, {len(rows)} episodes under {where}"
          + (" (positions from " + Path(log).name + ")" if log else ""))
    print("\n".join(summary(rows)))
    from collections import Counter
    n = Counter(classify(e) for e in rows)
    print(f"  episodes: on time {n['.']}, isisd late {n['i']}, probers late {n['p']}, "
          f"both {n['x']}, no measure {n['?']}")
    print("\n".join(by_position(rows)))
    if csv_out:
        P.write_csv(Path(csv_out), [csv_row(e) for e in rows])
        print(f"  written {csv_out}")
    odd = [e for e in rows if any(x > LATE_US for x in e["isis_us"])
           or any(x > 5_000 for x in late_gaps(e["gaps"], near=True))]
    label = lambda e: (f"{e['pos']:>3} " if e["pos"] else "") + f"{e['failure']} {e['trial']}"
    if each:
        for e in rows:
            print(episode_line(e, label(e)))
    elif odd:
        print(f"  episodes with isisd over 2 ms late, or a probe over 5 ms late near the failure "
              f"({len(odd)}): " + "; ".join(
                  f"{label(e)} isisd {fmt(max(e['isis_us']) if e['isis_us'] else None)}"
                  f" probe {fmt(max(late_gaps(e['gaps'], near=True), default=None))}"
                  for e in odd[:40]) + (" ..." if len(odd) > 40 else ""))
    for b in bad:
        print(f"  ERROR {b}")
    return 0


# --- live ------------------------------------------------------------------

def sleep_lateness(seconds: float, period_s: float = 0.001,
                   clock=time.perf_counter, sleep=time.sleep) -> list[tuple[float, float]]:
    """(seconds since the start, ms late) for each sleep of period_s."""
    out = []
    start = last = clock()
    while last - start < seconds:
        sleep(period_s)
        now = clock()
        out.append((now - start, (now - last - period_s) * 1000.0))
        last = now
    return out


def phase_line(name: str, xs: list[tuple[float, float]], bin_s: float = 5.0) -> str:
    late = [x for _, x in xs]
    bins: dict[int, float] = {}
    last = max(1, round(xs[-1][0] / bin_s)) - 1      # the final sleep ends just past the run
    for t, x in xs:
        k = min(int(t // bin_s), last)
        bins[k] = max(bins.get(k, 0.0), x)
    tick = sum(1 for x in late if TICK_MS[0] <= x <= TICK_MS[1])
    return (f"  {name:10} sleeps {len(late):6}  late by median {pct(late, .5):6.2f}  "
            f"99th {pct(late, .99):6.2f}  max {max(late):6.2f} ms;  over 2 ms {sum(x > 2 for x in late):5}"
            f"  at {TICK_MS[0]:g}-{TICK_MS[1]:g} ms {tick:5};  max per {bin_s:g} s: "
            + " ".join(f"{bins[k]:.1f}" for k in sorted(bins)))


def verdict(xs: list[tuple[float, float]]) -> str:
    late = sum(1 for _, x in xs if x > LATE_MS)
    share = late / len(xs) if xs else 1.0
    word = "PRECISE" if share <= LATE_SHARE else "COARSE"
    return (f"{word}: {100 * share:.1f}% of 1 ms sleeps woke more than {LATE_MS:g} ms late "
            f"(precise means {100 * LATE_SHARE:g}% or fewer)")


def quick(seconds: float = 20.0) -> int:
    xs = sleep_lateness(seconds)
    print(phase_line("now", xs))
    v = verdict(xs)
    print(f"  {v}")
    return 0 if v.startswith("PRECISE") else 1


def conditions(seconds: float = 20.0) -> int:
    """Idle, then with one vCPU kept busy by a spinning process."""
    import subprocess
    print(f"timer check, {seconds:g} s idle, then {seconds:g} s with one vCPU busy")
    idle = sleep_lateness(seconds)
    print(phase_line("idle", idle))
    spin = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    try:
        time.sleep(1.0)
        busy = sleep_lateness(seconds)
    finally:
        spin.kill()
        spin.wait()
    print(phase_line("one busy", busy))
    print(f"  idle: {verdict(idle)}")
    print(f"  one busy: {verdict(busy)}")
    return 0


PHASES = [
    ("in front", "close Firefox in the VM if it is open, leave the VMware window in front, "
                 "and touch neither the VM nor the host", 0.0),
    ("minimized", "press Enter, then minimize the VMware window at once and leave it "
                  "minimized for about 30 s (the measurement starts 5 s after Enter and "
                  "lasts 20 s); then restore it", 5.0),
    ("covered", "press Enter, then put another window of the host fully over the VMware "
                "window (do not minimize it) for about 30 s; then bring VMware back", 5.0),
    ("Firefox", "open Firefox in the VM with any page, leave the VMware window in front, "
                "and touch nothing", 0.0),
]


def flush_input() -> None:
    """Drop anything typed or pasted ahead of a prompt."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


def live(seconds: float = 20.0, ask=input, phases=PHASES) -> int:
    print("\nLive timer check: the main thread sleeps 1 ms at a time and records how late it "
          f"wakes, {seconds:g} s per phase. Each phase waits for Enter.")
    lines = []
    for i, (name, what, settle) in enumerate(phases, 1):
        flush_input()
        try:
            ask(f"\nPhase {i} of {len(phases)} ({name}): {what}.\n  Press Enter to start. ")
        except EOFError:
            pass
        time.sleep(settle)
        line = phase_line(name, sleep_lateness(seconds))
        lines.append(line)
        print(line)
    print("\nall phases:")
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", nargs="*", help="capture/<failure> or capture/<failure>/<trial>")
    ap.add_argument("--log", help="a campaign episode log, to number episodes by plan position")
    ap.add_argument("--each", action="store_true", help="one line per episode")
    ap.add_argument("--csv", help="write one row per episode here")
    ap.add_argument("--live", action="store_true", help="the live test, in phases with prompts")
    ap.add_argument("--quick", action="store_true", help="one live phase, no prompts, and a verdict")
    ap.add_argument("--conditions", action="store_true",
                    help="one live phase idle and one with a vCPU kept busy")
    ap.add_argument("--seconds", type=float, default=20.0, help="length of each live phase")
    args = ap.parse_args(argv)
    if args.live:
        return live(args.seconds)
    if args.quick:
        return quick(args.seconds)
    if args.conditions:
        return conditions(args.seconds)
    if not args.path:
        ap.error("give capture paths, or --live, --quick or --conditions")
    return captures(args.path, args.log, args.each, args.csv)


if __name__ == "__main__":
    sys.exit(main())
