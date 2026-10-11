"""
Objective 3, Phase 3 — the measurement campaign.

Steps 23-28. Six failure locations at thirty trials, 180 episodes, randomised
from the project seed.

WHAT AN EPISODE IS (Step 23). Verify the pre-failure state, start the monitors
and probes, fail one link at the link layer, capture until convergence, restore,
verify recovery. Identical every time, and a failed pre-check ABORTS the episode
rather than contaminating it.

ABORTED EPISODES ARE RECORDED, NOT REPLACED (Step 26). Silently re-running an
aborted episode until it succeeds would bias the campaign toward whatever
conditions make the pre-check pass. Every attempt appears in the episode log
with its outcome, and the analysis can then decide what to do about it.

A LAB THAT GOES DOWN HALTS THE RUN (added 2026-09-28). Three consecutive
episodes that end aborted or no-recovery stop the run with exit code 3. The
episodes after them stay unattempted, and --start resumes at the next plan
position once the lab is repaired, so none is replaced and none is run twice.
A resumed run writes outputs/episodes-from-NNN.csv beside the first file.

CLOCK STEPS ARE FLAGGED (added 2026-09-28). The capture timestamps are
CLOCK_REALTIME. Realtime minus monotonic is recorded when the capture starts
and when it ends, and a change of more than 1 ms marks an otherwise completed
episode clock-step, because its timeline then contains a jump.

    python src/campaign.py --dry-run                 plan only, no lab needed
    python src/campaign.py --failure DNVR-KSCY --trials 2    rehearsal
    python src/campaign.py                           the full campaign
    python src/campaign.py --start N                 resume a halted run at position N

Writes capture/<failure>/<trial>.log, .probe, and outputs/episodes.csv
(outputs/episodes-from-NNN.csv for a resumed run).

ROUTER LOGS ARE COPIED PER EPISODE (added 2026-10-11). Each router's FRR log
is marked once the pre-check has passed and copied from the mark before the
link is restored, to capture/<failure>/<trial>.frr. It holds the receipt,
origination and programming events (src/router_log.py); the kernel capture
holds detection and installation. src/episode_events.py joins the two.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import instrument as I
import provenance as P
import repairs as R
import router_log as RL
import testbed as TB
import testbed_verify as TV
import topology as T
from config import rng_for

ROOT = Path(__file__).resolve().parent.parent
CAPTURE = ROOT / "capture"
OUT = ROOT / "outputs"
LAB = TB.LAB_NAME

TRIALS = 30
SETTLE_S = 8.0          # after restore, before the next pre-check
CONVERGE_S = 6.0        # capture window after the failure
PROBE_COUNT = 1200      # at 5 ms, six seconds of probing
HALT_AFTER = 3          # consecutive aborted or no-recovery episodes stop the run
CLOCK_STEP_TOL_MS = 1.0 # realtime-minus-monotonic change that marks a clock step


# --- Step 27 ---------------------------------------------------------------

def episode_plan(trials: int = TRIALS) -> list[tuple[str, int]]:
    """Randomised episode order, drawn from the project seed.

    Thirty consecutive trials of one link would confound systematic drift over
    the campaign with failure location.
    """
    plan = [(f, t) for f in I.SIX for t in range(trials)]
    rng = rng_for("campaign:order")
    return [plan[i] for i in rng.permutation(len(plan))]


# --- Step 25 ---------------------------------------------------------------

def link_interface(G, failure: str) -> tuple[str, str, str]:
    """(node to act on, interface, peer) for the link to fail.

    Containerlab links are veth pairs, so downing one side drops carrier at the
    peer and both endpoints detect a link event. A metric change would be a
    different event reaching the control plane by a different path.
    """
    a, b = failure.split("-")
    j = TB.links(G).index(tuple(sorted((a, b))))
    return a, f"eth{j + 1}", b


def set_link(node: str, iface: str, up: bool) -> None:
    subprocess.run(["docker", "exec", f"clab-{LAB}-{node.lower()}",
                    "ip", "link", "set", iface, "up" if up else "down"],
                   capture_output=True, timeout=20)


# --- Step 24 ---------------------------------------------------------------

def pre_check(G) -> list[str]:
    """The Step 14 comparison and the repair check, run per episode.

    Not once at the start: state drift across 180 episodes is otherwise
    invisible, and an episode begun from a wrong pre-failure state measures
    a transition the model does not describe. The repairs are reinstalled
    first, because the previous episode's administrative down deleted every
    repair that ran through the failed link.
    """
    return R.install(G) + TV.forwarding_matches_model(G) + R.problems(G)


# --- Steps 15, 20, 28 ------------------------------------------------------

MONITOR_SETTLE_S = 1.0


class Monitors:
    """Background `ip monitor` on every node, writing node-tagged lines.

    The raw capture is retained unprocessed so every derived quantity can be
    recomputed from it.
    """

    def __init__(self, G, path: Path):
        self.nodes = sorted(G)
        self.path = path
        self.procs: dict[str, subprocess.Popen] = {}

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("w")
        for v in self.nodes:
            self.procs[v] = subprocess.Popen(
                I.monitor_command(v), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1)
        # docker exec takes about 50 ms to start its command, longer with
        # eleven at once on two cores, and a monitor not yet subscribed misses
        # the first installs of the episode. stderr goes to the log, so a
        # monitor that fails to start leaves unparsed lines, not silence.
        time.sleep(MONITOR_SETTLE_S)
        return self

    def __exit__(self, *exc):
        # Stop ip inside each node first. docker exec does not forward a
        # signal, so terminating the client left ip running in the node,
        # subscribed to every later route event.
        for v in self.procs:
            subprocess.run(["docker", "exec", f"clab-{LAB}-{v.lower()}",
                            "killall", "ip"], capture_output=True)
        for v, p in self.procs.items():
            try:
                out, _ = p.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                out, _ = p.communicate()
            for line in (out or "").splitlines():
                self.fh.write(f"{v}\t{line}\n")
        self.fh.close()


def start_probes(G, failure: str) -> list[subprocess.Popen]:
    rows = [r for r in I.probe_plan(G) if r["failure"] == failure]
    return [subprocess.Popen(
        I.probe_command(r, PROBE_COUNT, I.PROBE_INTERVAL_MS),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for r in rows]


PROBE_WAIT_S = 60


def collect_probes(procs) -> str:
    """Wait for every probe run to exit, then return its output.

    A prober run (src/prober.py) lasts its count times its interval plus
    0.3 s. Terminating the docker client early loses whatever the run has
    not yet delivered, and docker exec does not forward the signal, so the
    prober would keep running inside the node; on a timeout it is stopped
    there. (The runs of 11 October 2026 and earlier were BusyBox traceroute6.)
    """
    out = []
    for p in procs:
        try:
            s, _ = p.communicate(timeout=PROBE_WAIT_S)
        except subprocess.TimeoutExpired:
            p.kill()
            s, _ = p.communicate()
            subprocess.run(["docker", "exec", p.args[2], "killall", "python3"],
                           capture_output=True)
            s = (s or "") + "\n#!probe-timeout\n"
        out.append(s or "")
    return "\n".join(out)


def parse_capture(G, text: str) -> list[dict]:
    """Node-tagged capture back into per-node events."""
    lb = I.loopback_set(G)
    events = []
    for line in text.splitlines():
        if "\t" not in line:
            continue
        node, raw = line.split("\t", 1)
        for ev in I.parse_monitor(raw):
            ev["node"] = node
            ev["included"] = I.include_event(ev, lb)
            events.append(ev)
    return events


# --- The VM's load (added 2026-10-11) -----------------------------------------
# The third pilot ran with the VM about twice as slow as the second (test
# suite 323 s against 144 s, episodes 18 s against 9 s), and its installation
# times spread wider. Each episode records the VM's load so that sessions can
# be compared and a slow one recognised.

def load_average() -> float | str:
    try:
        return float(open("/proc/loadavg").read().split()[0])
    except (OSError, ValueError, IndexError):
        return ""


def cpu_times(text: str | None = None) -> tuple[int, int, int] | None:
    """(total, idle, steal) jiffies from the aggregate cpu line of /proc/stat;
    iowait counts as idle."""
    try:
        if text is None:
            text = open("/proc/stat").read()
        head, *rest = text.splitlines()[0].split()
        f = [int(x) for x in rest]
    except (OSError, ValueError, IndexError):
        return None
    if head != "cpu" or len(f) < 4:
        return None
    f += [0] * (8 - len(f))
    return sum(f[:8]), f[3] + f[4], f[7]


def cpu_shares(a, b) -> tuple[float | str, float | str]:
    """Busy and steal percentages of all CPUs between two cpu_times()."""
    if not a or not b or b[0] <= a[0]:
        return "", ""
    total = b[0] - a[0]
    return (round(100.0 * (total - (b[1] - a[1])) / total, 1),
            round(100.0 * (b[2] - a[2]) / total, 1))


def monitor_modes(events) -> str:
    """How the monitors were scheduled, from each one's first line, e.g.
    "fifo50 x11"; a node whose monitor named nothing counts as "?"."""
    from collections import Counter
    got = {e["node"]: e["monitor"] for e in events if e.get("monitor")}
    nodes = {e["node"] for e in events}
    c = Counter(got.get(v, "?") for v in nodes)
    return ", ".join(f"{m} x{n}" for m, n in sorted(c.items()))


# --- Guards (added 2026-09-28) ---------------------------------------------

def clock_offset() -> float:
    """Realtime minus monotonic, in seconds.

    Constant unless the realtime clock is stepped: NTP slewing moves both
    clocks together. In the boot before 2026-09-28 the host paused the VM
    seven times, and each pause ended with the guest's realtime clock
    stepped forward.
    """
    return time.time() - time.monotonic()


def classify_clock_step(status: str, reason: str, off0: float, off1: float,
                        tol_ms: float = CLOCK_STEP_TOL_MS) -> tuple[str, str, float]:
    """(status, reason, step in ms) from the offsets taken at the start and
    end of an episode's capture.

    The capture timestamps are CLOCK_REALTIME, so a step inside the capture
    puts a jump in the episode's timeline. An episode that otherwise finished
    ok becomes clock-step, which the analysis excludes. A worse status is kept.
    """
    step_ms = round((off1 - off0) * 1000.0, 3)
    if status == "ok" and abs(step_ms) > tol_ms:
        return ("clock-step",
                f"realtime moved {step_ms:+.3f} ms against monotonic", step_ms)
    return status, reason, step_ms


def should_halt(statuses: list[str], n: int = HALT_AFTER) -> bool:
    """True once the last n episodes all ended aborted or no-recovery.

    Aborted episodes are recorded, not replaced (Step 26). Without a halt, a
    lab that has gone down turns every remaining planned episode into an
    abort that can never be run. Halting leaves them unattempted, so the
    campaign resumes at the next plan position once the lab is repaired, and
    no episode is run twice.
    """
    tail = statuses[-n:]
    return len(tail) == n and all(s in ("aborted", "no-recovery") for s in tail)


def episodes_csv(start: int) -> Path:
    """The episode log for a run that begins at plan position `start`. A
    resumed run writes beside the file of the run it continues."""
    return OUT / ("episodes.csv" if start == 1 else f"episodes-from-{start:03d}.csv")


def resume_command(only: str | None, trials: int, position: int) -> str:
    """The command that continues a halted run at `position`."""
    parts = ["python src/campaign.py"]
    if only:
        parts.append(f"--failure {only}")
    if trials != TRIALS:
        parts.append(f"--trials {trials}")
    parts.append(f"--start {position}")
    return " ".join(parts)


# --- Step 23 ---------------------------------------------------------------

def run_episode(G, failure: str, trial: int) -> dict:
    node, iface, peer = link_interface(G, failure)
    log = CAPTURE / failure / f"{trial:03d}.log"
    rec = {"failure": failure, "trial": trial, "node": node, "iface": iface,
           "status": "", "events": 0, "included": 0, "unparsed": 0, "monitor": "",
           "log_lines": 0, "log_problems": "",
           "load1": "", "cpu_busy_pct": "", "cpu_steal_pct": "",
           "duration_s": 0.0, "clock_step_ms": "", "reason": ""}

    problems = pre_check(G)
    if problems:
        rec["status"] = "aborted"
        rec["reason"] = problems[0][:120]
        return rec

    off0 = clock_offset()
    t0 = time.time()
    rec["load1"] = load_average()
    cpu0 = cpu_times()
    marks = RL.marks(G)
    probes = start_probes(G, failure)
    try:
        with Monitors(G, log):
            time.sleep(0.5)
            set_link(node, iface, up=False)
            time.sleep(CONVERGE_S)
    finally:
        try:
            (CAPTURE / failure / f"{trial:03d}.probe").write_text(
                collect_probes(probes))
            got = RL.collect(G, marks, CAPTURE / failure / f"{trial:03d}.frr")
            rec["log_lines"] = got["lines"]
            rec["log_problems"] = "; ".join(got["problems"])[:200]
        finally:
            set_link(node, iface, up=True)

    off1 = clock_offset()
    rec["duration_s"] = round(time.time() - t0, 3)
    rec["cpu_busy_pct"], rec["cpu_steal_pct"] = cpu_shares(cpu0, cpu_times())
    events = parse_capture(G, log.read_text())
    rec["events"] = len(events)
    rec["included"] = sum(1 for e in events if e["included"])
    rec["unparsed"] = sum(1 for e in events if not e["ok"] and not e.get("continuation"))
    rec["monitor"] = monitor_modes(events)
    rec["status"] = "ok"

    time.sleep(SETTLE_S)
    post = pre_check(G)
    if post:
        rec["status"] = "no-recovery"
        rec["reason"] = post[0][:120]
    rec["status"], rec["reason"], rec["clock_step_ms"] = classify_clock_step(
        rec["status"], rec["reason"], off0, off1)
    return rec


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="campaign.py", description="Phase 3 measurement campaign.")
    ap.add_argument("--trials", type=int, default=TRIALS,
                    help=f"trials per failure location (default {TRIALS})")
    ap.add_argument("--failure", metavar="LOCATION",
                    help="run one failure location only, for example DNVR-KSCY")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and the estimated wall time, then stop")
    ap.add_argument("--start", type=int, default=1, metavar="N",
                    help="resume a halted run at position N of the same seeded plan")
    args = ap.parse_args()
    trials, only = args.trials, args.failure
    G = T.load_graph()

    plan = episode_plan(trials)
    if only:
        plan = [(f, t) for f, t in plan if f == only]
        if not plan:
            ap.error(f"unknown failure location {only!r}")
    start = args.start
    if not 1 <= start <= len(plan):
        ap.error(f"--start must be between 1 and {len(plan)}")

    print(f"\n  Phase 3 — measurement campaign, spec {T.spec_hash()[:12]}\n")
    locs = sorted({f for f, _ in plan})
    print(f"    {len(locs)} location{'' if len(locs) == 1 else 's'} x {trials} "
          f"trials = {len(plan)} episodes")
    if start > 1:
        print(f"    resuming at position {start}: {len(plan) - start + 1} episodes left")
    print(f"    order randomised from the project seed")
    print(f"    first eight: " + ", ".join(f"{f}#{t}" for f, t in plan[start - 1:start + 7]))

    if args.dry_run:
        per: dict[str, int] = {}
        for f, _ in plan[start - 1:]:
            per[f] = per.get(f, 0) + 1
        print(f"\n    episodes per location")
        for k, v in sorted(per.items()):
            node, iface, peer = link_interface(G, k)
            print(f"      {k:12}{v:>4}   fail {node}:{iface} (peer {peer})")
        est = (len(plan) - start + 1) * (CONVERGE_S + SETTLE_S + 12) / 60
        print(f"\n    estimated wall time {est:.0f} min\n")
        return 0

    CAPTURE.mkdir(exist_ok=True)
    rows = []
    halted_at = None
    for n, (f, t) in enumerate(plan[start - 1:], start=start):
        rec = run_episode(G, f, t)
        rows.append(rec)
        flag = "" if rec["status"] == "ok" else f"  <- {rec['status']}"
        busy, steal = rec.get("cpu_busy_pct", ""), rec.get("cpu_steal_pct", "")
        load = f"  cpu {busy:.0f}%" if busy != "" else ""
        if steal not in ("", 0.0):
            load += f" (steal {steal:.1f}%)"
        print(f"    [{n:>3}/{len(plan)}] {f:12} #{t:<3} "
              f"{rec['included']:>3} installs  {rec['duration_s']:>5.1f}s{load}{flag}")
        if rec["unparsed"]:
            print(f"          {rec['unparsed']} unparsed monitor lines")
        mon = rec.get("monitor", "")
        if rec["status"] != "aborted" and not (mon.startswith("fifo50 x") and "," not in mon):
            print(f"          monitors scheduled: {mon or 'not recorded'}")
        if rec.get("log_problems"):
            print(f"          router logs: {rec['log_problems']}")
        if should_halt([r["status"] for r in rows]):
            halted_at = n
            break

    csv_path = episodes_csv(start)
    P.write_csv(csv_path, rows)
    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"\n    {ok} of {len(rows)} episodes completed")
    for status in ("aborted", "no-recovery", "clock-step"):
        n = sum(1 for r in rows if r["status"] == status)
        if n:
            print(f"    {n} {status} — recorded, not replaced")
    shown = csv_path.relative_to(ROOT) if csv_path.is_relative_to(ROOT) else csv_path
    print(f"\n  written  {shown}  capture/<failure>/<trial>.log, .probe, .frr\n")
    if halted_at is not None:
        print(f"  HALTED at position {halted_at} of {len(plan)}: {HALT_AFTER} consecutive "
              f"episodes ended aborted or no-recovery.")
        if halted_at < len(plan):
            print(f"  Repair the lab, confirm the pre-check passes, then resume with\n"
                  f"    {resume_command(only, trials, halted_at + 1)}\n")
        else:
            print("  The halt came on the last planned episode, so nothing remains.\n")
        return 3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
