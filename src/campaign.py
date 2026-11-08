"""
Objective 3, Phase 3 — the measurement campaign.

Steps 23-28. Six failure locations at thirty trials, 180 episodes, randomised
from the project seed.

WHAT AN EPISODE IS (Step 23). Verify the pre-failure state, start the monitors
and probes, fail one link at the link layer, capture until convergence, restore,
verify recovery. Identical every time, and a failed pre-check ABORTS the episode
rather than contaminating it. Since 12 October 2026 every monitor, then every
prober, must report that it is running before the link is touched (a monitor
missed the failure on a loaded VM); one that does not within 20 s aborts the
episode. The probers then run for PRE_FAILURE_S before the failure, and each
episode records a CPU benchmark taken just before it (bench_ms).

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
    python src/campaign.py --phase calibration       Objective 1's calibration trials
    python src/campaign.py --phase evaluation --counts DNVR-KSCY=34,...
                                                     its held-out trials, sized in step 9
    python src/campaign.py --phase calibration --start N --until M
                                                     positions N to M only (a session)
    python src/campaign.py --phase hold --counts LOSA-SNVA=60,DNVR-KSCY=30,...
                                                     Objective 3's live run: RFC 8333's delay
                                                     at the PLR (src/hold.py), with --controls
                                                     episodes per failure at eta = 0
    python src/campaign.py --phase hold2r --counts LOSA-SNVA=20,... --controls 10 --bench-max 13.5
                                                     the second hold run again (work plan D4,
                                                     27 October 2026), on a VM no slower than
                                                     --bench-max
    python src/campaign.py --phase locator --counts SNVA=30,KSCY=30,CHIN=30 --bench-max 13.5
    python src/campaign.py --phase compare --failure DNVR-KSCY --bench-max 13.5
    python src/campaign.py --phase compare --failure LOSA-SNVA,IPLS-KSCY,CHIN-IPLS --bench-max 13.5
                                                     campaign 7 (Exp. 6, protocol Section 8.1):
                                                     SR avoidance, the proposed algorithm,
                                                     RFC 8333 and controls in one seeded order
                                                     (src/srpaths.py); two sessions
                                                     Chapter 4's locator campaign (work plan D1):
                                                     router d advertises a new /48 on its
                                                     loopback (src/locator.py), no link fails

Writes capture/<failure>/<trial>.log, .probe, and outputs/episodes.csv
(outputs/episodes-from-NNN.csv for a resumed run).

OBJECTIVE 1'S PHASES (trial protocol, agreed 2026-10-11). --phase calibration
runs 60 trials at each failure that affects the chain and 30 at each control
(instrument.O1); --phase evaluation runs the counts step 9 sizes from the
calibration and is run only after the predictions are recorded. Each phase
has its own seed stream, writes under capture/<phase>/, keeps its episode log
in outputs/episodes-<phase>.csv (rewritten after every episode) and starts by
writing a session header to outputs/session-<phase>-<time>.txt. Each episode
carries flags, recorded and not replaced: a monitor not at SCHED_FIFO 50, CPU
busy above 50% or steal above 5%, router-log problems, a probe run that timed
out, unparsed monitor lines; since 12 October 2026 also a CPU benchmark over
1.5 times the session's (slow), more than 1% of the stall watch's 1 ms
sleeps over 2 ms late (timer: the host was delivering the VM's timers on its
15.6 ms tick) and one wait over 20 ms (stall). Three timer-flagged episodes
in a row halt the session, as three aborted ones do.

A SLOW VM IS NOT USED (added 2026-10-27). --bench-max MS stops a session
before its first episode when the CPU benchmark exceeds MS: the second hold
run (benchmark 15.49 ms against 11.13 ms for the first) took its rule out
4.6-8.3 ms past eta in every held episode, so none ran to time.

ROUTER LOGS ARE COPIED PER EPISODE (added 2026-10-11). Each router's FRR log
is marked once the pre-check has passed and copied from the mark before the
link is restored, to capture/<failure>/<trial>.frr. It holds the receipt,
origination and programming events (src/router_log.py); the kernel capture
holds detection and installation. src/episode_events.py joins the two.
"""

from __future__ import annotations

import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

import hold as H
import instrument as I
import locator as L
import paths
import provenance as P
import repairs as R
import router_log as RL
import srpaths as S
import testbed as TB
import testbed_verify as TV
import timer_check as TC
import topology as T
from config import rng_for

ROOT = Path(__file__).resolve().parent.parent
CAPTURE = paths.CAPTURE       # study/capture under THESIS_DATA=study, else the pilot's
OUT = paths.OUT
LAB = TB.LAB_NAME

TRIALS = 30
PHASES = ("calibration", "evaluation", "hold", "hold2", "hold2r", "wrap", "locator", "compare")
HOLD_PHASES = ("hold", "hold2", "hold2r", "wrap")
CAL_TRIALS = {f: (30 if f in I.O1_CONTROLS else 60) for f in I.O1}
BUSY_MAX_PCT = 50.0     # per-episode flags (trial protocol)
STEAL_MAX_PCT = 5.0
SLOW_FACTOR = 1.5       # flag an episode whose CPU benchmark is this much slower than the session's
STALL_MAX_MS = 20.0     # flag an episode in which an ordinary process once waited longer than this
                        # (5 ms until 12 October 2026, when every gate trial reached 15.5-16.1 ms)
SETTLE_S = 8.0          # after restore, before the next pre-check
CONVERGE_S = 6.0        # capture window after the failure
PROBE_COUNT = 1200      # at 5 ms, six seconds of probing
HALT_AFTER = 3          # consecutive aborted, no-recovery or timer-flagged episodes stop the run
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


def phase_plan(phase: str, counts: dict[str, int]) -> list[tuple[str, int]]:
    """Objective 1's episodes for one phase, `counts` trials per failure, in
    an order drawn from that phase's own seed stream."""
    plan = [(f, t) for f in I.O1 if f in counts for t in range(counts[f])]
    rng = rng_for(order_stream(phase))
    return [plan[i] for i in rng.permutation(len(plan))]


def order_stream(phase: str) -> str:
    """The seed stream a phase's order is drawn from. The main study draws
    its own orders (study:campaign:<phase>:order), so that its calibration
    does not repeat the pilot's sequence. Campaign 7 (--phase compare)
    draws from study:campaign:7:order, as protocol Section 8.1 fixes."""
    if phase == "compare":
        return f"{paths.STREAM_PREFIX}{S.ORDER_STREAM}"
    return f"{paths.STREAM_PREFIX}campaign:{phase}:order"


def parse_counts(text: str) -> dict[str, int]:
    """"DNVR-KSCY=34,CHIN-IPLS=89" -> {failure: trials}, failures from O1."""
    out = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        f, _, n = part.partition("=")
        if f not in I.O1:
            raise ValueError(f"{f!r} is not one of Objective 1's failures: {', '.join(I.O1)}")
        if not n.isdigit() or int(n) < 1:
            raise ValueError(f"{part!r}: the count must be a positive whole number")
        out[f] = int(n)
    if not out:
        raise ValueError("no counts given")
    return out


def episode_flags(rec: dict, probe_text: str, nodes: int, bench_base: float | None = None) -> str:
    """The trial protocol's per-episode flags, ';'-separated; none for an
    aborted episode, whose status says why. "slow" when the episode's CPU
    benchmark took more than SLOW_FACTOR times the session's; "timer" when
    more than TC.LATE_SHARE of the stall watch's 1 ms sleeps woke over
    TC.LATE_MS late; "stall" when one wait passed STALL_MAX_MS."""
    if rec["status"] == "aborted":
        return ""
    out = []
    bench = rec.get("bench_ms", "")
    if bench_base and bench != "" and bench > SLOW_FACTOR * bench_base:
        out.append("slow")
    sleeps, late = rec.get("stall_sleeps", ""), rec.get("stalls_over_2ms", "")
    if sleeps and late != "" and late > TC.LATE_SHARE * sleeps:
        out.append("timer")
    stall = rec.get("stall_ms", "")
    if stall != "" and stall > STALL_MAX_MS:
        out.append("stall")
    if rec.get("monitor", "") != f"fifo50 x{nodes}":
        out.append("monitor")
    busy, steal = rec.get("cpu_busy_pct", ""), rec.get("cpu_steal_pct", "")
    if busy != "" and busy > BUSY_MAX_PCT:
        out.append("cpu")
    if steal != "" and steal > STEAL_MAX_PCT:
        out.append("steal")
    if rec.get("log_problems"):
        out.append("router-log")
    if "#!probe-timeout" in probe_text:
        out.append("probe-timeout")
    if rec.get("unparsed"):
        out.append("unparsed")
    return ";".join(out)


class StallWatch:
    """A thread that sleeps 1 ms at a time through the episode and records
    the longest it waited beyond that: how long an ordinary process, such
    as a routing daemon, can be kept off the CPU, whether by the VM's own
    load or by its host. In the rehearsals of 12 October 2026 a probe at
    the peer endpoint could not be sent 9 ms before the failing endpoint's
    monitor stamped the failure, so the monitor, at real-time priority,
    had waited at least that long; a CPU benchmark taken before the
    failure had not shown it.

    It also counts its sleeps and those that woke more than 2 ms late. In
    the gate of 12 October 2026 (17:15) 462 to 469 per episode did, against
    a few in a VM whose timers fire on time: the host was delivering the
    VM's timers on its 15.6 ms tick (src/timer_check.py). That share, not
    the longest wait, is what marks an episode whose timing cannot be used."""

    def __init__(self, period_s: float = 0.001, clock=time.perf_counter, sleep=time.sleep):
        self.period = period_s
        self.clock, self.sleep = clock, sleep
        self.max_late_ms = 0.0
        self.over_2ms = 0
        self.sleeps = 0
        self._stop = threading.Event()

    def _run(self):
        last = self.clock()
        while not self._stop.is_set():
            self.sleep(self.period)
            now = self.clock()
            late = (now - last - self.period) * 1000
            self.max_late_ms = max(self.max_late_ms, late)
            self.over_2ms += late > TC.LATE_MS
            self.sleeps += 1
            last = now

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=1)
        return False


def cpu_bench_ms(reps: int = 5, n: int = 200_000) -> float:
    """Median time, in ms, of a fixed CPU-bound loop in this process: a
    measure of the CPU the VM is getting from its host. Steal time has
    read 0 in every episode so far, so the guest may not see contention
    from the host at all."""
    import statistics
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        x = 0
        for i in range(n):
            x += i * i
        out.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(out), 2)


def session_header(phase: str, counts: dict[str, int], plan_len: int, argv: list[str],
                   bench_ms: float | None = None) -> Path:
    """What the trial protocol asks each session to record, before its first
    episode: the command, the plan, the build and the VM."""
    import os
    import platform
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    meta = P.stamp()
    mem = next((l.split(":", 1)[1].strip() for l in
                Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal")),
               "unknown") if Path("/proc/meminfo").exists() else "unknown"
    lines = [f"# Objective 1 campaign session, {phase}, started {stamp}",
             f"command: {' '.join(argv)}",
             f"plan: {plan_len} episodes; " + ", ".join(f"{f} {n}" for f, n in counts.items()),
             f"data: {paths.name()}",
             f"seed stream: {order_stream(phase)}",
             f"spec_sha256: {T.spec_hash()}",
             f"code_commit: {meta.get('code_commit')}  dirty: {meta.get('code_dirty')}",
             f"kernel: {platform.release()}  cpus: {os.cpu_count()}  memory: {mem}",
             f"load average at start: {load_average()}",
             f"cpu benchmark at start: {bench_ms} ms (episodes over {SLOW_FACTOR} times this are flagged slow)"]
    versions = OUT / "testbed_versions.txt"
    if not versions.exists():
        versions = paths.PILOT_OUT / "testbed_versions.txt"
    if versions.exists():
        lines += ["", "testbed_versions.txt:", versions.read_text().rstrip()]
    path = OUT / f"session-{phase}-{stamp}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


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

MONITOR_SETTLE_S = 1.0      # after every monitor has printed its first line
MONITOR_READY_S = 20.0      # an episode aborts if a monitor or prober is not up by then
PROBE_READY_S = 20.0
PRE_FAILURE_S = 1.0         # probing before the failure, once every prober is up


def first_line(proc, deadline: float) -> str:
    """The first line a child prints, read byte by byte from its pipe so
    that communicate() later returns everything after it; "" if no whole
    line arrives before `deadline` (time.monotonic())."""
    fd = proc.stdout.fileno()
    buf = b""
    while not buf.endswith(b"\n"):
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            break
        b = os.read(fd, 1)
        if not b:
            break
        buf += b
    return buf.decode(errors="replace") if buf.endswith(b"\n") else ""


class Monitors:
    """Background `ip monitor` on every node, writing node-tagged lines.

    The raw capture is retained unprocessed so every derived quantity can be
    recomputed from it.
    """

    def __init__(self, G, path: Path):
        self.nodes = sorted(G)
        self.path = path
        self.procs: dict[str, subprocess.Popen] = {}
        self.first: dict[str, str] = {}
        self.not_ready: list[str] = []

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("w")
        for v in self.nodes:
            self.procs[v] = subprocess.Popen(
                I.monitor_command(v), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1)
        # Each monitor names its scheduling on its first line, just before it
        # becomes `ip monitor`. A fixed one-second wait was not enough on a
        # loaded VM: in the DNVR-SNVA rehearsal of 12 October 2026 DNVR's
        # monitor missed the failure. So every monitor must print that line
        # first; whoever has not by MONITOR_READY_S is named in not_ready,
        # and the episode aborts before the link is touched.
        deadline = time.monotonic() + MONITOR_READY_S
        self.first = {v: first_line(p, deadline) for v, p in self.procs.items()}
        self.not_ready = sorted(v for v, line in self.first.items()
                                if not line.startswith(I.MONITOR_MARK))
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
            for line in (self.first.get(v, "") + (out or "")).splitlines():
                self.fh.write(f"{v}\t{line}\n")
        self.fh.close()


def start_probes(G, failure: str) -> list[subprocess.Popen]:
    rows = [r for r in I.probe_plan(G) if r["failure"] == failure]
    return [subprocess.Popen(
        I.probe_command(r, PROBE_COUNT, I.PROBE_INTERVAL_MS),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for r in rows]


def probes_not_ready(procs, deadline: float) -> list[str]:
    """Wait for each prober's header line (src/prober.py prints it once its
    socket is open, and an error line instead if it cannot open one); keep
    it on the process for collect_probes, and return the containers whose
    prober printed nothing by `deadline`."""
    late = []
    for p in procs:
        p.first_line = first_line(p, deadline)
        if not p.first_line:
            late.append(p.args[2])
    return late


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
        out.append(getattr(p, "first_line", "") + (s or ""))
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


def timer_halt(rows: list[dict], n: int = HALT_AFTER) -> bool:
    """True once the last n episodes were all flagged "timer". The VM's
    timers then fire on the host's tick and every later episode would be
    flagged too; halting keeps those plan positions for a session that
    passes the timer check (src/timer_check.py --quick)."""
    tail = rows[-n:]
    return len(tail) == n and all("timer" in r.get("flags", "").split(";") for r in tail)


def episodes_csv(start: int, phase: str | None = None) -> Path:
    """The episode log for a run that begins at plan position `start`. A
    resumed run writes beside the file of the run it continues."""
    base = "episodes" if phase is None else f"episodes-{phase}"
    return OUT / (f"{base}.csv" if start == 1 else f"{base}-from-{start:03d}.csv")


def resume_command(only: str | None, trials: int, position: int,
                   phase: str | None = None, counts: str | None = None,
                   eta_ms: float | None = None, controls: int | None = None,
                   bench_max: float | None = None) -> str:
    """The command that continues a halted run at `position`."""
    parts = ["python src/campaign.py"]
    if phase:
        parts.append(f"--phase {phase}")
    if counts:
        parts.append(f"--counts {counts}")
    if phase in HOLD_PHASES:
        parts.append(f"--eta {eta_ms:g} --controls {controls}")
    if phase == "compare":
        parts.append(f"--eta {eta_ms:g}")
    if only:
        parts.append(f"--failure {only}")
    if trials != TRIALS and not phase:
        parts.append(f"--trials {trials}")
    if bench_max is not None:
        parts.append(f"--bench-max {bench_max:g}")
    parts.append(f"--start {position}")
    return " ".join(parts)


def bench_too_slow(bench_ms: float, bench_max: float | None) -> bool:
    """True when a session's CPU benchmark is over its limit (--bench-max)."""
    return bench_max is not None and bench_ms > bench_max


# --- Step 23 ---------------------------------------------------------------

def run_episode(G, failure: str, trial: int, root: Path | None = None,
                bench_base: float | None = None, eta_ms: float | None = None,
                wrap: bool = False, sr: bool = False, arm: str | None = None) -> dict:
    root = root or CAPTURE
    node, iface, peer = link_interface(G, failure)
    log = root / failure / f"{trial:03d}.log"
    rec = {"failure": failure, "trial": trial, **({"arm": arm} if arm else {}),
           "node": node, "iface": iface,
           "status": "", "events": 0, "included": 0, "unparsed": 0, "monitor": "",
           "log_lines": 0, "log_problems": "",
           "load1": "", "cpu_busy_pct": "", "cpu_steal_pct": "",
           "duration_s": 0.0, "clock_step_ms": "", "reason": "", "bench_ms": "",
           "stall_ms": "", "stalls_over_2ms": "", "stall_sleeps": "", "flags": "",
           "eta_ms": "" if eta_ms is None else eta_ms, "hold_node": "", "hold_sched": "",
           "hold_add_us": "", "hold_new_us": "", "hold_del_us": "",
           "hold_add1_us": "", "hold_new1_us": "", "hold_del1_us": ""}
    if wrap or arm:
        rec.update({"wrap_node": "", "wrap_sched": "",
                    **{f"wrap_{k}{i}_us": "" for i in ("", "1") for k in ("new", "wrap", "del")}})
    if sr or arm:
        # campaign 7 writes every arm's row with the same columns
        rec.update({"sr_nodes": "", "sr_sched": "", "sr_paths": "", "sr_complete": ""})
    holding = bool(eta_ms) and not sr
    holder = wrapper = None
    helpers: list[tuple[str, subprocess.Popen]] = []
    sr_scheds: dict[str, str] = {}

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
    probes, probe_text = [], ""
    try:
        # Monitors first, then probers, each confirmed running before the
        # link fails; an instrument that is not up aborts the episode.
        with Monitors(G, log) as mon:
            late = getattr(mon, "not_ready", [])
            if late:
                rec["status"] = "aborted"
                rec["reason"] = f"monitor not up within {MONITOR_READY_S:.0f} s: {', '.join(late)}"
            else:
                if holding:
                    # RFC 8333's delay at the PLR (src/hold.py), confirmed
                    # running before the link fails, as the monitors are
                    rec["hold_node"], prefixes = H.target(failure, G)
                    holder = subprocess.Popen(
                        H.holder_command(rec["hold_node"], prefixes, eta_ms),
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    rec["hold_sched"] = H.parse(first_line(
                        holder, time.monotonic() + MONITOR_READY_S))["sched"]
                    if not rec["hold_sched"]:
                        rec["status"] = "aborted"
                        rec["reason"] = f"holder not up within {MONITOR_READY_S:.0f} s at {rec['hold_node']}"
                if holding and wrap and rec["status"] != "aborted":
                    # the wrap at the remote pair's upstream router (src/hold.py),
                    # its copy of the old route in place before the link fails
                    w = H.wrap_target(failure, G)
                    rec["wrap_node"] = w["node"]
                    wrapper = subprocess.Popen(
                        H.wrapper_command(w, eta_ms),
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    rec["wrap_sched"] = H.parse_wrap(first_line(
                        wrapper, time.monotonic() + MONITOR_READY_S))["sched"]
                    if not rec["wrap_sched"]:
                        rec["status"] = "aborted"
                        rec["reason"] = f"wrapper not up within {MONITOR_READY_S:.0f} s at {w['node']}"
                if sr and eta_ms and rec["status"] != "aborted":
                    # SR avoidance (src/srpaths.py): a helper at every router whose
                    # route to the segment's destination changes, the PLR included,
                    # each confirmed running before the link fails
                    targets = S.targets(failure, G)
                    rec["sr_nodes"] = " ".join(f"{t['node']}:{len(t['sids'])}" for t in targets)
                    rec["sr_paths"] = 2 * len(targets)
                    for t in targets:
                        proc = subprocess.Popen(
                            S.helper_command(t, eta_ms),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                        helpers.append((t["node"], proc))
                        sr_scheds[t["node"]] = H.parse_wrap(first_line(
                            proc, time.monotonic() + MONITOR_READY_S))["sched"]
                        if not sr_scheds[t["node"]]:
                            rec["status"] = "aborted"
                            rec["reason"] = f"SR helper not up within {MONITOR_READY_S:.0f} s at {t['node']}"
                            break
                    rec["sr_sched"] = S.sched_summary(list(sr_scheds.values()))
            if rec["status"] != "aborted":
                probes = start_probes(G, failure)
                late = probes_not_ready(probes, time.monotonic() + PROBE_READY_S)
                if late:
                    rec["status"] = "aborted"
                    rec["reason"] = f"prober not up within {PROBE_READY_S:.0f} s: {', '.join(late)}"[:120]
                else:
                    rec["bench_ms"] = cpu_bench_ms()
                    with StallWatch() as watch:
                        time.sleep(PRE_FAILURE_S)
                        set_link(node, iface, up=False)
                        time.sleep(CONVERGE_S)
                    rec["stall_ms"] = round(watch.max_late_ms, 2)
                    rec["stalls_over_2ms"] = watch.over_2ms
                    rec["stall_sleeps"] = watch.sleeps
    finally:
        try:
            if probes:
                probe_text = collect_probes(probes)
                (root / failure / f"{trial:03d}.probe").write_text(probe_text)
            got = RL.collect(G, marks, root / failure / f"{trial:03d}.frr")
            rec["log_lines"] = got["lines"]
            rec["log_problems"] = "; ".join(got["problems"])[:200]
        finally:
            if holder is not None:
                for cmd in H.cleanup_commands(rec["hold_node"]):
                    subprocess.run(cmd, capture_output=True, timeout=20)
                try:
                    out, _ = holder.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    holder.kill()
                    out, _ = holder.communicate()
                text = f"{H.MARK} sched={rec['hold_sched']}\n" + (out or "")
                (root / failure / f"{trial:03d}.hold").write_text(text)
                got = H.parse(text)
                rec.update({f"hold_{k}_us": got[k] or "" for k in ("add", "new", "del", "add1", "new1", "del1")})
            if wrapper is not None:
                for cmd in H.wrap_cleanup_commands(rec["wrap_node"]):
                    subprocess.run(cmd, capture_output=True, timeout=20)
                try:
                    out, _ = wrapper.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    wrapper.kill()
                    out, _ = wrapper.communicate()
                text = f"{H.MARK} sched={rec['wrap_sched']}\n" + (out or "")
                (root / failure / f"{trial:03d}.wrap").write_text(text)
                got = H.parse_wrap(text)
                rec.update({f"wrap_{k}_us": got[k] or "" for k in ("new", "wrap", "del", "new1", "wrap1", "del1")})
            if helpers:
                texts = []
                for name, proc in helpers:
                    for cmd in S.cleanup_commands(name):
                        subprocess.run(cmd, capture_output=True, timeout=20)
                    try:
                        out, _ = proc.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        out, _ = proc.communicate()
                    texts += [f"{name} {line}" for line in (out or "").splitlines()]
                head = [f"{name} {H.MARK} sched={sr_scheds.get(name) or 'none'}" for name, _ in helpers]
                text = "\n".join(head + texts) + "\n"
                (root / failure / f"{trial:03d}.sr").write_text(text)
                rec["sr_complete"] = S.complete(S.parse(text))
            set_link(node, iface, up=True)
    if rec["status"] == "aborted":
        return rec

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
    rec["flags"] = episode_flags(rec, probe_text, G.number_of_nodes(), bench_base)
    return rec


# --- Chapter 4's locator campaign (added 2026-10-27) -------------------------

def installed_by(G, text: str, d: str, pfx: str) -> list[str]:
    """The routers other than d whose capture shows the prefix installed in
    the main table."""
    import ipaddress
    import capture_parse as CP
    want = ipaddress.IPv6Network(pfx)
    return sorted({ev.node for ev in CP.parse_lines(text.splitlines(keepends=True)).events
                   if ev.node != d and not ev.deleted and ev.prefix == want and ev.table == "main"})


def run_locator_episode(G, d: str, trial: int, root: Path | None = None,
                        bench_base: float | None = None) -> dict:
    """One advertisement: the same instruments as a failure episode (pre-check,
    monitors confirmed running, router logs from a mark, the stall watch and
    the CPU benchmark), with d's new address on its loopback as the event in
    place of a link failure. The router logs are copied before the address is
    removed; the episode then waits until no router routes the prefix, so the
    next episode's LSP is not the withdrawal's."""
    root = root or CAPTURE / "locator"
    i = TB.node_index(G)[d]
    pfx = L.prefix(i)
    log = root / d / f"{trial:03d}.log"
    rec = {"router": d, "trial": trial, "prefix": pfx, "status": "", "events": 0,
           "included": 0, "unparsed": 0, "monitor": "", "log_lines": 0, "log_problems": "",
           "load1": "", "cpu_busy_pct": "", "cpu_steal_pct": "", "duration_s": 0.0,
           "clock_step_ms": "", "reason": "", "bench_ms": "", "stall_ms": "",
           "stalls_over_2ms": "", "stall_sleeps": "", "flags": "", "event_us": "",
           "missing": "", "withdrawn_s": ""}

    problems = pre_check(G)
    left = L.holders(G, d, i)
    if left:
        problems.append(f"{', '.join(left)} already route {pfx}")
    if problems:
        rec["status"] = "aborted"
        rec["reason"] = problems[0][:120]
        return rec

    off0 = clock_offset()
    t0 = time.time()
    rec["load1"] = load_average()
    cpu0 = cpu_times()
    marks = RL.marks(G)
    tried = False
    try:
        with Monitors(G, log) as mon:
            late = getattr(mon, "not_ready", [])
            if late:
                rec["status"] = "aborted"
                rec["reason"] = f"monitor not up within {MONITOR_READY_S:.0f} s: {', '.join(late)}"
            else:
                rec["bench_ms"] = cpu_bench_ms()
                with StallWatch() as watch:
                    time.sleep(PRE_FAILURE_S)
                    rec["event_us"] = int(time.time() * 1e6)
                    tried = True
                    r = subprocess.run(L.advertise_command(d, i, add=True),
                                       capture_output=True, text=True, timeout=20)
                    if r.returncode != 0:
                        rec["status"] = "aborted"
                        rec["reason"] = f"vtysh at {d}: {(r.stderr or r.stdout).strip()}"[:120]
                    time.sleep(L.CAPTURE_S)
                rec["stall_ms"] = round(watch.max_late_ms, 2)
                rec["stalls_over_2ms"] = watch.over_2ms
                rec["stall_sleeps"] = watch.sleeps
    finally:
        try:
            got = RL.collect(G, marks, root / d / f"{trial:03d}.frr")
            rec["log_lines"] = got["lines"]
            rec["log_problems"] = "; ".join(got["problems"])[:200]
        finally:
            if tried:
                subprocess.run(L.advertise_command(d, i, add=False),
                               capture_output=True, timeout=20)
                left, rec["withdrawn_s"] = L.wait_withdrawn(G, d, i)
    if rec["status"] == "aborted":
        return rec

    off1 = clock_offset()
    rec["duration_s"] = round(time.time() - t0, 3)
    rec["cpu_busy_pct"], rec["cpu_steal_pct"] = cpu_shares(cpu0, cpu_times())
    text = log.read_text()
    events = parse_capture(G, text)
    got = installed_by(G, text, d, pfx)
    rec["events"] = len(events)
    rec["included"] = len(got)
    rec["missing"] = " ".join(v for v in sorted(G) if v != d and v not in got)
    rec["unparsed"] = sum(1 for e in events if not e["ok"] and not e.get("continuation"))
    rec["monitor"] = monitor_modes(events)
    rec["status"] = "ok"

    if left:
        rec["status"] = "no-recovery"
        rec["reason"] = f"{', '.join(left)} still route {pfx} {L.WITHDRAW_S:.0f} s after its withdrawal"[:120]
    else:
        time.sleep(L.SETTLE_S)
        post = pre_check(G)
        if post:
            rec["status"] = "no-recovery"
            rec["reason"] = post[0][:120]
    rec["status"], rec["reason"], rec["clock_step_ms"] = classify_clock_step(
        rec["status"], rec["reason"], off0, off1)
    rec["flags"] = episode_flags(rec, "", G.number_of_nodes(), bench_base)
    return rec


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="campaign.py", description="Phase 3 measurement campaign.")
    ap.add_argument("--trials", type=int, default=TRIALS,
                    help=f"trials per failure location (default {TRIALS})")
    ap.add_argument("--failure", metavar="LOCATION",
                    help="run one failure location only, for example DNVR-KSCY; "
                         "--phase compare takes a comma-separated list")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and the estimated wall time, then stop")
    ap.add_argument("--start", type=int, default=1, metavar="N",
                    help="resume a halted run at position N of the same seeded plan")
    ap.add_argument("--until", type=int, metavar="M",
                    help="stop after plan position M (one session of a longer phase)")
    ap.add_argument("--phase", choices=PHASES,
                    help="Objective 1's calibration or evaluation trials (trial protocol)")
    ap.add_argument("--counts", metavar="F=N,...",
                    help="evaluation (or hold) trials per failure")
    ap.add_argument("--eta", type=float, default=None, metavar="MS",
                    help=f"--phase hold: the PLR's delay after its installation (default {H.ETA_MS}; "
                         f"{S.ETA_MS} for --phase compare)")
    ap.add_argument("--controls", type=int, default=H.CONTROLS, metavar="N",
                    help=f"--phase hold: episodes per failure at eta = 0 (default {H.CONTROLS})")
    ap.add_argument("--bench-max", type=float, metavar="MS",
                    help="stop before the first episode if the session's CPU benchmark is over MS")
    args = ap.parse_args()
    trials, only, phase = args.trials, args.failure, args.phase
    if args.eta is None:
        args.eta = S.ETA_MS if phase == "compare" else H.ETA_MS
    only_set = set(only.split(",")) if only else set()
    if len(only_set) > 1 and phase != "compare":
        ap.error("--failure takes a list only with --phase compare")
    if phase is not None and paths.is_pilot(OUT):
        ap.error("outputs/ and capture/ hold the pilot's campaigns, which are closed. "
                 "Set THESIS_DATA=study (for example in .venv/bin/activate) so that the "
                 "main study writes to study/outputs and study/capture.")
    G = T.load_graph()

    root = CAPTURE if phase is None else CAPTURE / phase
    eta_of = {}
    if phase in ("evaluation", *HOLD_PHASES):
        if not args.counts:
            ap.error(f"--phase {phase} needs --counts")
        try:
            counts = parse_counts(args.counts)
        except ValueError as exc:
            ap.error(str(exc))
        if phase in HOLD_PHASES:
            if set(counts) - set(H.TARGETS):
                ap.error("--phase hold runs only at the looping failures: " + ", ".join(H.TARGETS))
            if phase == "wrap" and set(counts) - set(H.WRAPS):
                ap.error("--phase wrap runs only where a remote pair loops: " + ", ".join(H.WRAPS))
            if args.eta <= 0 or args.controls < 0:
                ap.error("--eta must be positive and --controls at least 0")
    elif phase == "compare":
        if args.counts:
            ap.error("--phase compare's design is fixed in src/srpaths.py (protocol Section 8.1)")
        if args.eta <= 0:
            ap.error("--eta must be positive")
        counts = {f: sum(a.values()) for f, a in S.DESIGN.items()}
    elif phase == "locator":
        if not args.counts:
            ap.error("--phase locator needs --counts, for example "
                     + ",".join(f"{d}={n}" for d, n in L.COUNTS.items()))
        try:
            counts = L.parse_counts(args.counts)
        except ValueError as exc:
            ap.error(str(exc))
    elif phase == "calibration":
        if args.counts:
            ap.error("the calibration counts are the trial protocol's; --counts is for evaluation")
        counts = dict(CAL_TRIALS)
    else:
        counts = None
    if phase == "locator":
        plan = L.plan(counts, rng_for(order_stream(phase)))
    elif phase is None and only in I.O1 and only not in I.SIX:
        # a rehearsal at one of Objective 1's failures that Selection B lacks
        # (DNVR-SNVA), outside both phases
        plan = [(only, t) for t in range(trials)]
    else:
        plan = episode_plan(trials) if phase is None else phase_plan(phase, counts)
    if phase in HOLD_PHASES:
        items = H.plan(counts, args.controls, args.eta, rng_for(order_stream(phase)))
        plan = [(f, t) for f, t, _ in items]
        eta_of = {(f, t): e for f, t, e in items}
    arm_of = {}
    if phase == "compare":
        items = S.plan(rng_for(order_stream(phase)))
        plan = [(f, t) for f, t, _ in items]
        arm_of = {(f, t): a for f, t, a in items}
    if only:
        plan = [(f, t) for f, t in plan if f in only_set]
        if not plan:
            ap.error(f"unknown failure location {only!r}" if phase != "locator"
                     else f"{only!r} is not in this locator plan")
    start = args.start
    if not 1 <= start <= len(plan):
        ap.error(f"--start must be between 1 and {len(plan)}")
    until = args.until or len(plan)
    if not start <= until <= len(plan):
        ap.error(f"--until must be between {start} and {len(plan)}")

    print(f"\n  Phase 3 — measurement campaign, spec {T.spec_hash()[:12]}\n")
    print(f"    data: {paths.name()}")
    locs = sorted({f for f, _ in plan})
    if phase is None:
        print(f"    {len(locs)} location{'' if len(locs) == 1 else 's'} x {trials} "
              f"trials = {len(plan)} episodes")
    else:
        print(f"    Objective 1, {phase}: {len(plan)} episodes ("
              + ", ".join(f"{f} {n}" for f, n in counts.items() if not only or f in only_set) + ")")
        if phase == "compare":
            print(f"    arms mixed, every timer {args.eta:g} ms: "
                  + "; ".join(f"{f} " + ", ".join(f"{a} {n}" for a, n in S.DESIGN[f].items())
                              for f in S.DESIGN if not only or f in only_set))
        if phase in HOLD_PHASES:
            print(f"    delay {args.eta:g} ms at the PLR"
                  + (f", and the wrap for {args.eta:g} ms at the remote pair's upstream router"
                     if phase == "wrap" else "")
                  + f"; plus {args.controls} episodes per failure at 0")
    if until < len(plan):
        print(f"    this session stops after position {until}")
    if start > 1:
        print(f"    resuming at position {start}: {len(plan) - start + 1} episodes left")
    print(f"    order randomised from the project seed")
    print(f"    first eight: " + ", ".join(f"{f}#{t}" for f, t in plan[start - 1:start + 7]))

    if args.dry_run:
        per: dict[str, int] = {}
        for f, _ in plan[start - 1:until]:
            per[f] = per.get(f, 0) + 1
        print(f"\n    episodes per location")
        for k, v in sorted(per.items()):
            if phase == "compare":
                node, iface, peer = link_interface(G, k)
                arms = {}
                for f, t in plan[start - 1:until]:
                    if f == k:
                        arms[arm_of[(f, t)]] = arms.get(arm_of[(f, t)], 0) + 1
                print(f"      {k:12}{v:>4}   fail {node}:{iface} (peer {peer})   "
                      + ", ".join(f"{a} {arms[a]}" for a in S.ARMS if a in arms))
                continue
            if phase == "locator":
                print(f"      {k:12}{v:>4}   advertise {L.prefix(TB.node_index(G)[k])} on its loopback")
                continue
            node, iface, peer = link_interface(G, k)
            print(f"      {k:12}{v:>4}   fail {node}:{iface} (peer {peer})")
        est = (until - start + 1) * (CONVERGE_S + SETTLE_S + 12) / 60
        print(f"\n    estimated wall time {est:.0f} min\n")
        return 0

    root.mkdir(parents=True, exist_ok=True)
    bench_base = cpu_bench_ms()
    print(f"    cpu benchmark {bench_base} ms; an episode over {SLOW_FACTOR} times that is flagged slow")
    if bench_too_slow(bench_base, args.bench_max):
        print(f"\n  NOT STARTED: the benchmark is over --bench-max {args.bench_max:g} ms, so this VM is too\n"
              f"  slow for the session. Close other programs on the host, or restart the VM, check\n"
              f"  src/timer_check.py --quick, and run the same command again.\n")
        return 4
    if phase is not None:
        header = session_header(phase, counts, len(plan), sys.argv, bench_base)
        print(f"    session header {header.relative_to(ROOT) if header.is_relative_to(ROOT) else header}")
    csv_path = episodes_csv(start, phase)
    rows = []
    halted_at, why = None, ""
    for n, (f, t) in enumerate(plan[start - 1:until], start=start):
        held = {"eta_ms": eta_of[(f, t)]} if phase in HOLD_PHASES else {}
        if phase == "wrap":
            held["wrap"] = True
        if phase == "compare":
            held = S.arm_kwargs(arm_of[(f, t)], args.eta)
        if phase == "locator":
            rec = run_locator_episode(G, f, t, root, bench_base)
        else:
            rec = run_episode(G, f, t, root, bench_base, **held)
        rows.append(rec)
        if phase is not None:
            P.write_csv(csv_path, rows)         # a crash keeps what was done
        flag = "" if rec["status"] == "ok" else f"  <- {rec['status']}"
        busy, steal = rec.get("cpu_busy_pct", ""), rec.get("cpu_steal_pct", "")
        load = f"  cpu {busy:.0f}%" if busy != "" else ""
        if steal not in ("", 0.0):
            load += f" (steal {steal:.1f}%)"
        if rec.get("stall_ms", "") != "":
            load += f"  stall {rec['stall_ms']:.1f} ms"
            if rec.get("stall_sleeps"):
                load += f", {100 * rec['stalls_over_2ms'] / rec['stall_sleeps']:.1f}% late"
        arm = (f" eta {eta_of[(f, t)]:g}" if phase in HOLD_PHASES
               else f" {arm_of[(f, t)]:8}" if phase == "compare" else "")
        print(f"    [{n:>3}/{len(plan)}] {f:12} #{t:<3}{arm} "
              f"{rec['included']:>3} installs  {rec['duration_s']:>5.1f}s{load}{flag}")
        if rec["unparsed"]:
            print(f"          {rec['unparsed']} unparsed monitor lines")
        if rec.get("missing"):
            print(f"          no installation captured at {rec['missing']}")
        mon = rec.get("monitor", "")
        if rec["status"] != "aborted" and not (mon.startswith("fifo50 x") and "," not in mon):
            print(f"          monitors scheduled: {mon or 'not recorded'}")
        if rec.get("log_problems"):
            print(f"          router logs: {rec['log_problems']}")
        if rec.get("flags"):
            print(f"          flagged: {rec['flags']}")
        if rec.get("sr_paths") and rec["status"] != "aborted" and rec.get("sr_complete") != rec["sr_paths"]:
            print(f"          SR helpers: {rec.get('sr_complete') or 0} of {rec['sr_paths']} temporary paths "
                  f"in and out ({rec['sr_nodes']})")
        if should_halt([r["status"] for r in rows]):
            halted_at, why = n, "ended aborted or no-recovery"
            break
        if timer_halt(rows):
            halted_at, why = n, "were flagged timer: the VM's timers fire late"
            break

    P.write_csv(csv_path, rows)
    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"\n    {ok} of {len(rows)} episodes completed")
    for status in ("aborted", "no-recovery", "clock-step"):
        n = sum(1 for r in rows if r["status"] == status)
        if n:
            print(f"    {n} {status} — recorded, not replaced")
    flagged = sum(1 for r in rows if r.get("flags"))
    if flagged:
        print(f"    {flagged} flagged — recorded, not replaced")
    shown = csv_path.relative_to(ROOT) if csv_path.is_relative_to(ROOT) else csv_path
    where = "capture" if phase is None else f"capture/{phase}"
    if phase == "locator":
        print(f"\n  written  {shown}  {where}/<router>/<trial>.log, .frr\n")
    else:
        print(f"\n  written  {shown}  {where}/<failure>/<trial>.log, .probe, .frr"
              + (", .hold" if phase in (*HOLD_PHASES, "compare") else "")
              + (", .wrap" if phase in ("wrap", "compare") else "")
              + (", .sr" if phase == "compare" else "") + "\n")
    if halted_at is not None:
        print(f"  HALTED at position {halted_at} of {len(plan)}: {HALT_AFTER} consecutive "
              f"episodes {why}.")
        if halted_at < len(plan):
            print(f"  Repair the lab or the VM's timers, confirm the pre-check and "
                  f"src/timer_check.py --quick pass, then resume with\n"
                  f"    {resume_command(only, trials, halted_at + 1, phase, args.counts, args.eta, args.controls, args.bench_max)}\n")
        else:
            print("  The halt came on the last planned episode, so nothing remains.\n")
        return 3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
