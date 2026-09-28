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

    python src/campaign.py --dry-run                 plan only, no lab needed
    python src/campaign.py --failure DNVR-KSCY --trials 2    rehearsal
    python src/campaign.py                           the full campaign

Writes capture/<failure>/<trial>.log, .probe, and outputs/episodes.csv.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import instrument as I
import provenance as P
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
    """The Step 14 comparison, run per episode.

    Not once at the start: state drift across 180 episodes is otherwise
    invisible, and an episode begun from a wrong pre-failure state measures
    a transition the model does not describe.
    """
    return TV.forwarding_matches_model(G)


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

    traceroute6 finishes on its own after about 5.6 ms per probe, plus up
    to -w seconds for each unanswered one. Terminating the docker client
    early loses whatever the run has not yet delivered, and docker exec
    does not forward the signal, so traceroute6 would keep running inside
    the node.
    """
    out = []
    for p in procs:
        try:
            s, _ = p.communicate(timeout=PROBE_WAIT_S)
        except subprocess.TimeoutExpired:
            p.kill()
            s, _ = p.communicate()
            subprocess.run(["docker", "exec", p.args[2], "killall", "traceroute6"],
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


# --- Step 23 ---------------------------------------------------------------

def run_episode(G, failure: str, trial: int) -> dict:
    node, iface, peer = link_interface(G, failure)
    log = CAPTURE / failure / f"{trial:03d}.log"
    rec = {"failure": failure, "trial": trial, "node": node, "iface": iface,
           "status": "", "events": 0, "included": 0, "unparsed": 0,
           "duration_s": 0.0, "reason": ""}

    problems = pre_check(G)
    if problems:
        rec["status"] = "aborted"
        rec["reason"] = problems[0][:120]
        return rec

    t0 = time.time()
    probes = start_probes(G, failure)
    try:
        with Monitors(G, log):
            time.sleep(0.5)
            set_link(node, iface, up=False)
            time.sleep(CONVERGE_S)
    finally:
        (CAPTURE / failure / f"{trial:03d}.probe").write_text(
            collect_probes(probes))
        set_link(node, iface, up=True)

    rec["duration_s"] = round(time.time() - t0, 3)
    events = parse_capture(G, log.read_text())
    rec["events"] = len(events)
    rec["included"] = sum(1 for e in events if e["included"])
    rec["unparsed"] = sum(1 for e in events if not e["ok"])
    rec["status"] = "ok"

    time.sleep(SETTLE_S)
    post = pre_check(G)
    if post:
        rec["status"] = "no-recovery"
        rec["reason"] = post[0][:120]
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
    args = ap.parse_args()
    trials, only = args.trials, args.failure
    G = T.load_graph()

    plan = episode_plan(trials)
    if only:
        plan = [(f, t) for f, t in plan if f == only]
        if not plan:
            ap.error(f"unknown failure location {only!r}")

    print(f"\n  Phase 3 — measurement campaign, spec {T.spec_hash()[:12]}\n")
    print(f"    {len(I.SIX)} locations x {trials} trials = "
          f"{len(I.SIX) * trials} episodes")
    print(f"    order randomised from the project seed")
    print(f"    first eight: " + ", ".join(f"{f}#{t}" for f, t in plan[:8]))

    if args.dry_run:
        per: dict[str, int] = {}
        for f, _ in plan:
            per[f] = per.get(f, 0) + 1
        print(f"\n    episodes per location")
        for k, v in sorted(per.items()):
            node, iface, peer = link_interface(G, k)
            print(f"      {k:12}{v:>4}   fail {node}:{iface} (peer {peer})")
        est = len(plan) * (CONVERGE_S + SETTLE_S + 12) / 60
        print(f"\n    estimated wall time {est:.0f} min\n")
        return 0

    CAPTURE.mkdir(exist_ok=True)
    rows = []
    for n, (f, t) in enumerate(plan, start=1):
        rec = run_episode(G, f, t)
        rows.append(rec)
        flag = "" if rec["status"] == "ok" else f"  <- {rec['status']}"
        print(f"    [{n:>3}/{len(plan)}] {f:12} #{t:<3} "
              f"{rec['included']:>3} installs  {rec['duration_s']:>5.1f}s{flag}")
        if rec["unparsed"]:
            print(f"          {rec['unparsed']} unparsed monitor lines")

    P.write_csv(OUT / "episodes.csv", rows)
    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"\n    {ok} of {len(rows)} episodes completed")
    for status in ("aborted", "no-recovery"):
        n = sum(1 for r in rows if r["status"] == status)
        if n:
            print(f"    {n} {status} — recorded, not replaced")
    print(f"\n  written  outputs/episodes.csv  capture/<failure>/<trial>.log\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
