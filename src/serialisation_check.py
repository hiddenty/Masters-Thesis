"""
Objective 3, Step 29 — the kernel serialisation floor.

Eleven containers share one kernel. FIB installations that would be concurrent
on separate hardware may serialise here, and if they do, the shell-parallelism
discriminant R looks sequential regardless of what the control plane does. That
would make F2 untestable without any sign in the data.

The check injects route installs at several nodes at once, by a path
independent of IS-IS, and measures the observed spread. Whatever spread remains
is the floor below which R cannot discriminate, and it must be quoted alongside
every R value thereafter.

ISSUING SIMULTANEOUSLY IS THE HARD PART. `docker exec` costs tens to hundreds of
milliseconds, which would swamp the effect and measure Docker rather than the
kernel. Instead a small script is placed in each container in advance, spins
until a shared absolute wall-clock instant, and only then issues the install.
Since the containers share the kernel clock, that synchronises them to well
under a millisecond.

    python src/serialisation_check.py [--nodes 6] [--reps 20]

Writes outputs/serialisation_floor.csv.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import provenance as P
import testbed as TB
import topology as T

OUT = Path(__file__).resolve().parent.parent / "outputs"
LAB = TB.LAB_NAME

TRIGGER = r"""#!/bin/sh
# Spin until an absolute epoch, then install a route. Placed in advance so that
# docker exec latency is paid before the trigger, not during it.
target="$1"; prefix="$2"
while [ "$(date +%s.%N)" \< "$target" ]; do :; done
ip -6 route replace "$prefix" dev lo 2>/dev/null
date +%s.%N
"""


def _docker(node: str, *args: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "exec", f"clab-{LAB}-{node.lower()}", *args],
                          capture_output=True, text=True, **kw)


def prepare(nodes: list[str]) -> None:
    for v in nodes:
        _docker(v, "sh", "-c",
                f"cat > /tmp/trig.sh <<'EOF'\n{TRIGGER}EOF\nchmod +x /tmp/trig.sh")


def one_round(nodes: list[str], rep: int, lead: float = 2.0) -> list[float]:
    """Fire at a common instant; return each node's post-install timestamp."""
    target = time.time() + lead
    procs = []
    for i, v in enumerate(nodes):
        prefix = f"fc00:dddd:{rep}:{i}::/64"
        procs.append(subprocess.Popen(
            ["docker", "exec", f"clab-{LAB}-{v.lower()}",
             "/tmp/trig.sh", f"{target:.6f}", prefix],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True))
    out = []
    for p in procs:
        try:
            s, _ = p.communicate(timeout=lead + 15)
            t = float(s.strip().splitlines()[-1])
            out.append(t - target)
        except Exception:
            pass
    return out


def cleanup(nodes: list[str], reps: int) -> None:
    for i, v in enumerate(nodes):
        for rep in range(reps):
            _docker(v, "ip", "-6", "route", "del",
                    f"fc00:dddd:{rep}:{i}::/64", "dev", "lo")


def main() -> int:
    G = T.load_graph()
    n = int(sys.argv[sys.argv.index("--nodes") + 1]) if "--nodes" in sys.argv else 6
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 20
    nodes = sorted(G)[:n]

    print(f"\n  Step 29 — kernel serialisation floor\n")
    print(f"    firing {n} nodes simultaneously, {reps} repetitions")
    print(f"    nodes: {', '.join(nodes)}\n")

    prepare(nodes)
    spreads, rows = [], []
    for rep in range(reps):
        offs = one_round(nodes, rep)
        if len(offs) < 2:
            continue
        spread = max(offs) - min(offs)
        spreads.append(spread)
        rows.append({"rep": rep, "n_nodes": len(offs),
                     "spread_ms": round(spread * 1000, 4),
                     "min_offset_ms": round(min(offs) * 1000, 4),
                     "max_offset_ms": round(max(offs) * 1000, 4)})
        print(f"    rep {rep:>3}  {len(offs)} nodes  "
              f"spread {spread * 1000:>8.3f} ms")

    cleanup(nodes, reps)

    if not spreads:
        print("\n  No usable rounds. Is the lab running?\n")
        return 1

    spreads.sort()
    med = spreads[len(spreads) // 2]
    p90 = spreads[int(0.9 * (len(spreads) - 1))]
    print(f"\n    median spread   {med * 1000:.3f} ms")
    print(f"    90th percentile {p90 * 1000:.3f} ms")
    print(f"    maximum         {max(spreads) * 1000:.3f} ms")

    print(f"\n  Reading\n")
    print(f"    This spread is the FLOOR. Installs issued at the same instant")
    print(f"    are observed {med * 1000:.3f} ms apart, so within-shell spread")
    print(f"    below that cannot be distinguished from the artefact.")
    print(f"\n    R = within-shell spread / between-shell gap. If the measured")
    print(f"    between-shell gap is comparable to this floor, R is not")
    print(f"    measurable and F2 must be reported as untestable rather than")
    print(f"    as evidence for sequential installs.")

    P.write_csv(OUT / "serialisation_floor.csv", rows)
    print(f"\n  written  outputs/serialisation_floor.csv\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
