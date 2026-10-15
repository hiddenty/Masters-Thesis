"""
Objective 3 on the testbed: RFC 8333's local convergence delay at the PLR,
emulated, since FRR implements none of it.

The PLR keeps the protected locator on its TI-LFA repair until eta after its
own installation of the new route. A holder runs in the PLR's container at
the monitor's real-time priority and watches `ip -6 monitor route`:

  the old route to the locator is deleted (the link has failed)
      -> ip -6 rule add to <locator> lookup 100 pref 50
         (table 100 holds the repair; pref 50 comes before main at 100)
  zebra installs the new route to the locator
      -> wait eta, then ip -6 rule del pref 50

Its output, one line each: "#!hold sched=<fifo50|nice-20|normal>", then
"#!hold add <us>", "#!hold new <us>", "#!hold del <us>", each the epoch time
in microseconds (CLOCK_REALTIME, the clock the monitors stamp with). The
rule goes in about 100 ms before the new route can arrive (the origination
lag), so the hold is never shorter than eta; the analysis takes the PLR's
switch as the rule's removal.

Only the protected locator is held, the route chain traffic needs at that
PLR. The campaign's --phase hold runs eta at the looping failures with
controls at eta = 0 in the same random order (src/campaign.py).
"""

from __future__ import annotations

import re

import testbed as TB

ETA_MS = 10.77          # removes 99% of the local loop (claude/thesis-framework.md; decided 15 Oct 2026)
HOLD_PREF = 50
REPAIR_TABLE = 100
CONTROLS = 20           # episodes at eta = 0 per failure, in the same session
# failure -> (PLR, the segment's destination): the routers of
# calibrate.plr_and_next_hop and calibrate.walk_for, fixed here so that the
# campaign does not import the analysis (tests/test_hold.py checks them).
TARGETS = {"LOSA-SNVA": ("LOSA", "SNVA"), "DNVR-KSCY": ("DNVR", "KSCY"),
           "IPLS-KSCY": ("KSCY", "CHIN"), "CHIN-IPLS": ("IPLS", "CHIN")}

MARK = "#!hold"
PY_HOLDER = (
    "import ctypes,os,subprocess,sys,time\n"
    "L,eta=sys.argv[1],float(sys.argv[2])/1000\n"
    "m='normal'\n"
    "try:\n"
    " n={'x86_64':144,'aarch64':119}[os.uname().machine]\n"
    " p=ctypes.c_int(50)\n"
    " if ctypes.CDLL(None,use_errno=True).syscall(n,0,1,ctypes.byref(p))==0:m='fifo50'\n"
    "except Exception:pass\n"
    "if m=='normal':\n"
    " try:\n"
    "  os.nice(-20);m='nice-20'\n"
    " except OSError:pass\n"
    "us=lambda:time.time_ns()//1000\n"
    f"say=lambda s:(sys.stdout.write('{MARK} '+s+'\\n'),sys.stdout.flush())\n"
    "ip=subprocess.Popen(['ip','-6','monitor','route'],stdout=subprocess.PIPE,text=True,bufsize=1)\n"
    "say('sched='+m)\n"
    "held=False\n"
    "for line in ip.stdout:\n"
    " t=us();s=line.strip()\n"
    " if not held and s.startswith('Deleted '+L+' '):\n"
    f"  subprocess.run(['ip','-6','rule','add','to',L,'lookup','{REPAIR_TABLE}','pref','{HOLD_PREF}'])\n"
    "  say('add %d'%us());held=True\n"
    " elif held and s.startswith(L+' ') and 'proto isis' in s:\n"
    "  say('new %d'%t);end=t/1e6+eta\n"
    "  while time.time()<end-0.0005:time.sleep(max(end-time.time()-0.0005,0))\n"
    "  while time.time()<end:pass\n"
    f"  subprocess.run(['ip','-6','rule','del','pref','{HOLD_PREF}'])\n"
    "  say('del %d'%us());break\n"
    "ip.kill()\n")


def target(failure: str, G) -> tuple[str, str]:
    """(PLR, protected locator) for a looping failure."""
    plr, dst = TARGETS[failure]
    return plr, TB.locator(TB.node_index(G)[dst])


def holder_command(node: str, prefix: str, eta_ms: float) -> list[str]:
    return ["docker", "exec", "-e", "TZ=UTC", f"clab-{TB.LAB_NAME}-{node.lower()}",
            "python3", "-c", PY_HOLDER, prefix, f"{eta_ms:g}"]


def cleanup_command(node: str) -> list[str]:
    """Remove the hold's rule if it is still there (an episode cut short)."""
    return ["docker", "exec", f"clab-{TB.LAB_NAME}-{node.lower()}",
            "ip", "-6", "rule", "del", "pref", str(HOLD_PREF)]


LINE = re.compile(rf"^{MARK} (?:(?P<k>add|new|del) (?P<us>\d+)|sched=(?P<sched>\S+))\s*$")


def parse(text: str) -> dict:
    """The holder's output -> {"sched", "add", "new", "del"} (epoch us)."""
    out = {"sched": "", "add": None, "new": None, "del": None}
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        if m["sched"]:
            out["sched"] = m["sched"]
        elif out[m["k"]] is None:
            out[m["k"]] = int(m["us"])
    return out


def plan(counts: dict[str, int], controls: int, eta_ms: float, rng) -> list[tuple[str, int, float]]:
    """(failure, trial, eta) for the hold phase in a random order: trials
    0..n-1 at eta, then `controls` trials at 0."""
    items = [(f, t, eta_ms if t < n else 0.0) for f, n in counts.items() for t in range(n + controls)]
    return [items[i] for i in rng.permutation(len(items))]
