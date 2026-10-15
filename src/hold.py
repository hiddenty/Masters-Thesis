"""
Objective 3 on the testbed: RFC 8333's local convergence delay at the PLR,
emulated, since FRR implements none of it.

The PLR keeps the protected locator on its TI-LFA repair until eta after its
own installation of the new route. A holder runs in the PLR's container at
the monitor's real-time priority and watches `ip -6 monitor route`:

  the old route to the locator is deleted (the link has failed)
      -> ip -6 rule add to <prefix> lookup 100 pref 50 (+ its index)
         (table 100 holds the repair; pref 50 comes before main at 100)
  zebra installs the new route to the locator
      -> wait eta, then ip -6 rule del pref 50 (+ its index)

Its output, one line each: "#!hold sched=<fifo50|nice-20|normal>", then
"#!hold add <us>", "#!hold new <us>", "#!hold del <us>", each the epoch time
in microseconds (CLOCK_REALTIME, the clock the monitors stamp with). The
rule goes in about 100 ms before the new route can arrive (the origination
lag), so the hold is never shorter than eta; the analysis takes the PLR's
switch as the rule's removal.

The first live run (--phase hold, 15 Oct 2026) held only the protected
locator, the route chain traffic needs. The probes go to the destination's
loopback, a separate route, so they measured the loopback's loops, unheld.
From --phase hold2 the holder takes several prefixes and holds each from
its own deletion to eta after its own new route: the locator (index 0, rule
pref 50) and the destination's loopback (index 1, pref 51), so that the
probes see the hold. Output lines carry the index: "#!hold add 0 <us>".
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
    "import ctypes,os,select,subprocess,sys,time\n"
    "P=sys.argv[1].split(',');eta=float(sys.argv[2])/1000\n"
    "show=[p[:-4] if p.endswith('/128') else p for p in P]\n"
    "m='normal'\n"
    "try:\n"
    " n={'x86_64':144,'aarch64':119}[os.uname().machine]\n"
    " c=ctypes.c_int(50)\n"
    " if ctypes.CDLL(None,use_errno=True).syscall(n,0,1,ctypes.byref(c))==0:m='fifo50'\n"
    "except Exception:pass\n"
    "if m=='normal':\n"
    " try:\n"
    "  os.nice(-20);m='nice-20'\n"
    " except OSError:pass\n"
    "us=lambda:time.time_ns()//1000\n"
    f"say=lambda s:(sys.stdout.write('{MARK} '+s+'\\n'),sys.stdout.flush())\n"
    "ip=subprocess.Popen(['ip','-6','monitor','route'],stdout=subprocess.PIPE)\n"
    "say('sched='+m)\n"
    "fd=ip.stdout.fileno();buf=b'';held=set();due={};done=set()\n"
    "while len(done)<len(P):\n"
    " wait=max(min(due.values())-time.time()-0.0005,0) if due else None\n"
    " if select.select([fd],[],[],wait)[0]:\n"
    "  chunk=os.read(fd,65536);t=us()\n"
    "  if not chunk:break\n"
    "  *lines,buf=(buf+chunk).split(b'\\n')\n"
    "  for raw in lines:\n"
    "   s=raw.decode(errors='replace').strip()\n"
    "   for i,L in enumerate(show):\n"
    "    if i not in held and s.startswith('Deleted '+L+' '):\n"
    f"     subprocess.run(['ip','-6','rule','add','to',P[i],'lookup','{REPAIR_TABLE}','pref',str({HOLD_PREF}+i)])\n"
    "     say('add %d %d'%(i,us()));held.add(i)\n"
    "    elif i in held and i not in due and i not in done and s.startswith(L+' ') and 'proto isis' in s:\n"
    "     say('new %d %d'%(i,t));due[i]=t/1e6+eta\n"
    " for i in sorted(due,key=due.get):\n"
    "  if due[i]-time.time()>0.0005:break\n"
    "  while time.time()<due[i]:pass\n"
    f"  subprocess.run(['ip','-6','rule','del','pref',str({HOLD_PREF}+i)])\n"
    "  say('del %d %d'%(i,us()));done.add(i);del due[i]\n"
    "ip.kill()\n")


def target(failure: str, G) -> tuple[str, list[str]]:
    """(PLR, the prefixes it holds) for a looping failure: the destination's
    locator, which chain traffic uses, and its loopback, which the probes
    use (episode_events: "The probes go to the destination's loopback")."""
    plr, dst = TARGETS[failure]
    i = TB.node_index(G)[dst]
    return plr, [TB.locator(i), TB.loopback(i)]


def holder_command(node: str, prefixes, eta_ms: float) -> list[str]:
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    return ["docker", "exec", "-e", "TZ=UTC", f"clab-{TB.LAB_NAME}-{node.lower()}",
            "python3", "-c", PY_HOLDER, ",".join(prefixes), f"{eta_ms:g}"]


def cleanup_commands(node: str, n: int = 2) -> list[list[str]]:
    """Remove the hold's rules if they are still there (an episode cut short)."""
    return [["docker", "exec", f"clab-{TB.LAB_NAME}-{node.lower()}",
             "ip", "-6", "rule", "del", "pref", str(HOLD_PREF + i)] for i in range(n)]


LINE = re.compile(rf"^{MARK} (?:(?P<k>add|new|del) (?:(?P<i>\d+) )?(?P<us>\d+)|sched=(?P<sched>\S+))\s*$")


def parse(text: str) -> dict:
    """The holder's output -> {"sched", "add", "new", "del"} for the first
    prefix (the locator) and "add1", "new1", "del1" for the second (the
    loopback), epoch us. A line without an index (the first live run's
    holder) is the locator's."""
    out = {"sched": "", **{f"{k}{s}": None for s in ("", "1") for k in ("add", "new", "del")}}
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        if m["sched"]:
            out["sched"] = m["sched"]
            continue
        key = m["k"] + ("" if not m["i"] or m["i"] == "0" else m["i"])
        if key in out and out[key] is None:
            out[key] = int(m["us"])
    return out


def plan(counts: dict[str, int], controls: int, eta_ms: float, rng) -> list[tuple[str, int, float]]:
    """(failure, trial, eta) for the hold phase in a random order: trials
    0..n-1 at eta, then `controls` trials at 0."""
    items = [(f, t, eta_ms if t < n else 0.0) for f, n in counts.items() for t in range(n + controls)]
    return [items[i] for i in rng.permutation(len(items))]
