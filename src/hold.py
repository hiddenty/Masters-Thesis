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

The remote pair (--phase wrap, Objective 3's second part). At DNVR-KSCY the
upstream router of the remote pair, SNVA, must leave its old next hop
(DNVR) when it installs but reach LOSA only eta later; for those eta it
wraps the destination's traffic towards HSTN's decapsulation SID
(race.wrap), a path the failure does not change. A wrapper runs in SNVA's
container beside the PLR's holder:

  before the failure, for each prefix: a copy of SNVA's current route
      (via DNVR) in table 101, and ip -6 rule add to <prefix> lookup 101
      pref 52 (+ its index), so nothing changes until SNVA installs
  zebra installs SNVA's new route (via LOSA, proto isis, main table)
      -> ip -6 route replace <prefix> table 101 encap seg6 mode encap
         segs <HSTN's decapsulation SID> dev <SNVA's link to LOSA>
  eta after that new route
      -> ip -6 rule del pref 52 (+ its index), and the copy is removed

Its output: "#!hold sched=...", then "#!hold new <i> <us>" (SNVA's new
route seen), "#!hold wrap <i> <us>" (the wrap in place: SNVA has left
DNVR) and "#!hold del <i> <us>" (the rule out: SNVA now reaches LOSA).
Because the copy keeps SNVA on its old route until the wrap is in, the
time the wrap command takes delays SNVA's leaving DNVR, not its reaching
LOSA; the analysis takes both from the stamps.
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

# failure -> (u, u's old next hop, u's new next hop, the wrap's node) for the
# remote pair's upstream router u: race.pairs, calibrate.walk_for and
# race.wrap, fixed here (tests/test_hold.py checks them).
WRAPS = {"DNVR-KSCY": ("SNVA", "DNVR", "LOSA", "HSTN")}
WRAP_PREF = 52
WRAP_TABLE = 101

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


PY_WRAPPER = (
    "import ctypes,os,select,subprocess,sys,time\n"
    "P=sys.argv[1].split(',');eta=float(sys.argv[2])/1000\n"
    "copy=sys.argv[3].split();wrap=sys.argv[4].split();wdev=sys.argv[5]\n"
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
    "for i,p in enumerate(P):\n"
    f" while subprocess.run(['ip','-6','rule','del','pref',str({WRAP_PREF}+i)],stderr=subprocess.DEVNULL).returncode==0:pass\n"
    f" subprocess.run(['ip','-6','route','replace',p,'table','{WRAP_TABLE}']+copy,check=True)\n"
    f" subprocess.run(['ip','-6','rule','add','to',p,'lookup','{WRAP_TABLE}','pref',str({WRAP_PREF}+i)],check=True)\n"
    "ip=subprocess.Popen(['ip','-6','monitor','route'],stdout=subprocess.PIPE)\n"
    "say('sched='+m)\n"
    "fd=ip.stdout.fileno();buf=b'';on=set();due={};done=set()\n"
    "while len(done)<len(P):\n"
    " wait=max(min(due.values())-time.time()-0.0005,0) if due else None\n"
    " if select.select([fd],[],[],wait)[0]:\n"
    "  chunk=os.read(fd,65536);t=us()\n"
    "  if not chunk:break\n"
    "  *lines,buf=(buf+chunk).split(b'\\n')\n"
    "  for raw in lines:\n"
    "   s=raw.decode(errors='replace').strip()\n"
    "   for i,L in enumerate(show):\n"
    "    if i not in on and s.startswith(L+' ') and 'proto isis' in s and ' table ' not in s and ('dev '+wdev+' ') in s+' ':\n"
    "     say('new %d %d'%(i,t))\n"
    f"     subprocess.run(['ip','-6','route','replace',P[i],'table','{WRAP_TABLE}']+wrap)\n"
    "     say('wrap %d %d'%(i,us()));on.add(i);due[i]=t/1e6+eta\n"
    " for i in sorted(due,key=due.get):\n"
    "  if due[i]-time.time()>0.0005:break\n"
    "  while time.time()<due[i]:pass\n"
    f"  subprocess.run(['ip','-6','rule','del','pref',str({WRAP_PREF}+i)])\n"
    "  say('del %d %d'%(i,us()));done.add(i);del due[i]\n"
    f"  subprocess.run(['ip','-6','route','del',P[i],'table','{WRAP_TABLE}'])\n"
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


def wrap_target(failure: str, G) -> dict:
    """The wrapper's router, prefixes (the same two the PLR holds), the copy
    of its old route, the wrap, and the interface its new route uses."""
    import repairs as R
    u, old, new, via = WRAPS[failure]
    idx = TB.node_index(G)
    _, prefixes = target(failure, G)
    return {"node": u, "prefixes": prefixes,
            "copy": f"via {R.peer_address(G, u, old)} dev {R.interface_to(G, u, old)} onlink",
            "wrap": f"encap seg6 mode encap segs {R.decap_sid(idx[via])} dev {R.interface_to(G, u, new)}",
            "dev": R.interface_to(G, u, new)}


def wrapper_command(w: dict, eta_ms: float) -> list[str]:
    return ["docker", "exec", "-e", "TZ=UTC", f"clab-{TB.LAB_NAME}-{w['node'].lower()}",
            "python3", "-c", PY_WRAPPER, ",".join(w["prefixes"]), f"{eta_ms:g}",
            w["copy"], w["wrap"], w["dev"]]


def wrap_cleanup_commands(node: str, n: int = 2) -> list[list[str]]:
    """Remove the wrapper's rules and table if an episode was cut short."""
    c = f"clab-{TB.LAB_NAME}-{node.lower()}"
    return ([["docker", "exec", c, "ip", "-6", "rule", "del", "pref", str(WRAP_PREF + i)] for i in range(n)]
            + [["docker", "exec", c, "ip", "-6", "route", "flush", "table", str(WRAP_TABLE)]])


def cleanup_commands(node: str, n: int = 2) -> list[list[str]]:
    """Remove the hold's rules if they are still there (an episode cut short)."""
    return [["docker", "exec", f"clab-{TB.LAB_NAME}-{node.lower()}",
             "ip", "-6", "rule", "del", "pref", str(HOLD_PREF + i)] for i in range(n)]


LINE = re.compile(rf"^{MARK} (?:(?P<k>add|new|del|wrap) (?:(?P<i>\d+) )?(?P<us>\d+)|sched=(?P<sched>\S+))\s*$")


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


def parse_wrap(text: str) -> dict:
    """The wrapper's output -> {"sched", "new", "wrap", "del", "new1",
    "wrap1", "del1"}, epoch us."""
    out = {"sched": "", **{f"{k}{s}": None for s in ("", "1") for k in ("new", "wrap", "del")}}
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


# --- a check of the wrap on the running lab, with no link failed -----------

def ping_received(text: str) -> int | None:
    """Replies counted in a ping summary: iputils prints '5 received',
    the routers' busybox '5 packets received'."""
    m = re.search(r"(\d+) (?:packets )?received", text)
    return int(m.group(1)) if m else None


def try_wrap(failure: str = "DNVR-KSCY") -> int:
    """Put the copy and then the wrap in the wrapper's table for the
    destination's loopback, as an episode would, and check that SNVA's
    lookup lands on each and that pings through the wrap come back. The
    wrap's path does not change with the failure, so it works with every
    link up. Leaves nothing behind."""
    import subprocess
    import topology as T
    G = T.load_graph()
    w = wrap_target(failure, G)
    c = f"clab-{TB.LAB_NAME}-{w['node'].lower()}"
    pfx = w["prefixes"][1]
    addr = pfx.split("/")[0]
    sh = lambda *a: subprocess.run(["docker", "exec", c, *a], capture_output=True, text=True, timeout=30)
    ok = True

    def step(what, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {what}" + (f": {detail.strip()}" if detail else ""))

    print(f"  wrap check at {w['node']} for {pfx} ({failure})")
    for cmd in wrap_cleanup_commands(w["node"]):
        subprocess.run(cmd, capture_output=True, timeout=20)
    try:
        r = sh("ip", "-6", "route", "replace", pfx, "table", str(WRAP_TABLE), *w["copy"].split())
        step("copy of the old route in table 101", r.returncode == 0, r.stderr)
        r = sh("ip", "-6", "rule", "add", "to", pfx, "lookup", str(WRAP_TABLE), "pref", str(WRAP_PREF + 1))
        step("rule to table 101", r.returncode == 0, r.stderr)
        r = sh("ip", "-6", "route", "get", addr)
        step("lookup takes the copy", w["copy"].split()[1] in r.stdout, r.stdout)
        r = sh("ip", "-6", "route", "replace", pfx, "table", str(WRAP_TABLE), *w["wrap"].split())
        step("the wrap in table 101", r.returncode == 0, r.stderr)
        r = sh("ip", "-6", "route", "get", addr)
        step("lookup takes the wrap", "seg6" in r.stdout, r.stdout)
        r = sh("ping", "-6", "-c", "5", "-i", "0.2", "-W", "1", addr)
        n = ping_received(r.stdout)
        step("pings through the wrap come back", n is not None and n >= 4,
             f"{n} of 5" if n is not None else r.stdout[-200:])
    finally:
        for cmd in wrap_cleanup_commands(w["node"]):
            subprocess.run(cmd, capture_output=True, timeout=20)
        r = sh("ip", "-6", "rule", "show")
        step("nothing left behind", f"lookup {WRAP_TABLE}" not in r.stdout)
    print("  PASS" if ok else "  FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--try-wrap"]:
        sys.exit(try_wrap(*sys.argv[2:3]))
    print("usage: python src/hold.py --try-wrap [DNVR-KSCY]")
    sys.exit(2)
