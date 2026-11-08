"""
Campaign 7 (Exp. 6): SR micro-loop avoidance on the testbed, emulated with
the same kind of helper as RFC 8333's hold and the wrap (src/hold.py),
since FRR implements none of it (study/protocol.md, Section 8.1).

Every router whose next hop to the segment's destination changes (the
movers of calibrate.walk_for) runs a helper in its container, at the
monitor's real-time priority, for the destination's locator and loopback
(the two prefixes the PLR's holder covers, hold.target):

  before the failure, for each prefix: ip -6 rule add to <prefix> lookup 102
      pref 50 (+ its index). At a router that is not the PLR, table 102
      first holds a copy of its current route, so nothing changes until it
      installs. At the PLR table 102 starts empty and the lookup falls
      through to main, then to the repair in table 100 once the link fails.
  the PLR only: the old route is deleted (the link has failed)
      -> a copy of its TI-LFA repair goes into table 102
  zebra installs the router's new route (proto isis, main table, through
      the interface to its new next hop)
      -> ip -6 route replace <prefix> table 102 encap seg6 mode encap
         segs <SIDs> dev <that interface>: the temporary path
  eta after that new route
      -> ip -6 rule del pref 50 (+ its index), and table 102's route is
         removed, so the router forwards on its new route

The temporary path is the router's post-convergence path cut greedily into
pieces whose routes the failure leaves unchanged, ending at the first
router whose own route is unchanged (race.wrap, the same cut as the wrap
and as analysis/geant/segments.py). Each SID but the last is that router's
End SID (repairs.end_sid, fc00:0:<i>:fff1::); the last is its End.DT6
(repairs.decap_sid, fc00:0:<i>:fff0::), which hands the packet back to
the main table on a route the failure does not change. On Abilene the
lists have one or two SIDs.

Because the copy (or, at the PLR, the repair) stays in table 102 until the
temporary path replaces it, the helper's lateness delays the router's
leaving its old path, not its taking a looping one. The stamps record both.

Output, one helper per router: "#!hold sched=...", then "#!hold add <i>
<us>" (PLR only: the repair copied), "#!hold new <i> <us>" (the new route
seen), "#!hold wrap <i> <us>" (the temporary path in) and "#!hold del <i>
<us>" (the rule out). The campaign writes every helper's lines to
capture/compare/<failure>/<trial>.sr, each prefixed with the router's name.

    python src/srpaths.py --show                 every failure's helpers
    python src/srpaths.py --check [FAILURE]      every temporary path, live,
                                                 on the converged network
    python src/srpaths.py --rehearse N [FAILURE]  N SR avoidance episodes per
                                                 failure, written under
                                                 study/rehearsal/, not campaign 7's files
"""

from __future__ import annotations

import re
import subprocess
import sys

import hold as H
import repairs as R
import testbed as TB

ETA_MS = 7.93           # the main study's timer (study/protocol.md)
SR_PREF = 50
SR_TABLE = 102
ARMS = ("sr", "proposed", "rfc8333", "controls")
# Section 8.1's table: failure -> arm -> episodes
DESIGN = {"DNVR-KSCY": {"sr": 60, "proposed": 60, "rfc8333": 30, "controls": 30},
          "LOSA-SNVA": {"sr": 30, "controls": 15},
          "IPLS-KSCY": {"sr": 30, "controls": 15},
          "CHIN-IPLS": {"sr": 30, "controls": 15}}
ORDER_STREAM = "campaign:7:order"

PY_SR = (
    "import ctypes,os,select,subprocess,sys,time\n"
    "P=sys.argv[1].split(',');eta=float(sys.argv[2])/1000;mode=sys.argv[3]\n"
    "copy=sys.argv[4].split();temp=sys.argv[5].split();wdev=sys.argv[6]\n"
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
    f"say=lambda s:(sys.stdout.write('{H.MARK} '+s+'\\n'),sys.stdout.flush())\n"
    "q=lambda a:subprocess.run(['ip','-6']+a,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode\n"
    "for i,p in enumerate(P):\n"
    f" while q(['rule','del','pref',str({SR_PREF}+i)])==0:pass\n"
    f" q(['route','del',p,'table','{SR_TABLE}'])\n"
    " if mode=='mover':\n"
    f"  subprocess.run(['ip','-6','route','replace',p,'table','{SR_TABLE}']+copy,check=True)\n"
    f" subprocess.run(['ip','-6','rule','add','to',p,'lookup','{SR_TABLE}','pref',str({SR_PREF}+i)],check=True)\n"
    "ip=subprocess.Popen(['ip','-6','monitor','route'],stdout=subprocess.PIPE)\n"
    "say('sched='+m)\n"
    "fd=ip.stdout.fileno();buf=b'';held=set();on=set();due={};done=set()\n"
    "while len(done)<len(P):\n"
    " wait=max(min(due.values())-time.time()-0.0005,0) if due else None\n"
    " if select.select([fd],[],[],wait)[0]:\n"
    "  chunk=os.read(fd,65536);t=us()\n"
    "  if not chunk:break\n"
    "  *lines,buf=(buf+chunk).split(b'\\n')\n"
    "  for raw in lines:\n"
    "   s=raw.decode(errors='replace').strip()\n"
    "   for i,L in enumerate(show):\n"
    "    if mode=='plr' and i not in held and i not in on and s.startswith('Deleted '+L+' '):\n"
    f"     subprocess.run(['ip','-6','route','replace',P[i],'table','{SR_TABLE}']+copy)\n"
    "     say('add %d %d'%(i,us()));held.add(i)\n"
    "    elif i not in on and s.startswith(L+' ') and 'proto isis' in s and ' table ' not in s and ('dev '+wdev+' ') in s+' ':\n"
    "     say('new %d %d'%(i,t))\n"
    f"     subprocess.run(['ip','-6','route','replace',P[i],'table','{SR_TABLE}']+temp)\n"
    "     say('wrap %d %d'%(i,us()));on.add(i);due[i]=t/1e6+eta\n"
    " for i in sorted(due,key=due.get):\n"
    "  if due[i]-time.time()>0.0005:break\n"
    "  while time.time()<due[i]:pass\n"
    f"  subprocess.run(['ip','-6','rule','del','pref',str({SR_PREF}+i)])\n"
    "  say('del %d %d'%(i,us()));done.add(i);del due[i]\n"
    f"  q(['route','del',P[i],'table','{SR_TABLE}'])\n"
    "ip.kill()\n")


def sid_nodes(failure: str, u: str) -> list[str]:
    """The routers whose SIDs make u's temporary path, last one decapsulating."""
    segs = __import__("race").wrap(failure, u)
    if any(">" in s for s in segs):
        raise ValueError(f"{failure} at {u}: {segs} needs an adjacency SID, which the testbed lacks")
    return segs


def sids(G, nodes: list[str]) -> list[str]:
    idx = TB.node_index(G)
    return [R.end_sid(idx[v]) for v in nodes[:-1]] + [R.decap_sid(idx[nodes[-1]])]


def repair_how(G, u: str, prefix: str) -> str:
    """u's repair for prefix, as table 100 holds it (repairs.route_command)."""
    import ipaddress
    w = R.expected_routes(G, u)[str(ipaddress.ip_network(prefix))]
    return (f"encap seg6 mode encap segs {w['segs']} dev {w['dev']}" if "segs" in w
            else f"via {w['via']} dev {w['dev']} onlink")


def targets(failure: str, G) -> list[dict]:
    """One helper per mover of the failure's chain segment: its router, mode
    (the PLR or not), prefixes, what table 102 holds before the temporary
    path, the temporary path, the interface its new route uses, and the SID
    routers."""
    import calibrate as C
    w = C.walk_for(failure)
    _, prefixes = H.target(failure, G)
    out = []
    for u in w.movers:
        old, new = w.pre[u], w.post[u]
        nodes = sid_nodes(failure, u)
        dev = R.interface_to(G, u, new)
        plr = u in w.plrs
        if plr:
            copy = repair_how(G, u, prefixes[0])
            if repair_how(G, u, prefixes[1]) != copy:
                raise ValueError(f"{u}: the locator and loopback repairs differ")
        else:
            copy = f"via {R.peer_address(G, u, old)} dev {R.interface_to(G, u, old)} onlink"
        out.append({"node": u, "mode": "plr" if plr else "mover", "prefixes": prefixes,
                    "copy": copy, "nodes": nodes, "sids": sids(G, nodes),
                    "temp": f"encap seg6 mode encap segs {','.join(sids(G, nodes))} dev {dev}",
                    "dev": dev, "old": old, "new": new})
    return out


def helper_command(t: dict, eta_ms: float) -> list[str]:
    return ["docker", "exec", "-e", "TZ=UTC", f"clab-{TB.LAB_NAME}-{t['node'].lower()}",
            "python3", "-c", PY_SR, ",".join(t["prefixes"]), f"{eta_ms:g}",
            t["mode"], t["copy"], t["temp"], t["dev"]]


def cleanup_commands(node: str, n: int = 2) -> list[list[str]]:
    """Remove the helper's rules and table 102 if an episode was cut short."""
    c = f"clab-{TB.LAB_NAME}-{node.lower()}"
    return ([["docker", "exec", c, "ip", "-6", "rule", "del", "pref", str(SR_PREF + i)] for i in range(n)]
            + [["docker", "exec", c, "ip", "-6", "route", "flush", "table", str(SR_TABLE)]])


def header_bytes(n: int) -> int:
    """mode encap: outer IPv6 header, SRH, n SIDs."""
    return 40 + 8 + 16 * n


# --- the campaign's plan and the stamps it records --------------------------

def plan(rng, design: dict = DESIGN) -> list[tuple[str, int, str]]:
    """(failure, trial, arm) for campaign 7 in a random order, arms mixed.
    Trials are numbered per failure across its arms, in ARMS order."""
    items = []
    for f, arms in design.items():
        t = 0
        for arm in ARMS:
            for _ in range(arms.get(arm, 0)):
                items.append((f, t, arm))
                t += 1
    return [items[i] for i in rng.permutation(len(items))]


def arm_kwargs(arm: str, eta_ms: float) -> dict:
    """run_episode's arguments for an arm. The proposed and RFC 8333 arms use
    campaigns 5 and 6's helpers unchanged."""
    return {"sr": {"eta_ms": eta_ms, "sr": True},
            "proposed": {"eta_ms": eta_ms, "wrap": True},
            "rfc8333": {"eta_ms": eta_ms},
            "controls": {"eta_ms": 0.0}}[arm] | {"arm": arm}


def parse(text: str) -> dict[str, dict]:
    """A .sr file -> {router: {"sched", "add", "new", "wrap", "del", and the
    same with 1 for the loopback}}, epoch us."""
    out: dict[str, dict] = {}
    for line in text.splitlines():
        node, _, rest = line.strip().partition(" ")
        m = H.LINE.match(rest)
        if not m:
            continue
        d = out.setdefault(node, {"sched": "", **{f"{k}{s}": None for s in ("", "1")
                                                  for k in ("add", "new", "wrap", "del")}})
        if m["sched"]:
            d["sched"] = m["sched"]
            continue
        key = m["k"] + ("" if not m["i"] or m["i"] == "0" else m["i"])
        if key in d and d[key] is None:
            d[key] = int(m["us"])
    return out


def complete(stamps: dict[str, dict], n: int = 2) -> int:
    """Temporary paths that went in and came out: new, wrap and del all seen."""
    return sum(1 for d in stamps.values() for s in ("", "1")[:n]
               if all(d.get(f"{k}{s}") is not None for k in ("new", "wrap", "del")))


def sched_summary(scheds: list[str]) -> str:
    """"fifo50 x4", or the list when they differ."""
    if scheds and len(set(scheds)) == 1:
        return f"{scheds[0]} x{len(scheds)}"
    return ",".join(s or "none" for s in scheds)


# --- show and check ---------------------------------------------------------

def show(G) -> int:
    for f in DESIGN:
        print(f"\n  {f}")
        for t in targets(f, G):
            print(f"    {t['node']:5} {t['mode']:5} {t['old']}->{t['new']}  "
                  f"segs {' '.join(t['nodes'])} ({len(t['sids'])} SID, "
                  f"{header_bytes(len(t['sids']))} B)  {t['temp']}")
            print(f"          before: {t['copy']}")
    print()
    return 0


def check(G, failures=None) -> int:
    """Put each temporary path in its router's table 102 for the
    destination's loopback, as an episode would, with every link up (the
    pieces' routes do not change with the failure), and check that the
    lookup takes it, that pings through it come back, and that each SID's
    counter rose by at least the replies counted. Leaves nothing behind."""
    ok_all = True
    for f in failures or DESIGN:
        for t in targets(f, G):
            c = f"clab-{TB.LAB_NAME}-{t['node'].lower()}"
            pfx = t["prefixes"][1]
            addr = pfx.split("/")[0]
            sh = lambda *a: subprocess.run(["docker", "exec", c, *a], capture_output=True, text=True, timeout=30)
            ok = True

            def step(what, good, detail=""):
                nonlocal ok
                ok &= bool(good)
                print(f"    {'ok  ' if good else 'FAIL'} {what}" + (f": {detail.strip()}" if detail else ""))

            print(f"\n  {f}: {t['node']} ({t['mode']}), {pfx} over {' '.join(t['nodes'])}")
            for cmd in cleanup_commands(t["node"]):
                subprocess.run(cmd, capture_output=True, timeout=20)
            try:
                r = sh("ip", "-6", "route", "replace", pfx, "table", str(SR_TABLE), *t["temp"].split())
                step("temporary path in table 102", r.returncode == 0, r.stderr)
                r = sh("ip", "-6", "rule", "add", "to", pfx, "lookup", str(SR_TABLE), "pref", str(SR_PREF + 1))
                step("rule to table 102", r.returncode == 0, r.stderr)
                r = sh("ip", "-6", "route", "get", addr)
                step("lookup takes the temporary path", "seg6" in r.stdout, r.stdout)
                before = [R._counter(v, s) for v, s in zip(t["nodes"], t["sids"])]
                r = sh("ping", "-6", "-c", "5", "-i", "0.2", "-W", "1", addr)
                n = H.ping_received(r.stdout)
                step("pings through it come back", n is not None and n >= 4,
                     f"{n} of 5" if n is not None else r.stdout[-200:])
                after = [R._counter(v, s) for v, s in zip(t["nodes"], t["sids"])]
                for v, s, a, b in zip(t["nodes"], t["sids"], before, after):
                    if a is None or b is None:
                        step(f"{v} {s} counter", False, "no counter on this SID")
                    else:
                        step(f"{v} {s} counter", n is not None and b - a >= n, f"+{b - a}")
            finally:
                for cmd in cleanup_commands(t["node"]):
                    subprocess.run(cmd, capture_output=True, timeout=20)
                r = sh("ip", "-6", "rule", "show")
                step("nothing left behind", f"lookup {SR_TABLE}" not in r.stdout)
            ok_all &= ok
    print("\n  PASS\n" if ok_all else "\n  FAILED\n")
    return 0 if ok_all else 1


def timing(text: str, eta_ms: float) -> list[tuple]:
    """(router, prefix index, in-lateness ms, out minus eta ms) from a .sr
    file, both from the helper's own sighting of the new route."""
    out = []
    for node, d in parse(text).items():
        for i, sfx in enumerate(("", "1")):
            new, put, dl = (d.get(f"{k}{sfx}") for k in ("new", "wrap", "del"))
            out.append((node, i, (put - new) / 1000 if new and put else None,
                        (dl - new) / 1000 - eta_ms if new and dl else None))
    return out


def rehearse(G, n: int, failures=None, eta_ms: float = ETA_MS) -> int:
    """SR avoidance episodes through the campaign's own run_episode, with
    captures under study/rehearsal/compare and no episode log: a live try
    of the helpers before campaign 7. Trials are numbered from 900."""
    import campaign as CA
    import paths
    root = paths.OUT.parent / "rehearsal" / "compare"
    bad = 0
    for f in failures or DESIGN:
        for k in range(n):
            rec = CA.run_episode(G, f, 900 + k, root, None, eta_ms=eta_ms, sr=True, arm="sr")
            print(f"  {f:10} #{900 + k}  {rec['status']:12} {rec.get('sr_complete') or 0} of "
                  f"{rec.get('sr_paths')} paths in and out  sched {rec.get('sr_sched')}  "
                  f"{rec.get('reason') or rec.get('flags') or ''}")
            path = root / f / f"{900 + k:03d}.sr"
            if path.exists():
                for node, i, lin, lout in timing(path.read_text(), eta_ms):
                    fmt = lambda x: "  -  " if x is None else f"{x:5.2f}"
                    print(f"      {node:5} {'locator ' if i == 0 else 'loopback'}  in {fmt(lin)} ms"
                          f"  out-minus-eta {fmt(lout)} ms")
            bad += rec["status"] != "ok" or rec.get("sr_complete") != rec.get("sr_paths")
            CA.time.sleep(CA.SETTLE_S)
    print(f"\n  {bad} episode(s) not ok or incomplete; captures under {root}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    import topology as T
    G = T.load_graph()
    if sys.argv[1:2] == ["--show"]:
        sys.exit(show(G))
    if sys.argv[1:2] == ["--check"]:
        sys.exit(check(G, sys.argv[2:] or None))
    if sys.argv[1:2] == ["--rehearse"] and sys.argv[2:3] and sys.argv[2].isdigit():
        sys.exit(rehearse(G, int(sys.argv[2]), sys.argv[3:] or None))
    print(__doc__.split("\n\n")[-1])
    sys.exit(2)
