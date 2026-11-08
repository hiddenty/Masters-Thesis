"""
Campaign 7, session 1 (DNVR-KSCY, 180 episodes, 8 Nov 2026 from 16:26 UTC):
its episode log rebuilt.

Both sessions of --phase compare started at position 1, so session 2 wrote
study/outputs/episodes-compare.csv over session 1's (a fault in the campaign 7
patch, found after the run). Session 1's captures were untouched. Its log is
rebuilt here from three sources, each checked against the others:

  the session's terminal output    every episode's position, failure, trial,
                                   arm, installations, duration, CPU share,
                                   longest stall and flags, as the campaign
                                   printed them
  the seeded order                 study:campaign:7:order gives every
                                   position's (failure, trial, arm); each
                                   printed line must match it
  the captures                     the helpers' stamps (.hold, .wrap, .sr),
                                   as run_episode reads them into the log

Columns the campaign keeps only in the log and does not print (CPU benchmark,
load, the stall watch's counts, event and log-line counts, clock step) are
left empty. None of them enters the analysis; flags do, and they are printed.

    python analysis/exp6/rebuild_session1.py study/outputs/session-compare-20261108T162609Z-terminal.txt
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import campaign as CA  # noqa: E402
import hold as H  # noqa: E402
import paths  # noqa: E402
import provenance as P  # noqa: E402
import srpaths as S  # noqa: E402
import topology as T  # noqa: E402
from config import rng_for  # noqa: E402

FAILURE = "DNVR-KSCY"
N = 180
LINE = re.compile(r"\[\s*(\d+)/180\]\s+(\S+)\s+#(\d+)\s+(\w+)\s+(\d+) installs\s+([\d.]+)s"
                  r"\s+cpu (\d+)%(?: \(steal ([\d.]+)%\))?\s+stall ([\d.]+) ms(?:, ([\d.]+)% late)?(\s+<- (\S+))?")
OUT = paths.OUT / "episodes-compare-session1.csv"
SESSION2 = paths.OUT / "episodes-compare.csv"


def read_terminal(path: Path) -> dict[int, dict]:
    lines = path.read_text(errors="replace").splitlines()
    got, last = {}, None
    for line in lines:
        m = LINE.search(line)
        if m:
            pos = int(m.group(1))
            if pos in got:
                raise SystemExit(f"position {pos} printed twice")
            got[pos] = {"failure": m.group(2), "trial": int(m.group(3)), "arm": m.group(4),
                        "included": int(m.group(5)), "duration_s": float(m.group(6)),
                        "cpu_busy_pct": float(m.group(7)),
                        "cpu_steal_pct": float(m.group(8)) if m.group(8) else 0.0,
                        "stall_ms": float(m.group(9)), "status": m.group(12) or "ok",
                        "flags": "", "unparsed": 0}
            last = pos
            continue
        s = line.strip()
        if last is not None and s.startswith("flagged:"):
            got[last]["flags"] = s.split(":", 1)[1].strip()
        elif last is not None and s.endswith("unparsed monitor lines"):
            got[last]["unparsed"] = int(s.split()[0])
        elif last is not None and s.startswith("monitors scheduled:"):
            got[last]["monitor"] = s.split(":", 1)[1].strip()
        elif "episodes completed" in s or s.startswith("written"):
            last = None
    return got


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.split("\n\n")[-1])
        return 2
    term = Path(argv[0])
    got = read_terminal(term)
    plan = [(f, t, a) for f, t, a in S.plan(rng_for(CA.order_stream("compare"))) if f == FAILURE]
    problems = []
    if sorted(got) != list(range(1, N + 1)):
        problems.append(f"positions printed: {len(got)}, expected 1..{N}")
    for pos, (f, t, a) in enumerate(plan, start=1):
        g = got.get(pos)
        if g and (g["failure"], g["trial"], g["arm"]) != (f, t, a):
            problems.append(f"position {pos}: printed {g['failure']}#{g['trial']} {g['arm']}, "
                            f"the order gives {f}#{t} {a}")
    if problems:
        print("\n".join(problems))
        return 1

    with open(SESSION2) as fh:
        s2 = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    fields = list(s2[0].keys())
    monitor = Counter(r["monitor"] for r in s2).most_common(1)[0][0]
    G = T.load_graph()
    node, iface, _ = CA.link_interface(G, FAILURE)
    plr, _ = H.target(FAILURE, G)
    wnode = H.wrap_target(FAILURE, G)["node"]
    targets = S.targets(FAILURE, G)
    root = paths.CAPTURE / "compare" / FAILURE
    rows, missing = [], Counter()
    for pos in range(1, N + 1):
        g = got[pos]
        arm, t = g["arm"], g["trial"]
        rec = {k: "" for k in fields}
        rec.update({k: v for k, v in g.items() if k in fields})
        rec.update({"node": node, "iface": iface, "monitor": g.get("monitor", monitor),
                    "eta_ms": 0.0 if arm == "controls" else S.ETA_MS})
        for suffix in ("log", "probe", "frr"):
            if not (root / f"{t:03d}.{suffix}").exists():
                missing[suffix] += 1
        if arm in ("rfc8333", "proposed"):
            p = root / f"{t:03d}.hold"
            if p.exists():
                text = p.read_text()
                hp = H.parse(text)
                rec["hold_node"] = plr
                rec["hold_sched"] = hp.get("sched") or ""
                rec.update({f"hold_{k}_us": hp[k] or "" for k in ("add", "new", "del", "add1", "new1", "del1")})
            else:
                missing["hold"] += 1
        if arm == "proposed":
            p = root / f"{t:03d}.wrap"
            if p.exists():
                wp = H.parse_wrap(p.read_text())
                rec["wrap_node"] = wnode
                rec["wrap_sched"] = wp.get("sched") or ""
                rec.update({f"wrap_{k}_us": wp[k] or "" for k in ("new", "wrap", "del", "new1", "wrap1", "del1")})
            else:
                missing["wrap"] += 1
        if arm == "sr":
            p = root / f"{t:03d}.sr"
            if p.exists():
                st = S.parse(p.read_text())
                rec["sr_nodes"] = " ".join(f"{x['node']}:{len(x['sids'])}" for x in targets)
                rec["sr_paths"] = 2 * len(targets)
                rec["sr_sched"] = S.sched_summary([st.get(x["node"], {}).get("sched", "") for x in targets])
                rec["sr_complete"] = S.complete(st)
            else:
                missing["sr"] += 1
        rows.append(rec)
    P.write_csv(OUT, rows, fieldnames=fields)
    flagged = [(p, got[p]["trial"], got[p]["flags"]) for p in got if got[p]["flags"]]
    print(f"  {len(rows)} episodes rebuilt from {term.name}; every position matches the seeded order")
    print(f"  flagged: " + ("; ".join(f"position {p} #{t} {fl}" for p, t, fl in flagged) or "none"))
    print(f"  captures missing: " + (", ".join(f"{k} {v}" for k, v in missing.items()) or "none"))
    print(f"  written  {OUT}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
