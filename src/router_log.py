"""
Router logs: what isisd and zebra recorded during an episode.

The kernel capture (capture_parse.py) times detection and installation.
Origination, receipt and zebra's programming result happen inside the
daemons, so they come from FRR's own logs, which zebra and isisd write to
their own files (TB.LOG_FILES) with microsecond timestamps (the logging
lines are emitted by src/testbed.py). src/campaign.py marks each log before
an episode and copies what was written after the mark to
capture/<failure>/<trial>.frr.

File format. One header per router and log file, then that file's lines,
each tagged with the router's name and a tab as the monitor capture is:

  #!frrlog node=DNVR file=/var/run/frr/isisd.log from=48211 size=51960 tz=+0000 status=ok
  DNVR\t2026/10/11 07:10:00.123456 ISIS: [QZG7B-NWRZB] ISIS-Upd (1): Rcvd L2 LSP ...

An FRR line is the legacy file format of FRR 10.2.1 (lib/zlog_targets.c,
zlog_fd): local time to the configured precision, the daemon, the message's
unique ID and error code when it has them, then the text. `tz` is the
container's UTC offset when the log was copied; the containers run with
TZ=UTC, so it is +0000 unless that setting failed.

Parse contract
  L1  Every line is classified: header, entry (an FRR line stamped to the
      microsecond), imprecise (an FRR line stamped more coarsely, which
      means `log timestamp precision 6` did not take), continuation (a
      tagged line with no timestamp), blank, or unparsed. lines == the sum.
  L2  A stamp is the router's CLOCK_REALTIME when the daemon formed the
      message (lib/zlog.c takes it before buffering), converted to UTC with
      the header's offset and stored as integer microseconds since the epoch.
      It shares the clock of the monitor capture, since all containers share
      one kernel.
  L3  Messages read (all FRR 10.2.1):
        Rcvd       isis_pdu.c process_lsp, before the LSP is checked and stored
        Sending    isis_pdu.c send_lsp, immediately before the send
        Refreshed  isis_lsp.c lsp_regenerate ("Building" in lsp_generate)
        ADJCHANGE  isis_adjacency.c isis_log_adj_change (log-adjacency-changes)
        sched      isis_lsp.c lsp-sched lines, kept as text
        dp-send    zebra_dplane.c kernel_dplane_log_detail, before the netlink
                   request
        dp-result  zebra_rib.c rib_process_result: zebra's programming result

Events derived for a failure of s-t, from the time origin t0 of the kernel
capture (capture rule R3):
  E1  adjacency loss at each endpoint: its first ADJCHANGE from Up to Down on
      the failed interface;
  E2  regeneration: the endpoint's first rebuild of its own LSP fragment 0
      after t0, which fixes that endpoint's first post-failure sequence number;
  E3  origination: the first transmission of that LSP or a later one (the
      specification's gamma, per endpoint);
  E4  receipt at every other router: the first Rcvd, after t0, of either
      endpoint's fragment 0 at or above that endpoint's post-failure sequence
      number; acceptance is confirmed by the router's own retransmission of
      the same LSP (reflooding), whose delay is reported;
  E5  zebra's requests and results for a given route, paired by context
      (requests()); programming() picks the main-table request behind the
      kernel's installation (capture rule R4a). The request is logged by the
      dataplane thread just before it sends the batch to the kernel, and the
      result after the kernel's acknowledgement, so the two bracket the
      kernel's action (A9). The monitor's stamp is taken when `ip monitor`
      prints, and can fall after the result when the monitor waits for a
      CPU.

    python src/router_log.py capture/LOSA-SNVA/000.frr
"""

from __future__ import annotations

import argparse
import ipaddress
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import testbed as TB

LAB = TB.LAB_NAME
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
ONE_US = timedelta(microseconds=1)

TAGGED = re.compile(r"^(?P<node>[A-Z]{4})\t(?P<rest>.*)$")
HEADER = re.compile(r"^#!frrlog\s+(?P<kv>.*)$")
FRR_LINE = re.compile(
    r"^(?P<date>\d{4}/\d{2}/\d{2}) (?P<clock>\d{2}:\d{2}:\d{2})(?:\.(?P<frac>\d+))?"
    r" (?P<daemon>[A-Z][A-Z0-9_]*(?:\[\d+\])?): "
    r"(?:\[(?P<xid>[0-9A-Z]{5}-[0-9A-Z]{5})\])?(?:\[EC (?P<ec>\d+)\])? ?(?P<msg>.*)$")

LSP_ID = r"[0-9a-f]{4}\.[0-9a-f]{4}\.[0-9a-f]{4}\.[0-9a-f]{2}-[0-9a-f]{2}"
RCVD = re.compile(
    rf"^ISIS-Upd \((?P<area>[^)]*)\): Rcvd L(?P<level>\d) LSP (?P<lsp>{LSP_ID}), "
    r"seq 0x(?P<seq>[0-9a-f]{8}), cksum 0x(?P<cksum>[0-9a-f]{4}), "
    r"lifetime (?P<life>\d+)s, len (?P<len>\d+), on (?P<iface>\S+)$")
SEND = re.compile(
    rf"^ISIS-Upd \((?P<area>[^)]*)\): Sending (?P<scoped>Circuit scoped )?L(?P<level>\d) "
    rf"LSP (?P<lsp>{LSP_ID}), seq 0x(?P<seq>[0-9a-f]{{8}}), cksum 0x(?P<cksum>[0-9a-f]{{4}}), "
    r"lifetime (?P<life>\d+)s on (?P<iface>\S+)$")
REGEN = re.compile(
    rf"^ISIS-Upd \((?P<area>[^)]*)\): (?P<how>Refreshed our|Building) L(?P<level>\d) "
    rf"LSP (?P<lsp>{LSP_ID}), len (?P<len>\d+), seq 0x(?P<seq>[0-9a-f]{{8}}), "
    r"cksum 0x(?P<cksum>[0-9a-f]{4}), lifetime (?P<life>\d+)s refresh (?P<refresh>\d+)s$")
ADJ = re.compile(
    r"^%ADJCHANGE: Adjacency to (?P<peer>\S+) \((?P<iface>[^)]+)\) for (?P<level>\S+) "
    r"changed from (?P<old>\w+) to (?P<new>\w+), (?P<reason>.*)$")
SCHED = re.compile(r"^ISIS \((?P<area>[^)]*)\): (?P<text>.*)$")
DP_SEND = re.compile(
    r"^(?P<vrf>\d+):(?P<prefix>[0-9a-fA-F:.]+/\d+) Dplane route update ctx (?P<ctx>\S+) "
    r"op (?P<op>\w+)$")
DP_RESULT = re.compile(
    r"^(?P<vrfname>\S+)\((?P<vrf>\d+):(?P<table>\d+)\):(?P<prefix>[0-9a-fA-F:.]+/\d+) "
    r"Processing dplane result ctx (?P<ctx>[^,\s]+), op (?P<op>\w+) result (?P<result>\w+)$")
KINDS = (("rcvd", RCVD), ("send", SEND), ("regen", REGEN), ("adj", ADJ),
         ("dp_send", DP_SEND), ("dp_result", DP_RESULT), ("sched", SCHED))

MAIN_TABLE = 254
PROGRAMMING_OPS = ("ROUTE_INSTALL", "ROUTE_UPDATE")
ADJ_TOLERANCE_US = 5_000    # an endpoint's adjacency loss is looked for from t0 minus this


# --- parsing (L1, L2) --------------------------------------------------------

@dataclass
class Entry:
    lineno: int
    node: str
    t_us: int
    daemon: str
    msg: str
    raw: str
    kind: str = "other"
    f: dict = field(default_factory=dict)


@dataclass
class Parse:
    n_lines: int
    entries: list
    headers: dict          # (node, file) -> header fields
    header_lines: list
    imprecise: list
    continuations: list
    blanks: list
    unparsed: list

    def balanced(self):
        return self.n_lines == (len(self.entries) + len(self.header_lines)
                                + len(self.imprecise) + len(self.continuations)
                                + len(self.blanks) + len(self.unparsed))


def tz_offset(text: str) -> timedelta:
    """'+0100' or '-0530' as a timedelta; anything else is an error."""
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", text.strip())
    if not m:
        raise ValueError(f"bad UTC offset {text!r}")
    sign = 1 if m.group(1) == "+" else -1
    return sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3)))


def stamp_us(date: str, clock: str, frac: str, offset: timedelta) -> int:
    local = datetime.strptime(f"{date} {clock}", "%Y/%m/%d %H:%M:%S")
    utc = (local - offset).replace(tzinfo=timezone.utc)
    return (utc - EPOCH) // ONE_US + int(frac)


def classify(entry: Entry) -> Entry:
    """Read the message's fields. zebra logs IPv4 routes as well (the
    management network's default route among them), so prefixes of either
    family are read; a field that cannot be read marks the entry
    'unreadable' instead of stopping the parse."""
    for kind, rx in KINDS:
        m = rx.match(entry.msg)
        if not m:
            continue
        f = m.groupdict()
        try:
            if "seq" in f:
                f["seq"] = int(f["seq"], 16)
            if "prefix" in f:
                f["prefix"] = ipaddress.ip_network(f["prefix"], strict=False)
            if "table" in f:
                f["table"] = int(f["table"])
        except ValueError:
            entry.kind, entry.f = "unreadable", m.groupdict()
            return entry
        entry.kind, entry.f = kind, f
        return entry
    return entry


def parse_lines(lines) -> Parse:
    entries, headers, header_lines = [], {}, []
    imprecise, conts, blanks, bad = [], [], [], []
    offsets: dict[str, timedelta] = {}
    n = 0
    for n, raw in enumerate(lines, 1):
        line = raw.rstrip("\n")
        if not line.strip():
            blanks.append((n, line))
            continue
        h = HEADER.match(line)
        if h:
            kv = dict(p.split("=", 1) for p in h["kv"].split() if "=" in p)
            node = kv.get("node", "")
            headers[(node, kv.get("file", ""))] = kv
            header_lines.append((n, line))
            try:
                offsets[node] = tz_offset(kv.get("tz", "+0000"))
            except ValueError:
                offsets[node] = timedelta(0)
                bad.append((n, line))
                header_lines.pop()
            continue
        t = TAGGED.match(line)
        if not t:
            bad.append((n, line))
            continue
        m = FRR_LINE.match(t["rest"])
        if not m:
            conts.append((n, line))
            continue
        if m["frac"] is None or len(m["frac"]) != TB.LOG_PRECISION:
            imprecise.append((n, line))
            continue
        node = t["node"]
        t_us = stamp_us(m["date"], m["clock"], m["frac"], offsets.get(node, timedelta(0)))
        entries.append(classify(Entry(n, node, t_us, m["daemon"], m["msg"], line)))
    return Parse(n, entries, headers, header_lines, imprecise, conts, blanks, bad)


def by_time(entries):
    return sorted(entries, key=lambda e: (e.t_us, e.lineno))


# --- the routers' LSP identifiers --------------------------------------------

def sysid(i: int) -> str:
    """The system ID in router i's NET, as FRR prints it (%pSY, lib/iso.c)."""
    return ".".join(TB.isis_net(i).split(".")[2:5])


def own_lsp(G, v: str) -> str:
    """Router v's non-pseudonode LSP, fragment 0 (%pLS)."""
    return f"{sysid(TB.node_index(G)[v])}.00-00"


def lsp_owner(G) -> dict[str, str]:
    return {own_lsp(G, v): v for v in G}


# --- derived events (E1-E5) ----------------------------------------------------

def failed_interface(G, failure: str) -> str:
    """Both endpoints of link j use eth<j+1> (testbed.interface_map)."""
    a, b = failure.split("-")
    j = TB.links(G).index(tuple(sorted((a, b))))
    return f"eth{j + 1}"


def episode(G, entries, failure: str, t0_us: int, prefixes=()) -> dict:
    """E1-E5 for one episode. `prefixes` are the routes whose zebra request
    and result are wanted (the chain locators)."""
    s, t = failure.split("-")
    iface = failed_interface(G, failure)
    ordered = by_time(entries)
    at = {}
    for e in ordered:
        at.setdefault(e.node, []).append(e)
    problems = []

    ends = {}
    for e in (s, t):
        rec = {"adj_down_us": None, "adj_reason": "", "regen_us": None, "seq": None,
               "origination_us": None, "origination_iface": None, "sched": []}
        own = own_lsp(G, e)
        for x in at.get(e, []):
            if x.t_us < t0_us - ADJ_TOLERANCE_US:
                continue
            if (x.kind == "adj" and rec["adj_down_us"] is None and x.f["iface"] == iface
                    and x.f["old"] == "Up" and x.f["new"] != "Up"):
                rec["adj_down_us"], rec["adj_reason"] = x.t_us, x.f["reason"]
            if x.t_us < t0_us:
                continue
            if x.kind == "sched" and rec["origination_us"] is None:
                rec["sched"].append((x.t_us, x.f["text"]))
            if x.kind == "regen" and x.f["lsp"] == own and rec["regen_us"] is None:
                rec["regen_us"], rec["seq"] = x.t_us, x.f["seq"]
            if (x.kind == "send" and x.f["lsp"] == own and rec["seq"] is not None
                    and x.f["seq"] >= rec["seq"] and rec["origination_us"] is None):
                rec["origination_us"], rec["origination_iface"] = x.t_us, x.f["iface"]
        for key, what in (("adj_down_us", "adjacency loss"), ("regen_us", "LSP regeneration"),
                          ("origination_us", "LSP transmission")):
            if rec[key] is None:
                problems.append(f"{e}: no {what} logged after t0")
        ends[e] = rec

    first_seq = {own_lsp(G, e): ends[e]["seq"] for e in (s, t)}
    owner = {own_lsp(G, e): e for e in (s, t)}
    # Each endpoint's first copy of the other endpoint's post-failure LSP, and
    # its relay of it. isisd schedules SPF on any LSP change, so this copy can
    # start an endpoint's route computation before its own transmission
    # (calibration session 1, 13 Oct 2026: endpoints installing 6-10 ms after
    # their own transmission, every one after the other endpoint had sent).
    for e, q in ((s, t), (t, s)):
        lq = own_lsp(G, q)
        got = next((x for x in at.get(e, [])
                    if x.kind == "rcvd" and x.t_us >= t0_us and x.f["lsp"] == lq
                    and first_seq[lq] is not None and x.f["seq"] >= first_seq[lq]), None)
        relay = (next((x for x in at.get(e, [])
                       if x.kind == "send" and x.t_us >= got.t_us
                       and x.f["lsp"] == lq and x.f["seq"] >= got.f["seq"]), None)
                 if got else None)
        ends[e]["partner_rcvd_us"] = got.t_us if got else None
        ends[e]["partner_iface"] = got.f["iface"] if got else None
        ends[e]["partner_relay_us"] = relay.t_us if relay else None
    receipts = {}
    for v in sorted(G):
        if v in (s, t):
            continue
        got = [x for x in at.get(v, [])
               if x.kind == "rcvd" and x.t_us >= t0_us and x.f["lsp"] in owner
               and first_seq[x.f["lsp"]] is not None and x.f["seq"] >= first_seq[x.f["lsp"]]]
        if not got:
            receipts[v] = None
            problems.append(f"{v}: no post-failure LSP from {s} or {t} received")
            continue
        first = got[0]
        other = next((x for x in got if x.f["lsp"] != first.f["lsp"]), None)
        reflood = next((x for x in at.get(v, [])
                        if x.kind == "send" and x.t_us >= first.t_us
                        and x.f["lsp"] == first.f["lsp"] and x.f["seq"] >= first.f["seq"]), None)
        receipts[v] = {"t_us": first.t_us, "from": owner[first.f["lsp"]],
                       "seq": first.f["seq"], "iface": first.f["iface"],
                       "reflood_us": reflood.t_us if reflood else None,
                       "second_us": other.t_us if other else None,
                       "second_from": owner[other.f["lsp"]] if other else None}

    wanted = {ipaddress.IPv6Network(p) for p in prefixes}
    dplane = {}
    for v in sorted(G):
        for p in sorted(wanted):
            mine = [x for x in at.get(v, []) if x.t_us >= t0_us
                    and x.kind in ("dp_send", "dp_result") and x.f["prefix"] == p]
            if mine:
                dplane[(v, p)] = {"sends": [x for x in mine if x.kind == "dp_send"],
                                  "results": [x for x in mine if x.kind == "dp_result"]}
    return {"endpoints": ends, "receipts": receipts, "dplane": dplane,
            "iface": iface, "problems": problems}


def requests(dp: dict | None) -> list[dict]:
    """zebra's requests for one prefix, in time order, each with its result.

    A result belongs to the latest earlier request carrying its context
    pointer. zebra frees a context once it has processed the result and
    reuses the memory, so a pointer names one request only until that
    request's result arrives (the second pilot shows the same pointer for
    requests minutes apart). The table comes from the result line, since the
    request line names only the VRF; a request whose result is not in the
    log has table None."""
    if not dp:
        return []
    out, pending = [], {}
    for x in sorted(dp["sends"] + dp["results"],
                    key=lambda e: (e.t_us, e.kind != "dp_send")):
        if x.kind == "dp_send":
            q = {"send_us": x.t_us, "op": x.f["op"], "ctx": x.f["ctx"],
                 "table": None, "result_us": None, "result": None}
            pending[x.f["ctx"]] = q
            out.append(q)
            continue
        q = pending.pop(x.f["ctx"], None)
        if q is not None:
            q.update(table=x.f["table"], result_us=x.t_us, result=x.f["result"])
    return out


def programming(dp: dict | None, theta_us: int | None = None) -> dict:
    """zebra's request and result for one route in the main table (E5).

    Requests are paired with their results by context (requests()). In the
    second pilot (11 October 2026) the request zebra made 10-11 ms after the
    failure at each PLR was for table 100, where the repairs are: zebra holds
    them as kernel routes and re-evaluates them when an interface goes down,
    without writing anything back (no table-100 event appears in the
    capture). Requests in another table are listed in `other` as
    (table, time) and not counted. The programming request is the last
    main-table request at or before the kernel's installation theta_us, or
    without theta_us the first; a request whose result is missing from the
    log is taken to be in the main table."""
    out = {"send_us": None, "op": None, "result_us": None, "result": None,
           "requests": 0, "first_us": None, "withdrawn_us": None, "other": []}
    qs = requests(dp)
    main = [q for q in qs if q["table"] in (MAIN_TABLE, None)]
    out["other"] = [(q["table"], q["send_us"]) for q in qs
                    if q["table"] not in (MAIN_TABLE, None)]
    prog = [q for q in main if q["op"] in PROGRAMMING_OPS]
    out["requests"] = len(prog)
    out["first_us"] = prog[0]["send_us"] if prog else None
    out["withdrawn_us"] = next((q["send_us"] for q in main if q["op"] == "ROUTE_DELETE"),
                               None)
    if theta_us is None:
        q = prog[0] if prog else None
    else:
        q = next((q for q in reversed(prog) if q["send_us"] <= theta_us), None)
    if q is not None:
        out.update(send_us=q["send_us"], op=q["op"], result_us=q["result_us"],
                   result=q["result"])
    return out


# --- collection, for the campaign ---------------------------------------------

PY_MARK = ("import os,sys,time\n"
           "for p in sys.argv[1:]:\n"
           " print(os.path.getsize(p) if os.path.exists(p) else -1)\n"
           "print(time.strftime('%z'))\n")
PY_READ = ("import os,sys\n"
           "a=sys.argv[1:]\n"
           "for i in range(0,len(a),2):\n"
           " p,o=a[i],int(a[i+1])\n"
           " n=os.path.getsize(p) if os.path.exists(p) else -1\n"
           " o=0 if 0<=n<o else max(o,0)\n"
           " d=b''\n"
           " if n>=0:\n"
           "  f=open(p,'rb');f.seek(o);d=f.read();f.close()\n"
           " if d and not d.endswith(b'\\n'):d+=b'\\n'\n"
           " sys.stdout.write('#!file=%s from=%d size=%d lines=%d\\n'%(p,o,n,d.count(b'\\n')))\n"
           " sys.stdout.flush();sys.stdout.buffer.write(d);sys.stdout.buffer.flush()\n")
SECTION = re.compile(r"#!file=(\S+) from=(\d+) size=(-?\d+) lines=(\d+)")


def _container(v: str) -> str:
    return f"clab-{LAB}-{v.lower()}"


def _run_all(commands: dict[str, list[str]], timeout: float = 30) -> dict[str, tuple[int, str]]:
    """Run one docker exec per router at once; (returncode, output) each."""
    procs = {v: subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
             for v, cmd in commands.items()}
    out = {}
    for v, p in procs.items():
        try:
            data, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            data, _ = p.communicate()
        out[v] = (p.returncode, (data or b"").decode("utf-8", errors="replace"))
    return out


def log_files() -> list[str]:
    return list(TB.LOG_FILES.values())


def marks(G, run=_run_all) -> dict[str, dict]:
    """Each router's log sizes and UTC offset, read before an episode."""
    files = log_files()
    got = run({v: ["docker", "exec", _container(v), "python3", "-c", PY_MARK, *files]
               for v in sorted(G)})
    out = {}
    for v, (code, text) in got.items():
        lines = text.split()
        sizes = lines[:len(files)]
        if (code == 0 and len(lines) == len(files) + 1
                and all(x.lstrip("-").isdigit() for x in sizes)):
            out[v] = {"from": {f: int(x) for f, x in zip(files, sizes)}, "tz": lines[-1]}
        else:
            out[v] = {"from": {f: -1 for f in files}, "tz": "+0000",
                      "error": text.strip()[:120] or f"exit {code}"}
    return out


def sections(text: str) -> dict[str, tuple[int, int, list[str]]]:
    """PY_READ's output -> file: (from, size, lines)."""
    out, lines, i = {}, text.split("\n"), 0
    while i < len(lines):
        m = SECTION.fullmatch(lines[i].strip())
        if not m:
            i += 1
            continue
        n = int(m.group(4))
        out[m.group(1)] = (int(m.group(2)), int(m.group(3)), lines[i + 1:i + 1 + n])
        i += 1 + n
    return out


def collect(G, start: dict[str, dict], path: Path, run=_run_all) -> dict:
    """Copy what each router logged since its marks into one tagged file.

    A log that shrank since its mark (the lab was redeployed) is read from
    its beginning, and its header says so. Returns line counts and problems.
    """
    files = log_files()
    cmds = {}
    for v in sorted(G):
        frm = start.get(v, {}).get("from", {})
        args = []
        for f in files:
            args += [f, str(max(frm.get(f, 0), 0))]
        cmds[v] = ["docker", "exec", _container(v), "python3", "-c", PY_READ, *args]
    got = run(cmds)
    out_lines, counts, problems = [], {}, []
    for v in sorted(G):
        code, text = got.get(v, (1, ""))
        mark = start.get(v, {})
        if mark.get("error"):
            problems.append(f"{v}: mark failed ({mark['error']})")
        secs = sections(text) if code == 0 else {}
        if code != 0:
            problems.append(f"{v}: logs not read ({text.strip()[:80] or f'exit {code}'})")
        counts[v] = 0
        for f in files:
            sec = secs.get(f)
            status = "ok"
            if sec is None:
                status, sec = "error", (-1, -1, [])
                if code == 0:
                    problems.append(f"{v}: {f} not read")
            elif sec[1] < 0:
                status = "missing"
                problems.append(f"{v}: {f} does not exist")
            elif mark.get("from", {}).get(f, -1) >= 0 and sec[0] != mark["from"][f]:
                status = "reset"
                problems.append(f"{v}: {f} shorter than its mark, read from the start")
            out_lines.append(f"#!frrlog node={v} file={f} from={sec[0]} size={sec[1]} "
                             f"tz={mark.get('tz', '+0000')} status={status}")
            out_lines += [f"{v}\t{x}" for x in sec[2]]
            counts[v] += len(sec[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out_lines) + "\n")
    return {"lines": sum(counts.values()), "per_router": counts, "problems": problems}


# --- report ---------------------------------------------------------------------

def fmt_ms(us):
    if us is None:
        return "-"
    sign = "-" if us < 0 else "+"
    us = abs(us)
    return f"{sign}{us // 1000}.{us % 1000:03d}"


_MASKS = ((re.compile(r"0x[0-9a-f]+"), "0x_"),
          (re.compile(r"[0-9a-f]{4}\.[0-9a-f]{4}\.[0-9a-f]{4}(\.[0-9a-f]{2}-[0-9a-f]{2})?"), "SYSID"),
          (re.compile(r"[0-9a-fA-F:.]*:[0-9a-fA-F:.]*(/\d+)?|\d+\.\d+\.\d+\.\d+(/\d+)?"), "ADDR"),
          (re.compile(r"\b\d+\b"), "N"))


def shape(msg: str) -> str:
    """A message with its pointers, IDs, addresses and numbers masked, so
    that lines of one kind count together."""
    for rx, rep in _MASKS:
        msg = rx.sub(rep, msg)
    return msg


def shapes(entries, top: int = 15) -> list[tuple[int, str, str]]:
    """The most common (daemon, message shape) pairs: how a log's lines are
    spread over its daemons, and which messages the parser does not read."""
    counts: dict[tuple[str, str], int] = {}
    for e in entries:
        key = (e.daemon, e.kind if e.kind != "other" else "other: " + shape(e.msg)[:90])
        counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    return [(n, d, k) for (d, k), n in ranked]


def summary(p: Parse) -> str:
    kinds, daemons = {}, {}
    for e in p.entries:
        kinds[e.kind] = kinds.get(e.kind, 0) + 1
        daemons[e.daemon] = daemons.get(e.daemon, 0) + 1
    shown = "  ".join(f"{k} {kinds[k]}" for k in sorted(kinds))
    by_daemon = "  ".join(f"{d} {daemons[d]}" for d in sorted(daemons))
    return (f"lines {p.n_lines}  entries {len(p.entries)} ({shown}; by daemon {by_daemon})  headers "
            f"{len(p.header_lines)}  imprecise {len(p.imprecise)}  continuations "
            f"{len(p.continuations)}  blank {len(p.blanks)}  unparsed {len(p.unparsed)}"
            f"  balanced {p.balanced()}")


def main(argv=None) -> int:
    import capture_parse as CP
    import topology as T
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("frr", help="capture/<failure>/<trial>.frr")
    ap.add_argument("--failure", help="default: the capture directory's name")
    ap.add_argument("--shapes", type=int, default=0, metavar="N",
                    help="also print the N most common message shapes")
    ap.add_argument("--trace", action="append", default=[], metavar="NODE[:TEXT]",
                    help="print NODE's messages (those containing TEXT) from 1 ms "
                         "before t0 to --window ms after it; may be repeated")
    ap.add_argument("--window", type=float, default=300.0, metavar="MS")
    args = ap.parse_args(argv)
    path = Path(args.frr)
    failure = args.failure or path.parent.name
    G = T.load_graph()

    p = parse_lines(path.read_text().splitlines(keepends=True))
    print(summary(p))
    for n, daemon, kind in shapes(p.entries, args.shapes) if args.shapes else ():
        print(f"  {n:5}  {daemon:6} {kind}")
    for n, line in (p.imprecise + p.unparsed)[:5]:
        print(f"  line {n}: {line[:140]}")
    for key, h in sorted(p.headers.items()):
        if h.get("status") != "ok" or h.get("tz") != "+0000":
            print(f"  header {' '.join(key)}: {h}")

    log = path.with_suffix(".log")
    cap = CP.parse_lines(log.read_text().splitlines(keepends=True))
    s, _ = failure.split("-")
    t0 = CP.find_t0(cap.events, s, failed_interface(G, failure))
    x = episode(G, p.entries, failure, t0.t_us)
    print(f"t0 {t0.node} {x['iface']} (capture line {t0.lineno}); times in ms after t0")
    for spec in args.trace:
        node, _, text = spec.partition(":")
        node = node.upper()
        lo, hi = t0.t_us - 1000, t0.t_us + int(args.window * 1000)
        rows = [(e.t_us, 1, e.daemon, e.msg) for e in p.entries
                if e.node == node and (not text or text in e.msg) and lo <= e.t_us <= hi]
        rows += [(ev.t_us, 0, "KERNEL", ev.raw.split("] ", 1)[-1]) for ev in cap.events
                 if ev.node == node and (not text or text in ev.raw) and lo <= ev.t_us <= hi]
        print(f"  trace {node}{' containing ' + repr(text) if text else ''}:")
        for t_us, _, who, msg in sorted(rows):
            print(f"    {fmt_ms(t_us - t0.t_us):>10}  {who:6} {msg[:150]}")
    for e, r in x["endpoints"].items():
        print(f"  {e}  adjacency down {fmt_ms(r['adj_down_us'] - t0.t_us if r['adj_down_us'] else None)}"
              f"  rebuilt {fmt_ms(r['regen_us'] - t0.t_us if r['regen_us'] else None)}"
              f"  sent {fmt_ms(r['origination_us'] - t0.t_us if r['origination_us'] else None)}"
              f"  seq {r['seq'] if r['seq'] is not None else '-'}")
        for ts, text in r["sched"][:4]:
            print(f"      {fmt_ms(ts - t0.t_us)}  {text[:100]}")
    for v, r in x["receipts"].items():
        if r is None:
            print(f"  {v}  no receipt")
            continue
        print(f"  {v}  receipt {fmt_ms(r['t_us'] - t0.t_us)} from {r['from']} on {r['iface']}"
              f"  reflood {fmt_ms(r['reflood_us'] - r['t_us'] if r['reflood_us'] else None)}")
    for problem in x["problems"]:
        print(f"  PROBLEM {problem}")
    ok = p.balanced() and not p.unparsed and not p.imprecise and not x["problems"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
