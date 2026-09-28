"""Step 8 of the Phase 3 parse guide: cross-check the capture_parse walk
against the O2 mixed-forwarding code (src/mixed.py) on the DNVR-KSCY pilot.

Every interval between consecutive locator installs is judged twice on the
same observed state: once by the walk in capture_parse, once by walking
mixed.mixed_graph(). The comparison covers the verdict (drop, loop,
delivered), the loop's members, and every router's next hop.

O2's Definition 1 places both seeds in A, so an interval is inside the model
only once every seed whose next hop toward the destination changes has
installed. Earlier intervals are listed as outside the model and not
compared; they are the level-0 cases.

Run from the repository root:

    python step8_crosscheck.py
"""
import ipaddress
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import mixed as M  # noqa: E402
import topology as T  # noqa: E402
from capture_parse import (_walk, failed_subnet, find_t0, fmt_ms,  # noqa: E402
                           installs, next_hops, parse_lines)

WEIGHT = "weight"
FAILURE = "DNVR-KSCY"
FAILING_NODE, FAILED_IFACE = "DNVR", "eth6"
CAPTURE = ROOT / "capture" / "pilot-2026-09-25-DNVR-KSCY"
SEGMENTS = [("A", "SNVA", "KSCY", "fc00:0:6::/48"),   # DPI -> NAT, tenant A
            ("B", "SNVA", "IPLS", "fc00:0:5::/48")]   # DPI -> NAT, tenant B


def seeds():
    try:
        _, _, s, t = M._graphs(FAILURE)
    except Exception as exc:
        sys.exit(f"mixed._graphs({FAILURE!r}) failed with {type(exc).__name__}: {exc}\n"
                 f"  set FAILURE at the top of this file to the format mixed.py expects")
    return frozenset((s, t))


def o2_walk(mg, src, dst):
    seen, v = [], src
    while v != dst:
        if v in seen:
            return "loop", tuple(seen[seen.index(v):])
        seen.append(v)
        nxt = mg.get(v)
        if nxt is None:
            return "stuck", v
        v = nxt
    return "delivered", None


def label(verdict):
    kind, detail = verdict
    if kind == "loop":
        return f"loop {','.join(detail)}"
    return f"{kind} {detail}" if detail else kind


def same(ours, theirs):
    if ours[0] != theirs[0]:
        return False
    return ours[0] != "loop" or frozenset(ours[1]) == frozenset(theirs[1])


def main():
    S = seeds()
    G = T.load_graph()
    G_post = G.copy()
    G_post.remove_edge(*S)
    failed = frozenset(S)
    agree = disagree = outside = 0

    for trial in ("000", "001"):
        with open(CAPTURE / f"{trial}.log") as fh:
            p = parse_lines(fh.readlines())
        t0 = find_t0(p.events, FAILING_NODE, FAILED_IFACE)
        subnet = failed_subnet(p.events, t0, FAILING_NODE, FAILED_IFACE)
        inst = installs(p.events, t0.t_us, exclude=[subnet] if subnet else [])
        t_end = t0.t_us + 400_000

        for tenant, src, dst, loc in SEGMENTS:
            pfx = ipaddress.IPv6Network(loc)
            t_inst = {n: evs[0].t_us for (n, q), evs in inst.items() if q == pfx}
            pre, post = next_hops(G, dst, WEIGHT), next_hops(G_post, dst, WEIGHT)
            gating = {s for s in S if s != dst and pre[s] != post[s]}
            cuts = sorted({t0.t_us, t_end} | {t for t in t_inst.values() if t0.t_us < t < t_end})
            print(f"\ntrial {trial} tenant {tenant} ({src} -> {dst}, {loc})")

            for ta, tb in zip(cuts, cuts[1:]):
                span = (f"{'+' + fmt_ms(ta - t0.t_us):>9} to "
                        f"{'+' + fmt_ms(tb - t0.t_us):>9}")
                ours = _walk(src, dst, ta, pre, post, t_inst, failed)
                installed = frozenset(u for u, t in t_inst.items() if t <= ta)
                if not gating <= installed:
                    outside += 1
                    missing = ", ".join(sorted(gating - installed))
                    print(f"  {span}  {label(ours):<16}  outside the model ({missing} not installed)")
                    continue
                A = installed | S
                try:
                    mg = M.mixed_graph(FAILURE, A, dst)
                except Exception as exc:
                    disagree += 1
                    print(f"  {span}  {label(ours):<16}  O2 raised {type(exc).__name__}: {exc}")
                    continue
                theirs = o2_walk(mg, src, dst)
                ours_state = {u: (post[u] if u in A else pre[u]) for u in G.nodes if u != dst}
                diff = sorted(u for u, nh in ours_state.items() if mg.get(u) != nh)
                if same(ours, theirs) and not diff:
                    agree += 1
                    verdict = "O2 agrees"
                else:
                    disagree += 1
                    verdict = f"O2 says {label(theirs)}"
                    if diff:
                        verdict += f"; next hops differ at {', '.join(diff)}"
                print(f"  {span}  {label(ours):<16}  {verdict}")

    print(f"\ninside the model: {agree + disagree} intervals, {agree} agree, {disagree} disagree")
    print(f"outside the model (a gating seed not yet installed): {outside} intervals")
    return 0 if disagree == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
