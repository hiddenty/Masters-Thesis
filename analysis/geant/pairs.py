import sys, itertools, topohub, networkx as nx

def load(name):
    g = topohub.get(name)
    G = nx.Graph()
    for n in g['nodes']:
        G.add_node(n['id'], name=n.get('name'))
    for e in g['edges']:
        w = max(1, round(e['dist'] / 10))
        G.add_edge(e['source'], e['target'], weight=w)
    return G

def next_hops(G, d):
    """Next hop of every router towards d; None if unreachable. Also flags ties."""
    dist = nx.single_source_dijkstra_path_length(G, d, weight='weight')
    nh, ties = {}, 0
    for v in G.nodes:
        if v == d or v not in dist:
            continue
        cands = [u for u in G.neighbors(v) if u in dist and G[v][u]['weight'] + dist[u] == dist[v]]
        if len(cands) > 1:
            ties += 1
        nh[v] = min(cands)
    return nh, ties

def analyse(name):
    G = load(name)
    N, E = G.number_of_nodes(), G.number_of_edges()
    combos = loop_combos = 0
    local = remote = 0
    remote_far = 0          # remote pairs whose routers are not both one hop from an end of the failed link
    ties_pre = ties_post = 0
    movers_max = 0
    per_failure = []
    for (s, t) in G.edges:
        H = G.copy(); H.remove_edge(s, t)
        if not nx.is_connected(H):
            per_failure.append(((s, t), None)); continue
        f_local = f_remote = 0
        for d in G.nodes:
            pre, tp = next_hops(G, d); post, tq = next_hops(H, d)
            ties_pre += tp; ties_post += tq
            combos += 1
            movers = [v for v in pre if pre[v] != post[v]]
            movers_max = max(movers_max, len(movers))
            plr = {v for v in (s, t) if v in pre and pre[v] in (s, t) and {v, pre[v]} == {s, t}}
            pairs = [(u, v) for u in movers for v in movers
                     if post[u] == v and pre.get(v) == u]
            if pairs:
                loop_combos += 1
            for (u, v) in pairs:
                if u in plr:
                    local += 1; f_local += 1
                else:
                    remote += 1; f_remote += 1
                    near = lambda x: x in (s, t) or s in G[x] or t in G[x]
                    if not (near(u) and near(v)):
                        remote_far += 1
        per_failure.append(((s, t), (f_local, f_remote)))
    nfail = sum(1 for _, x in per_failure if x is not None)
    print(f"{name}: {N} routers, {E} links, {nfail} single-link failures that keep the graph connected")
    print(f"  (failure, destination) combos: {combos}; with at least one loop pair: {loop_combos}")
    print(f"  loop pairs: {local} local (u = PLR), {remote} remote; remote pairs not adjacent to the failure: {remote_far}")
    print(f"  shortest-path ties: {ties_pre} before failures (summed over failures), {ties_post} after")
    print(f"  most movers for one (failure, destination): {movers_max}")
    fails_with_remote = sum(1 for _, x in per_failure if x and x[1] > 0)
    print(f"  failures with at least one remote pair: {fails_with_remote} of {nfail}")

for n in sys.argv[1:]:
    analyse(n)
