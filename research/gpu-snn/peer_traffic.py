"""Link-by-link bit bounds for one tick of the public SNN exchange study.

Reads the measurement's graph and assignments. Nothing here changes GPU
execution. Distinguish restoring each labeled bit from restoring only the
pre-normalization integer inputs to all destination regions.
"""
import argparse
import collections
import csv
import re
import sys


def topology(filename):
    with open(filename, encoding="ascii") as f:
        key = f.readline()
    m = re.search(r"/([1-9]\d*):(?=\d+/\d+:)", key)
    if m is None:
        raise ValueError("missing explicit routing identity")
    sheets, pos = int(m[1]), m.end()
    item = re.compile(r"(\d+)/(\d+):((?:\d+,)*)\.")
    warps, incoming = [], []
    while (m := item.match(key, pos)):
        warps.append(int(m[1]))
        incoming.append([int(v) for v in m[3].split(",") if v])
        pos = m.end()
    if not incoming or len(incoming) % sheets or key[pos] != "/":
        raise ValueError("incomplete routing identity")
    base = len(incoming) // sheets
    stride = max(warps) + 1
    if any(s >= len(incoming) for row in incoming for s in row):
        raise ValueError("source out of range")
    return [(i // base) * stride + w for i, w in enumerate(warps)], incoming


def measurements(paths):
    seen = set()
    for filename in paths:
        cut = None
        with open(filename, newline="", encoding="ascii") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                if row[0] == "CUT":
                    if cut:
                        raise ValueError("incomplete split")
                    cut = tuple(map(int, row[1:5]))
                    shards, links = [], {}
                elif row[0] == "SHARD":
                    shards.append(tuple(map(int, row[1:4])))
                elif row[0] == "LINK":
                    a, b, n = map(int, row[1:4])
                    if n:
                        links[a, b] = n
                elif row[0] == "WIRES" and cut:
                    k, nw, peak, total = cut
                    who = [None] * nw
                    for i, lo, hi in shards:
                        if not (0 <= lo < hi <= nw) or any(x is not None for x in who[lo:hi]):
                            raise ValueError("overlapping or invalid shard")
                        who[lo:hi] = [i] * (hi - lo)
                    if len(set(who)) != k or None in who or sum(links.values()) != total:
                        raise ValueError("split accounting")
                    if tuple(who) not in seen:
                        yield peak, total, who, links
                        seen.add(tuple(who))
                    cut = None
        if cut:
            raise ValueError("unfinished assignment")


def rank_mod_two(columns):
    pivot = {}
    for col in columns:
        x = sum(1 << t for t, m in col.items() if m & 1)
        while x:
            i = x.bit_length() - 1
            if i not in pivot:
                pivot[i] = x
                break
            x ^= pivot[i]
    return len(pivot)


def cover(groups, rows, p):
    """One source group or one destination sum per covered incidence.

    Integer-capacity Dinic. No recursion limit on augmenting paths. A
    residual minimum cut supplies an independently costed valid cover.
    """
    left = [(c, (p * n).bit_length()) for c, n in groups.items()]
    right = {t: (p * n).bit_length() for t, n in rows.items()}
    index = {t: i for i, t in enumerate(right, len(left) + 1)}
    end = len(left) + len(right) + 1
    capacity = [dict() for _ in range(end + 1)]

    def add(i, j, cost):
        capacity[i][j] = cost
        capacity[j][i] = 0

    inf = 1 + sum(cost for _, cost in left)
    for i, (column, cost) in enumerate(left, 1):
        add(0, i, cost)
        for t, _ in column:
            add(i, index[t], inf)
    for t, cost in right.items():
        add(index[t], end, cost)

    flow = 0
    while True:
        level = {0: 0}
        q = collections.deque([0])
        while q:
            i = q.popleft()
            for j, room in capacity[i].items():
                if room and j not in level:
                    level[j] = level[i] + 1
                    q.append(j)
        if end not in level:
            break
        adj = [[j for j, v in capacity[i].items() if v and level.get(j) == level.get(i, -2) + 1]
               for i in range(end + 1)]
        path = [0]
        while path:
            i = path[-1]
            if i == end:
                arcs = list(zip(path, path[1:]))
                delta = min(capacity[u][v] for u, v in arcs)
                flow += delta
                for u, v in arcs:
                    capacity[u][v] -= delta
                    capacity[v][u] += delta
                path = [0]
            elif not adj[i]:
                path.pop()
                if path:
                    adj[path[-1]].pop()
            elif not capacity[i][adj[i][-1]]:
                adj[i].pop()
            else:
                path.append(adj[i][-1])
    sent = {i for i in range(1, len(left) + 1) if i not in level}
    summed = {t for t, j in index.items() if j in level}
    if any(i not in sent and t not in summed for i, (c, _) in enumerate(left, 1) for t, _ in c):
        raise AssertionError("missing incidence")
    cost = sum(left[i - 1][1] for i in sent) + sum(right[t] for t in summed)
    if cost != flow:
        raise AssertionError("certificate mismatch")
    return cost, len(sent), len(summed)


def bounds(columns, p):
    rows = collections.Counter()
    for c in columns.values():
        rows.update(c)
    groups = collections.Counter(tuple(sorted(c.items())) for c in columns.values())
    rank = rank_mod_two(columns.values())
    n = len(columns)
    lo = ((p + 1) ** rank - 1).bit_length()
    hi, src, dst = cover(groups, rows, p)
    source_bits = p.bit_length() * n
    if not (lo <= hi <= source_bits <= n * p):
        raise AssertionError("contradictory bounds")
    return [len(rows), sum(rows.values()), n, len(groups), rank, 32 * n, p * n,
            source_bits, lo, hi, src, dst]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portals", required=True, type=int)
    parser.add_argument("activation")
    parser.add_argument("measurements", nargs="+")
    args = parser.parse_args()
    if not 0 < args.portals <= 32:
        parser.error("one nonempty 32-bit portal word required")
    warp, incoming = topology(args.activation)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("split,peak,total_words,source_gpu,target_gpu,targets,arcs,sources,"
                 "column_classes,rank2,word_bits,raster_bits,count_bits,"
                 "sum_lower_bits,sum_cover_bits,sent_groups,sent_row_sums".split(","))
    count = 0
    for peak, total, owner, links in measurements(args.measurements):
        if max(warp) + 1 != len(owner):
            raise ValueError("graph/measurement mismatch")
        count += 1
        pairs = {}
        for t, sources in enumerate(incoming):
            b = owner[warp[t]]
            for s in sources:
                a = owner[warp[s]]
                if a != b:
                    pairs.setdefault((a, b), {}).setdefault(s, collections.Counter())[t] += 1
        if {k: len(v) for k, v in pairs.items()} != links:
            raise ValueError("reconstructed peer labels differ from measured assignments")
        for (a, b), cols in sorted(pairs.items()):
            out.writerow([count, peak, total, a, b] + bounds(cols, args.portals))
    if not count:
        raise ValueError("no complete partitions")


if __name__ == "__main__":
    main()
