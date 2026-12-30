"""Supervised synthesis for single-address, two-phase comparison streams.

No inference-side encoding. Fit accepts only the input byte tape and train
labels. Incompatibility is reported, not repaired by consulting evaluation data.
"""
import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path
import time

import numpy as np


class Unsupported(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise Unsupported(reason)


def identify(x, y, bin_ticks):
    n, t, channels = x.shape
    active = x != 0
    # Infer the longest suffix with exactly one fixed receiving channel per row.
    q = x[:, -1].argmax(axis=1)
    expect = np.arange(channels) == q[:, None]
    different = np.flatnonzero(np.any(active != expect[:, None, :], axis=(0, 2)))
    need(len(different), 'no unambiguous prefix')
    onset = int(different[-1] + 1)
    need(onset < t, 'non-singleton suffix')
    levels = np.unique(x[active])
    need(len(levels) == 2, 'require two nonzero signal levels')
    lo, hi = map(int, levels)
    end = x[np.arange(n), :, q][:, onset:]
    changes = np.flatnonzero(np.any(end[:, 1:] != end[:, :-1], axis=0)) + 1
    need(len(changes) == 1 and np.all(end[:, 0] != end[:, -1]), 'two opposite query phases')
    switch = onset + int(changes[0])
    # The latest complete bin in each phase maximizes the delivery deadline.
    left, right = switch // bin_ticks - 1, t // bin_ticks - 1
    delay = min(left * bin_ticks - onset, right * bin_ticks - switch) - 1
    need(delay >= 0, 'no complete settled bin in both phases')
    # Identify each episode from the data, including the minimum stable prefix.
    prefix = active[:, :onset, :]
    seen = prefix.any(1)
    start = prefix.argmax(1)
    first = np.take_along_axis(x, start[:, None, :], axis=1)[:, 0, :]
    duration = np.zeros_like(start)
    for j in range(onset):
        duration += (start + duration == j) & (x[:, j, :] == first) & seen
    writes = np.flatnonzero(seen.any(0))
    need(len(writes) and np.all(np.isin(y, [0, 1])), 'empty or nonbinary data')
    relation = {}
    for key in np.unique(q):
        rows = q == key
        b = end[rows, 0] == hi
        candidates = []
        for source in writes[seen[rows][:, writes].all(0)]:
            a = first[rows, source] == hi
            # Recover the complete two-argument table. No row ordering assumed.
            code = a.astype(int) * 2 + b
            table = [np.unique(y[rows][code == j]) for j in range(4)]
            if not all(len(v) == 1 for v in table):
                continue
            s = 2 * np.array([int(v[0]) for v in table]) - 1
            # Walsh expansion. A pure interaction has no offset or main effects.
            if s.sum() or s[0] + s[1] or s[0] + s[2]:
                continue
            candidates.append((int(source), int(s[2])))
        need(len(candidates) == 1, ('not uniquely identifiable', int(key), candidates))
        relation[int(key)] = candidates[0]
    signs, away = {}, {}
    for key, (source, sign) in relation.items():
        need(signs.setdefault(source, sign) == sign, 'different contrast orientation at one site')
        if key != source:
            need(key not in writes and source not in away, 'this circuit requires disjoint external keys')
            away[source] = key
    need(set(writes) == set(signs), 'write channel without questions')
    return dict(low=lo, high=hi, onset=onset, switch=switch, left=left, right=right,
                delay=delay, signs=signs, away=away,
                stable={int(i): int(duration[seen[:, i], i].min()) for i in writes})


def table(d, name):
    with (d / (name+'.csv')).open() as f:
        for row in csv.DictReader(f):
            yield {k: int(v) for k, v in row.items()}


class Fabric:
    def __init__(self, folder):
        with (folder/'meta.csv').open() as f:
            self.m = {v['key']: int(v['value']) for v in csv.DictReader(f)}
        self.r = {v['roi']: v for v in table(folder, 'regions')}
        self.tiles, self.pairs = defaultdict(list), defaultdict(list)
        for name, dest in [('tiles', self.tiles), ('pairs', self.pairs)]:
            for row in table(folder, name):
                dest[row['roi']].append(row)
        self.links = defaultdict(dict)
        self.out = defaultdict(set)
        for e in table(folder, 'edges'):
            self.links[e['dst']][e['src']] = e
            self.out[e['src']].add(e['dst'])
        m = self.m
        self.site = {j: j*m['regions']//m['bands'] for j in range(m['bands'])}
        # Native clipped integer projection, minimum 1 on each physical edge.
        budget = ((1 << 10) - 1) // m['portal_lanes']
        self.boost = {}
        for dest, row in self.links.items():
            self.boost[dest] = min(8, budget + 1 - len(row)) if all(
                e['writable'] for e in row.values()) else 1
        need(m['classes'] == 2 and min(self.boost.values()) >= 1, 'binary checkpoint layout')

    simultaneous = 1

    def interference(self, group_totals):
        # The sum of the largest q path envelopes. Their physical peaks
        # need not all occur in one tick, so this is a sufficient condition.
        if self.simultaneous == 1:
            return max(group_totals, default=0)
        return sum(sorted(group_totals, reverse=True)[:self.simultaneous])

    def closure(self, paths):
        """Least integral pulse sizes for bounded simultaneous broadcast isolation.

        The predecessor of v must beat the simultaneous nuisance from
        any allowed subset of paths, including its own without that source.
        A partial path has a receiver at its last site, but no sender there.
        """
        send = {u: (j, v) for j, p in enumerate(paths) for u, v in zip(p, p[1:])}
        pred = {v: u for u, (j, v) in send.items()}
        if len(send) != sum(len(p)-1 for p in paths) or len(pred) != len(send):
            return None
        deps = defaultdict(list)
        for u, (j, v) in send.items():
            groups = defaultdict(list)
            for z in self.links[v]:
                if z in send and z != u:
                    groups[send[z][0]].append(z)
                    deps[z].append(u)
            pred[v] = list(groups.values())
        sizes = dict.fromkeys(send, 1)
        todo = deque(send)
        pending = set(send)
        while todo:
            u = todo.popleft()
            pending.remove(u)
            v = send[u][1]
            spill = self.interference(sum(sizes[z] for z in g) for g in pred[v])
            required = 1 + spill // self.boost[v]
            if required > self.m['portal_lanes']:
                return None
            if required > sizes[u]:
                sizes[u] = required
                for a in deps[u]:
                    if a not in pending:
                        todo.append(a)
                        pending.add(a)
        worst = {}
        for u, (_, v) in send.items():
            worst[v] = self.interference(sum(sizes[z] for z in g) for g in pred[v])
        return sizes, worst

    def distances(self, target, forbidden, depth):
        d, q = {target: 0}, deque([target])
        while q:
            v = q.popleft()
            if d[v] == depth:
                continue
            for u in self.links[v]:
                if u not in d and u not in forbidden:
                    d[u] = d[v]+1
                    q.append(u)
        return d

    def place(self, task, *, allowed=None):
        # Fixed input sites, even for requests that cannot be placed.
        banks = {self.site[i] for i in task['signs']}
        pending = {self.site[k]: self.site[i] for i, k in task['away'].items()}
        blocked = banks | set(pending)
        if allowed is not None:
            blocked |= set(self.r) - set(allowed)
        deadline = task['delay']
        paths, reason = [], {}
        while pending:
            pool = []
            to_remove = []
            for start, dest in pending.items():
                d = self.distances(dest, blocked-{start, dest}, deadline)
                if start not in d:
                    to_remove.append(start)
                    reason[start] = 'no free path within the delivery window'
                    continue
                # Admit the tightest deadline slack first. Fewer candidate
                # predecessors and smaller gain leave less room for noise.
                options = len(set(self.links[dest]) - (blocked-{start}))
                pool.append(((deadline-d[start], options, self.boost[dest], start), start, dest, d))
            for start in to_remove:
                del pending[start]
            if not pool:
                break
            _, start, dest, d = min(pool)
            del pending[start]
            # Iterative deepening over simple paths. A failing prefix can
            # never be repaired by more emitters with positive edge weights.
            def extend(path, depth):
                u = path[-1]
                if u == dest:
                    if self.closure(paths+[path]) is not None:
                        return path
                    return None
                options = [z for z in self.out[u] if z in d and z not in path
                           and d[z] <= depth-1 and (z == dest or z not in blocked)]
                for z in sorted(options, key=lambda a: (d[a], -self.boost[a], len(self.links[a]), a)):
                    child = path+[z]
                    if depth > d[start] and self.closure(paths+[child]) is None:
                        continue
                    p = extend(child, depth-1)
                    if p is not None:
                        return p
                return None
            for depth in range(d[start], deadline+1):
                result = extend([start], depth)
                if result is not None:
                    paths.append(result)
                    blocked.update(result)
                    break
            else:
                reason[start] = 'no isolated continuation for this greedy placement'
        sizes, worst = self.closure(paths)
        return paths, sizes, worst, reason

# Physical bounds in the original checkpoint. The threshold and the
# couplings below use the same 1/2 excitation limit. Alternating halves
# leave room for a read signal and a disjoint strong recurrent signal.
W = 0.5
I = W/2
MIN_GAIN, MAX_GAIN = 0.125, 4.0
UNIT = 1 / 2048
LOW_BIAS = -1.0


def half(x):
    return float(np.float16(x))


def mid(a, b):
    need(a < b, ('nonpositive gap', a, b))
    return (a + b)/2


def gate_bias(lower, upper, shift=0.0):
    """Choose a stored fp16 bias separating lower and upper after shift."""
    b = half(W - shift - mid(lower, upper))
    need(half(half(b+shift)+lower) < W <= half(half(b+shift)+upper),
         ('no rounded separation', b, shift, lower, upper))
    return b


def offset(r, c):
    # C fragment exported in the lane order of tensor_cell_offset.
    return (2*(r//8) + c%2)*32 + 4*(r%8) + c//2


def compile_weights(a, task, assignment):
    paths, sizes, worst, missing = assignment
    m = a.m
    p = np.zeros(m['parameters'], dtype='<f4')
    p[m['theta']:m['leak']] = W
    p[m['incoming_gain']:m['input_gain']] = MIN_GAIN
    # 1/2, 1/4 and their negatives fit signed quantization without clipping.
    p[m['steps']:m['edges']] = W / (1 << 6)
    p[m['edges']:] = 1
    for items in a.tiles.values():
        for it in items:
            b = it['first_bias']
            p[b:b+m['tile_cells']] = LOW_BIAS
    for items in a.pairs.values():
        for it in items:
            b = it['first_bias']
            p[b:b+m['pair_cells']] = LOW_BIAS
    parent = {v: u for route in paths for u, v in zip(route, route[1:])}
    ports = {v: k for k, v in a.site.items()}
    ratio = np.log1p(task['high']) / np.log1p(task['low'])
    need(ratio > 1, 'levels not separated')
    # All native edge slots are present. Exactly one designated edge per
    # receiving row can be raised above 1, within the descriptor budget.
    for v, u in parent.items():
        p[a.links[v][u]['weight']] = a.boost[v]
    def stimulus(k, high):
        p[m['input_gain']+k] = high / np.log1p(task['high'])
        gain = float(p[m['input_gain']+k])
        need(0 < gain <= 2, 'input gain bounds')
        return [half(gain*np.log1p(j)) for j in (task['low'],task['high'])]
    def bounds(v, gain):
        # Products are evaluated as in packed regional current on the GPU.
        return [half(half(gain)*half(i*UNIT)) for i in
                (worst[v], a.boost[v]*sizes[parent[v]])]
    def weak(v):
        return a.interference(sum(sizes[u] for u in route[:-1] if u in a.links[v])
                              for route in paths)
    for v, count in sizes.items():
        if v in parent:
            p[m['incoming_gain']+v] = MAX_GAIN
            floor, ceiling = bounds(v, MAX_GAIN)
        else:
            # Question sources are not already embedded in any other path.
            low, ceiling = stimulus(ports[v], I)
            floor = half(low + MIN_GAIN*weak(v)*UNIT)
        b = a.pairs[v][0]['first_bias']
        p[b:b+count] = gate_bias(floor, ceiling)

    certificate = []
    for band, sign in task['signs'].items():
        v = a.site[band]
        t, pairs = a.tiles[v], a.pairs[v]
        n = len(t)
        need(n >= 4 and len(pairs) >= 2 and n <= task['stable'][band],
             ('local feedback ring delay', v, n, task['stable'][band]))
        need(t[0]['return_cell1'] == pairs[1]['first_cell'] and
             t[1]['first_cell'] + m['pair_cells'] == pairs[1]['input_cell1'],
             'unrecognized hybrid feedback alignment')
        # Center the local low level in the interval between leakage and
        # the pulse. Saturate the admissible gain before scaling direct drive.
        if v in parent:
            gain = min(MAX_GAIN, (I/ratio) / (UNIT*mid(worst[v], a.boost[v]*sizes[parent[v]])))
            need(gain >= MIN_GAIN, 'regional gain bounds')
            p[m['incoming_gain']+v] = gain
            leak, pulse = bounds(v, p[m['incoming_gain']+v])
            low, high = stimulus(band, min(I, ratio*mid(leak,pulse)))
            high_min = min(high, pulse)
            high_max = max(high, half(half(gain)*UNIT*(worst[v]+a.boost[v]*sizes[parent[v]])))
        else:
            low, high = stimulus(band, I)
            leak, pulse = half(MIN_GAIN*weak(v)*UNIT), None
            high_min = high_max = high
        need(leak < low < high_min <= high_max <= I, ('activation order',v,leak,low,high_min,high_max))
        def bias(tile, r, c, b):
            i = t[tile]['first_bias']+offset(r,c)
            need(p[i] == LOW_BIAS, ('shared bias',v,tile,r,c))
            p[i] = b
        def syn(tile, r, k, w):
            i = t[tile]['first_weight']+16*r+k
            need(p[i] in (0, w), ('shared coefficient',v,tile,r,k))
            p[i] = w
        def latch(r, c, b, close):
            bias(0,r,c,b)
            pair = pairs[1]
            i = offset(r,c) - m['pair_cells']
            ix = pair['first_weight'] + i + (i//m['lanes'])*m['lanes']
            p[ix] = W
            p[pair['first_return']+i] = W
            p[pair['first_bias']+i] = b
            if close:
                p[ix+m['lanes']] = -I
                syn(0,r,8+c,-I)
                need(half(half(b-I)+high_max)<W and half(half(b+W)-I)>=W,
                     'lock must prevent new writes without resetting the old one')
        # Presence P and content M. Each simultaneously excites its matching
        # Tensor and CUDA cells. A stable spike pair needs no residual voltage.
        latch(8,0,gate_bias(leak,low),False)
        latch(9,1,gate_bias(low,high),True)
        # Transport P,M around the native, transposing Tensor ring. Tile 2
        # moves both signals into row nine, keeping their columns distinct.
        wire = gate_bias(high_max,W)
        for tile in range(n-1,1,-1):
            rp = 9 if tile == 2 else 8
            for row, col in ((rp,0),(9,1)):
                bias(tile,row,col,wire)
                syn(tile,row,8+col,W)
        bias(1,9,1,wire)
        syn(1,9,8,W)
        bias(1,1,1,wire)
        syn(1,1,9,W)
        # An H sensor contributes +1 on high. Two tonic cells subtract
        # two on delayed H. Two M-gated cells add two on high iff M.
        # The two settled counts thus differ by exactly one spike/tick.
        bias(1,0,0,gate_bias(low,high_min))
        for row in (0,1):
            bias(0,row,0,W+I/2)
            syn(0,row,0,-W)
        for row in (2,3):
            bias(0,row,1,gate_bias(low,high_min,I))
            syn(0,row,1,I)
        # The only inference head is the public two-class affine readout.
        # Normalization is 8 / (cells * bin_ticks). Unit margin for a
        # one-spike-per-tick change, orientation fitted by the target table.
        scale = sign*a.r[v]['cells']/8
        for i, value in ((task['left'],-scale),(task['right'],scale)):
            p[m['readout']+m['width']+i*m['regions']+v] = value
        certificate.append(dict(band=band,region=v,tiles=n,leak=leak,low=low,high=high,
                                pulse=pulse,upper=high_max,sign=sign))
    return p, certificate


def fit(folder, data, name):
    start = time.perf_counter()
    a = Fabric(folder)
    m = a.m
    with (data/'train.csv').open() as f:
        y = np.array([int(v['target']) for v in csv.DictReader(f)])
    x = np.memmap(data/'train.u8', mode='r', dtype='u1',
                  shape=(len(y),m['ticks'],m['bands']))
    task = identify(x, y, m['bin_ticks'])
    learned = time.perf_counter()
    paths, sizes, spill, missing = placement = a.place(task)
    routed = time.perf_counter()
    p, cert = compile_weights(a, task, placement)
    done = time.perf_counter()
    info = dict(task=task, paths=paths, sizes=sizes, max_spill=spill, missing=missing,
                certificate=cert, phases_ms=dict(identify=1000*(learned-start),
                routes=1000*(routed-learned), synthesis=1000*(done-routed)),
                trained=len(y), parameters=len(p), nonzero=int(np.count_nonzero(p)))
    out = data/name
    out.mkdir(exist_ok=False)
    (out/'fit.json').write_text(json.dumps(info,indent=2)+'\n')
    p.tofile(out/'weights.f32le')
    print('FITTED',name,'sites',len(cert),'paths',len(paths),'unrouted',len(missing),
          'emitters',len(sizes),'portal_cells',sum(sizes.values()),'longest',
          max((len(z)-1 for z in paths),default=0),'times_ms',info['phases_ms'],flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('layout',type=Path)
    ap.add_argument('data',type=Path)
    ap.add_argument('name')
    opt = ap.parse_args()
    fit(opt.layout,opt.data,opt.name)
