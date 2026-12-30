"""Exact replacement scores for a causal finite-state transducer. Standard library only.

All candidate occurrences of one key use the same alternative. Costs must support
exact addition/subtraction for exact comparisons. Caller owns the cost of making
the per-position tables. No state is carried across explicitly reset examples.
"""
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, localcontext
from operator import index


def compose(left, right):
    """Apply left, then right."""
    return tuple(right[x] for x in left)


class _Gaps:
    """Half-open interval products. Exploit permutations and overwrites if legal."""
    def __init__(self, maps, q):
        self.identity = tuple(range(q))
        self.fast = all(len(set(f)) in (1, q) for f in maps)
        if self.fast:
            self.perm, self.inv = [self.identity], [self.identity]
            self.reset, self.fill = [-1], [0]
            for i, f in enumerate(maps):
                reset = len(set(f)) == 1
                p = self.perm[-1] if reset else compose(self.perm[-1], f)
                inv = [0] * q
                for j, v in enumerate(p):
                    inv[v] = j
                self.perm.append(p)
                self.inv.append(tuple(inv))
                self.reset.append(i if reset else self.reset[-1])
                self.fill.append(f[0] if reset else self.fill[-1])
        else:
            n = self.n = 1 << (len(maps)-1).bit_length()
            tree = self.tree = [self.identity] * (2*n)
            tree[n:n+len(maps)] = maps
            for i in range(n-1, 0, -1):
                tree[i] = compose(tree[2*i], tree[2*i+1])

    def at(self, l, r, x):
        if self.fast:
            j = self.reset[r]
            if j >= l:
                l, x = j+1, self.fill[r]
            return self.perm[r][self.inv[l][x]]
        tree, l, r = self.tree, l+self.n, r+self.n
        right = []
        while l < r:
            if l & 1:
                x = tree[l][x]
                l += 1
            if r & 1:
                r -= 1
                right.append(r)
            l //= 2
            r //= 2
        for i in reversed(right):
            x = tree[i][x]
        return x


def all_deltas(keys, current, options, local, terminal, start=0):
    """local(t, option) -> (tuple of destinations, tuple of incoming costs).

    Returns (base loss, {(key, option): exact change}). A repeated address
    is a single parameter. Time-varying decoding is allowed. For multiple
    independent examples, add changes by (key, option) across examples.
    """
    q = len(terminal)
    if not 0 <= start < q:
        raise ValueError("invalid initial state")
    def read(t, a):
        f, c = local(t, a)
        f = tuple(map(index, f))
        if len(f) != q or len(c) != q or not all(0 <= v < q for v in f):
            raise ValueError("invalid state table")
        return f, tuple(c)
    occ = defaultdict(list)
    maps, costs = [], []
    for i, k in enumerate(keys):
        f, c = read(i, current[k])
        maps.append(f)
        costs.append(c)
        occ[k].append(i)
    gaps = _Gaps(maps, q)
    v = [None] * (len(maps)+1)
    v[-1] = tuple(terminal)
    for i in range(len(maps)-1, -1, -1):
        v[i] = tuple(c + v[i+1][s] for c, s in zip(costs[i], maps[i]))
    delta = {}
    for k, positions in occ.items():
        for a in options[k]:
            left, s, d = 0, start, 0
            for i in positions:
                u = gaps.at(left, i, s)
                f, c = read(i, a)
                s = f[u]
                d += c[u] + v[i+1][s] - v[i][u]
                left = i+1
            delta[k, a] = d
    return v[0][start], delta


def log_scores(width, n, bits=64):
    """Integer rewards for a correct class with m votes and a half-count floor.

    Use largest binary unit fitting endpoint and all partial accumulators.
    Python reference uses arbitrary-precision integers. The native path checks
    the bound. Rounding is part of the objective, not the probability law.
    """
    if width < 1 or n < 1 or bits < 2:
        raise ValueError("positive width and length, signed arithmetic required")
    limit = (1 << (bits-1)) - 1
    with localcontext() as ctx:
        ctx.prec = (bits + (2*width+1).bit_length() + n.bit_length()) * 2
        values = [Decimal(2*j+1).ln() for j in range(width+1)]
        # A running sum of future advantages between one replacement and
        # the old continuation telescopes. The decomposition may separate
        # local terms from future terms, see integer.md for the bound.
        scale = 1
        while 2*n*int((values[-1]*(scale*2)).to_integral_value()) <= limit:
            scale *= 2
        scores = tuple(int((z*scale).to_integral_value()) for z in values)
    if 2*n*scores[-1] > limit:
        raise OverflowError("increase score word width")
    return scale, scores


@dataclass(frozen=True)
class Rule:
    f: int
    o0: int
    o1: int

    def advance(self, s):
        return (self.f >> s) & 1

    def emit(self, s):
        return self.o1 if s else self.o0


def best_rewrites(keys, labels, weight, rules, starts=()):
    """Best replacement of each binary-state rule, returning reward increases.

    weight[t] is the nonnegative marginal reward of one correct emission for
    this cell, with all other cells held fixed. starts are positions reset
    before reading. A zero weight masks supervision but keeps the transition.
    A tie preserves a current choice, then uses increasing integer order.
    """
    n = len(keys)
    if len(labels) != n or len(weight) != n or any(w < 0 for w in weight):
        raise ValueError("inconsistent evidence")
    starts = set(starts)
    if any(i < 0 or i >= n for i in starts):
        raise ValueError("reset outside sequence")
    # D[t] = base suffix reward entering time t in state 1 minus state 0.
    D = [0] * (n+1)
    for i in range(n-1, -1, -1):
        p, y = rules[keys[i]], labels[i]
        D[i] = ((int(p.o1 == y)-int(p.o0 == y))*weight[i]
                + (p.advance(1)-p.advance(0))*D[i+1])
        if i in starts:
            D[i] = 0

    occurrences = defaultdict(list)
    s, reset = 0, -1
    for i, k in enumerate(keys):
        if i in starts:
            reset, s = i, 0
        occurrences[k].append((i, s, reset))
        p = rules[k]
        s = p.advance(s)
        if p.f in (0, 3):
            reset = i
    ans = {}
    for k, pos in occurrences.items():
        old = rules[k]
        best = (0, old)
        for f in range(4):
            hist = [defaultdict(int), defaultdict(int)]
            prev, flip, offset = -1, 0, 0
            for i, s, reset in pos:
                u = s ^ (flip if prev >= reset else 0)
                v = (f >> u) & 1
                hist[u][labels[i]] += weight[i]
                offset += (v-old.advance(u))*D[i+1] - int(old.emit(u) == labels[i])*weight[i]
                prev, flip = i, v ^ old.advance(s)
            out = []
            for b in (0, 1):
                same = old.emit(b)
                h = hist[b]
                h[same] += 0
                z = min(h, key=lambda x: (-h[x], x != same, x))
                offset += h[z]
                out.append(z)
            candidate = Rule(f, *out)
            if offset > best[0] or (offset == best[0] > 0 and f == old.f):
                best = (offset, candidate)
        ans[k] = best
    return ans
