"""Exact-rational reference learner for Theorem D in learning.md.

A round reads predict(v) or operator(), then supplies the columns listed by
probes() to observe(). Only the probes are training observations. The decoder
is a p x N full-row-rank rational matrix, p = max(outputs, inputs).
Its normalization is picked once. No array packages or accelerator required.
"""
from fractions import Fraction as Q
from random import SystemRandom

_rng = SystemRandom()


def _t(a):
    return [list(col) for col in zip(*a)]


def _dot(x, y):
    return sum((a * b for a, b in zip(x, y)), Q(0))


def _mv(a, v):
    return [_dot(row, v) for row in a]


def _mm(a, b):
    cols = _t(b)
    return [[_dot(row, col) for col in cols] for row in a]


def _combine(a, b, s=1, t=1):
    return [[s * x + t * y for x, y in zip(r, z)] for r, z in zip(a, b)]


def _scale(a, s):
    return [[s * v for v in row] for row in a]


def _positive(a, strict=False):
    """Exact PSD/PD check on a symmetric matrix, by Schur complements."""
    d = [row[:] for row in a]
    for i, row in enumerate(d):
        pivot = row[i]
        if pivot < 0 or (strict and not pivot):
            return False
        if not pivot:
            if any(row[i + 1:]):
                return False
            continue
        for j in range(i + 1, len(d)):
            multiplier = row[j] / pivot
            for k in range(j, len(d)):
                d[j][k] -= multiplier * row[k]
    return True


def _below(gram, limit2):
    return _positive([[(limit2 if i == j else 0) - x
                       for j, x in enumerate(row)] for i, row in enumerate(gram)])


def spectral_ok(matrix, bound):
    """True iff the rational matrix has Euclidean operator norm <= bound."""
    if bound < 0:
        return False
    a = [[Q(x) for x in row] for row in matrix]
    if not a or not a[0] or any(len(row) != len(a[0]) for row in a):
        raise ValueError("expected a nonempty rectangular matrix")
    return _spectral2(a, Q(bound) ** 2)


def _spectral2(a, squared_limit):
    if len(a) > len(a[0]):
        a = _t(a)
    return _below(_mm(a, _t(a)), squared_limit)


def _normalize(rows):
    a = [[Q(x) for x in row] for row in rows]
    n = len(a[0])
    if n < len(a) or any(len(row) != n for row in a):
        raise ValueError("expected a rectangular matrix with N >= p")
    gram = _scale(_mm(a, _t(a)), n)
    if not _positive(gram, strict=True):
        raise ValueError("the full target ball requires full row rank")
    scale = Q(1)
    while not _below(gram, scale ** 2):
        scale *= 2
    while _below(gram, (scale / 2) ** 2):
        scale /= 2
    return _scale(a, 1 / scale), scale


def _dyadic_floor(t):
    """Largest integral power of two <= a positive rational t."""
    v = Q(2) ** (t.numerator.bit_length() - t.denominator.bit_length())
    return v if v <= t else v / 2


def _lift(a, at, target, tolerance2):
    residual = target[:]
    fields = [Q(0)] * len(at)
    while _dot(residual, residual) > tolerance2:
        covector = _mv(at, residual)
        c = sum(map(abs, covector), Q(0))
        step = _dyadic_floor(c)
        move = [step * ((x > 0) - (x < 0)) for x in covector]
        fields = [x + y for x, y in zip(fields, move)]
        residual = [x - y for x, y in zip(residual, _mv(a, move))]
    return fields


def _rounded(a, grid, tol, squared_factor=1):
    """Las Vegas rounding. Only accepted integer arrays leave this function."""
    def draw(x):
        lo, rem = divmod(x.numerator, x.denominator)
        return lo + int(bool(rem) and _rng.randrange(x.denominator) < rem)

    scaled = _scale(a, 1 / grid)
    while True:
        indices = [[draw(x) for x in row] for row in scaled]
        if _spectral2(_combine(a, indices, 1, -grid), tol ** 2 * squared_factor):
            return indices


def _pack(matrix, low=0):
    """Fixed low digits plus gamma-coded high digits of zigzag indices."""
    words = ["1"]  # sentinel preserves leading zeros
    for row in matrix:
        for k in row:
            v = 2 * k if k >= 0 else -2 * k - 1
            high = bin((v >> low) + 1)[2:]
            words.extend(("0" * (len(high) - 1), high))
            if low:
                words.append(format(v & ((1 << low) - 1), "0%db" % low))
    bits = "".join(words)
    return int(bits, 2).to_bytes((len(bits) + 7) // 8, "big")


def _unpack(blob, rows, cols, low=0):
    bits = bin(int.from_bytes(blob, "big"))[3:]
    pos = 0
    out = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            start = bits.index("1", pos)
            pos = 2 * start - pos + 1
            v = (int(bits[start:pos], 2) - 1) << low
            if low:
                v |= int(bits[pos:pos + low], 2)
                pos += low
            row.append(v // 2 if v % 2 == 0 else -(v // 2) - 1)
        out.append(row)
    if pos != len(bits):
        raise ValueError("inconsistent index payload")
    return out


class FrameLearner:
    """Learn an unknown drifting linear map from successive basis probes.

    Input entries and drift are interpreted exactly by Fraction. The caller
    supplies an immutable dictionary, or gets a direct-coordinate fallback.
    frame_scale is the divisor applied to the supplied synthesis matrix.
    """

    def __init__(self, outputs, inputs, probes_per_round, drift, frame=None):
        if any(type(n) is not int or n < 1 for n in (outputs, inputs, probes_per_round)):
            raise ValueError("dimensions and probe count must be positive integers")
        self.outputs = outputs
        self.inputs = inputs
        self.p, self.q = max(outputs, inputs), min(outputs, inputs)
        self.wide = outputs < inputs
        self.rate = min(probes_per_round, inputs)
        self.period = (inputs + self.rate - 1) // self.rate
        self.u = Q(drift) * self.period
        if self.u < 0:
            raise ValueError("drift must be nonnegative")
        self.active = 0 < self.u <= Q(1, 7)
        self.phase = 0
        self._stack = {}
        if not self.active:
            return
        if frame is None:
            frame = [[int(i == j) for j in range(self.p)] for i in range(self.p)]
        if len(frame) != self.p:
            raise ValueError("frame needs max(outputs, inputs) rows")
        self.A, self.frame_scale = _normalize(frame)
        self.At = _t(self.A)
        self.n = len(self.At)
        self.grid = self.u / 8
        self._low = ((self.u.denominator - 1) // self.u.numerator).bit_length()
        self._padded = 1 << (inputs - 1).bit_length()
        zeros = [[0] * self.q for _ in range(self.n)]
        self._current = _pack(zeros, self._low)
        self._lag = _pack(zeros)

    def probes(self):
        """Zero-based column indices, in observation order."""
        if not self.active:
            return ()
        start = self.phase * self.rate
        return tuple(range(start, min(start + self.rate, self.inputs)))

    def payload_bytes(self):
        """Packed mutable arrays only, excluding phase, object headers and workspace."""
        if not self.active:
            return 0
        return len(self._current) + len(self._lag) + sum(map(len, self._stack.values()))

    def _anchor(self):
        return _unpack(self._current, self.n, self.q, self._low)

    def fields(self):
        if not self.active:
            return []
        fraction = Q(self.period - 1 - self.phase, self.period)
        return _combine(self._anchor(), _unpack(self._lag, self.n, self.q),
                        self.grid, self.grid * fraction)

    def operator(self):
        if not self.active:
            return [[Q(0)] * self.inputs for _ in range(self.outputs)]
        y = _mm(self.A, self.fields())
        return _t(y) if self.wide else y

    def predict(self, vector):
        v = [Q(x) for x in vector]
        if len(v) != self.inputs:
            raise ValueError("wrong input width")
        if not self.active:
            return [Q(0)] * self.outputs
        if self.wide:
            return _mv(_t(self.fields()), _mv(self.At, v))
        return _mv(self.A, _mv(self.fields(), v))

    def _quantum(self, width):
        radius = self.u * width / (8 * self._padded)
        k = ((max(self.outputs, width) - 1).bit_length() + 1) // 2
        return radius / (4 << k), radius

    def _block(self, width):
        grid, _ = self._quantum(width)
        return _scale(_unpack(self._stack.pop(width), self.outputs, width), grid)

    def _append(self, column):
        width = 1
        values = [[v] for v in column]
        while True:
            grid, radius = self._quantum(width)
            indices = _rounded(values, grid, radius)
            if width not in self._stack:
                self._stack[width] = _pack(indices)
                return
            left = self._block(width)
            values = [r + s for r, s in zip(left, _scale(indices, grid))]
            width *= 2

    def observe(self, columns):
        """Consume the requested training columns, then advance one round."""
        ids = self.probes()
        data = [[Q(x) for x in column] for column in columns]
        if len(data) != len(ids) or any(len(c) != self.outputs for c in data):
            raise ValueError("supply one output vector per requested input")
        if not self.active:
            return
        anchor = self._anchor()
        table = _t(anchor)
        for j, observation in zip(ids, data):
            pred = _mv(table, self.A[j]) if self.wide else _mv(self.A, table[j])
            self._append([v - self.grid * z for v, z in zip(observation, pred)])
        if self.phase + 1 < self.period:
            self.phase += 1
            return
        for _ in range(self._padded - self.inputs):
            self._append([Q(0)] * self.outputs)
        diff = [row[:self.inputs] for row in self._block(self._padded)]
        if self.wide:
            diff = _t(diff)
        old = _scale(anchor, self.grid)
        response = _mm(self.A, old)
        target = _scale(_combine(response, diff), 1 / (1 + 2 * self.u))
        retain = (1 - self.u) / (1 + 10 * self.u)
        correction = _combine(target, response, 1, -retain)
        steps = [_lift(self.A, self.At, col, self.u ** 2 / (4 * self.q))
                 for col in _t(correction)]
        proposal = _combine(old, _t(steps), retain, 1)
        nxt = _rounded(proposal, self.grid, self.u / 2, self.n)
        self._lag = _pack(_combine(anchor, nxt, 1, -1))
        self._current = _pack(nxt, self._low)
        self.phase = 0


def _example(outputs, inputs, rate):
    # Rectangular slices of an orthogonal reflection, drifting from zero to norm 1.
    p = max(outputs, inputs)
    eye = [[int(i == j) for j in range(p)] for i in range(p)]
    reflection = [[v - Q(2, p) for v in row] for row in eye]
    frame = [a + b for a, b in zip(eye, reflection)]
    period = (inputs + rate - 1) // rate
    # Two times the smallest integer number of blocks exceeding the 7u guarantee.
    rounds = 2 * (7 + 1) * period
    delta = Q(1, rounds)
    learner = FrameLearner(outputs, inputs, rate, delta, frame)
    last = learner.fields()
    peak_payload = 0
    largest_move = Q(0)
    observations = 0
    for t in range(1, rounds + 1):
        truth = _scale([row[:inputs] for row in reflection[:outputs]], t * delta)
        before = learner.operator()
        if not spectral_ok(_combine(truth, before, 1, -1), 7 * learner.u):
            raise AssertionError(("prediction before observation", t))
        if learner.predict(eye[t % inputs][:inputs]) != [row[t % inputs] for row in before]:
            raise AssertionError(("factorized read", t))
        now = learner.fields()
        move = max(abs(x - y) for r, s in zip(last, now) for x, y in zip(r, s))
        # The identity block certifies K <= frame_scale.
        if move > 88 * learner.frame_scale * delta:
            raise AssertionError(("physical change", t))
        last = now
        largest_move = max(largest_move, move)
        peak_payload = max(peak_payload, learner.payload_bytes())
        ids = learner.probes()
        observations += len(ids)
        learner.observe([[row[i] for row in truth] for i in ids])
    if not largest_move or observations != inputs * (rounds // period):
        raise AssertionError("inactive path or incomplete acquisition")
    print(f"{outputs}x{inputs} probes={rate} rounds={rounds} observations={observations} "
          f"max_step={largest_move} max_packed_bytes={peak_payload} PASS")


if __name__ == "__main__":
    # Both orientations use a partial last probe group and a padded merge tree.
    _example(5, 3, 2)
    _example(3, 5, 2)
