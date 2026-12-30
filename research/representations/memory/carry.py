"""Causal integer realizations for carry.md. No exact shadow state in the writer.

Sparse keys are {address: nonzero integer coefficient}. Python integers are
unbounded for the reference. state_bits() quotes the rectangular persistent
allocation from declared bounds. Intermediate products need separate widths.
"""
def symmetric_bits(max_abs):
    """Smallest signed two's-complement word containing [-max_abs,max_abs]."""
    return 1 + max_abs.bit_length()


def peak(n, L):
    if n < 1 or L < 2:
        raise ValueError("positive width, L >= 2 required")
    return L//2 + (n-1)*(L-1)


def select(m, L, inner, norm_sq):
    """Choose an adjacent integer s. Stable tie rule: smaller s.

    For arbitrary integer keys this still minimizes the next squared error
    over adjacent s. The sharp uniform theorem needs signed support <= 2.
    """
    lo, rem = divmod(m, L)
    return min((lo, lo+bool(rem)), key=lambda s: abs(inner + norm_sq*(L*s-m)))


def check_key(key, n):
    if not key or any(not isinstance(i, int) or not 0 <= i < n or
                      not isinstance(v, int) or v == 0 for i, v in key.items()):
        raise ValueError("nonempty sparse integer key required")
    return sum(v*v for v in key.values())


class Lift:
    """P=I on a scalar value row, target increments (m/L) k. See section 2."""
    def __init__(self, n, L):
        peak(n, L)
        self.n, self.L = n, L
        self.u, self.v = [0]*n, [0]*n

    def write(self, m, key):
        if not isinstance(m, int):
            raise ValueError("integer numerator required")
        norm = check_key(key, self.n)
        s = select(m, self.L, sum(self.v[i]*a for i, a in key.items()), norm)
        z = self.L*s-m
        for i, a in key.items():
            self.u[i] += (s-z)*a
            self.v[i] += z*a
        return s, z  # physical b = z + (m/L-s)/2

    def read(self, q):
        return sum(a*(self.u[i]+self.v[i]) for i, a in q.items())

    def state_bits(self, peak_numerator, singletons=False):
        z = peak(1 if singletons else self.n, self.L)
        u = (peak_numerator + (self.L-1)*z)//self.L
        return self.n * (symmetric_bits(u)+symmetric_bits(z))


def lin(x, a, b):
    """(a I + b J) x."""
    p, q = x
    return a*p-b*q, b*p+a*q


def plus(x, y):
    return x[0]+y[0], x[1]+y[1]


class Rotated:
    """Two value channels. Integers represent m in units of H^{-1}.

    read_numerators(q) returns H (U+PV) q. The final H^{-1} is optional
    when absorbed by the next linear layer, never silently dropped.
    """
    def __init__(self, n, h):
        if not isinstance(h, int) or h <= 0 or h % 2 or n < 1:
            raise ValueError("positive even h, positive n required")
        self.n, self.h, self.D = n, h, h*h+1
        self.u = [(0, 0)]*n
        self.v = [(0, 0)]*n

    def write(self, m, key):
        if len(m) != 2 or any(not isinstance(x, int) for x in m):
            raise ValueError("two integer numerators required")
        norm = check_key(key, self.n)
        h, D = self.h, self.D
        a0, b0 = lin(m, h//2, 1), lin(m, -(h//2), 0)
        kb = lin(b0, h, 1)
        proj = tuple(sum(self.v[i][j]*v for i, v in key.items()) for j in range(2))
        inner = lin(proj, h, 1)
        c = tuple(select(-kb[j], D, inner[j], norm) for j in range(2))
        a = plus(a0, lin(c, -h, -1))
        b = plus(b0, lin(c, h, -1))
        for i, v in key.items():
            self.u[i] = plus(self.u[i], lin(a, v, 0))
            self.v[i] = plus(self.v[i], lin(b, v, 0))
        return a, b

    def read_numerators(self, q):
        u = tuple(sum(self.u[i][j]*v for i, v in q.items()) for j in range(2))
        v = tuple(sum(self.v[i][j]*w for i, w in q.items()) for j in range(2))
        return plus(lin(u, self.h, -1), lin(v, self.h, 1))

    def read(self, q):
        return tuple(x/self.D for x in lin(self.read_numerators(q), self.h, 1))

    def state_bits(self, peak_abs_numerator, singletons=False):
        # |(Kx)_i| <= (h+1)||x||_infty. V = H(KV)/D.
        z = peak(1 if singletons else self.n, self.D)
        v = (self.h+1)*z//self.D
        # U = (K m - K (KV)) / D where m is the total numerator.
        u = (self.h+1)*(peak_abs_numerator+z)//self.D
        return 2*self.n*(symmetric_bits(u)+symmetric_bits(v))


def adversary(v, L):
    """One step of the lower bound. Uses only visible previous choices."""
    ids = sorted(range(len(v)), key=lambda i: abs(v[i]))
    i = ids[0]
    if abs(v[i]) < L//2:
        return (v[i]-L//2) % L, {i: 1}
    for a, b in zip(ids, ids[1:]):
        g = abs(v[b])-abs(v[a])
        if g < L-1:
            # g - 2m = -L or -(L-1), choosing matching parity
            return (g+L)//2, {a: -1 if v[a] >= 0 else 1, b: 1 if v[b] >= 0 else -1}
    raise ValueError("bound already reached")


def reach_peak(n, L, h):
    """A finite witness for the optimal rule; also check exact rotated reads."""
    game, alt = Lift(n, L), Rotated(n, h)
    reference = [(0, 0)]*n
    t, energy, limit = 0, 0, peak(n, L)
    while max(map(abs, game.v)) < limit:
        m, k = adversary(game.v, L)
        game.write(m, k)
        nums = (m, -m if t % 2 else m)
        alt.write(nums, k)
        for i, a in k.items():
            reference[i] = plus(reference[i], lin(nums, a, 0))
            assert game.read({i:1})*L-reference[i][0] == game.v[i]
            assert alt.read_numerators({i:1}) == reference[i]
        after = sum(x*x for x in game.v)
        assert after > energy and max(map(abs, game.v)) <= limit
        energy = after
        t += 1
    return dict(n=n, L=L, steps=t, peak=max(map(abs, game.v)), bound=limit)
