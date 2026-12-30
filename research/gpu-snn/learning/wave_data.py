"""Synthetic delayed queries for the supplied time-multiplexed port protocol."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


FIELDS = ('row target condition pair same_group prompt visit repeat cue flip '
          'load address delay remote new concurrent signed_sum companion').split()
CONDITIONS = ('singleton', 'all_keys', 'swap', 'swap_all')
X = np.array([0, 0, 1, 1], dtype=np.int64)
Y = np.array([0, 1, 0, 1], dtype=np.int64)


class Protocol:
    def __init__(self, path):
        spec = json.loads(path.read_text())
        self.ticks, self.bands = spec['ticks'], spec['bands']
        self.onset, self.switch = spec['onset'], spec['switch']
        self.low, self.high = spec['low'], spec['high']
        slots = spec['slots']
        self.n = len(slots)
        if not (self.n and 0 < self.low < self.high <= 255
                and 0 < self.onset < self.switch < self.ticks):
            raise ValueError('Invalid protocol dimensions or levels')

        def column(key):
            return np.array([s[key] for s in slots], dtype=np.int64)

        self.write, self.query = column('write'), column('query')
        self.position = column('position')
        self.first, self.second = column('first'), column('second')
        self.sign, self.delay = column('sign'), column('delay')
        if not np.isin(self.sign, [-1, 1]).all():
            raise ValueError('Slot sign must be -1 or +1')
        for t, port, lo, hi in ((self.position, self.write, 0, self.onset),
                                (self.first, self.query, self.onset, self.switch),
                                (self.second, self.query, self.switch, self.ticks)):
            if (np.any((t < lo) | (t >= hi) | (port < 0) | (port >= self.bands))
                    or len(set(zip(t, port))) != self.n):
                raise ValueError('Invalid or overlapping slot coordinates')
        self.peers = []
        ids = np.arange(self.n)
        for j in ids:
            peers = ids[(self.write == self.write[j]) & (self.query == self.query[j])
                        & (self.sign == self.sign[j]) & (self.position != self.position[j])]
            if not peers.size:
                raise ValueError('No same-port swap partner')
            self.peers.append(peers)

    def quartet(self, rng, j, condition):
        swap = condition in ('swap', 'swap_all')
        every = condition in ('all_keys', 'swap_all')
        k = int(rng.choice(self.peers[j])) if swap else -1
        special = [j, k] if swap else [j]
        active = np.full(self.n, every, dtype=bool)
        active[special] = True
        background = active.copy()
        background[special] = False
        count = int(background.sum())

        # Uniform M for all background slots, shared by the quartet.
        m = rng.integers(0, 2, size=self.n, dtype=np.int64)
        # Permute a multiset of signs uniformly. Sum is count modulo two.
        positive = rng.permutation(count) < (count + 1) // 2
        b = np.zeros(self.n, dtype=np.int64)
        b[background] = m[background] ^ positive ^ (self.sign[background] < 0)

        memory = np.broadcast_to(m, (4, self.n)).copy()
        query = np.broadcast_to(b, (4, self.n)).copy()
        memory[:, j], query[:, j] = X, Y
        if swap:
            memory[:, k], query[:, k] = 1 - X, 1 - Y

        packet = np.zeros((4, self.ticks, self.bands), dtype=np.uint8)
        packet[:, self.position, self.write] = np.where(memory, self.high, self.low)
        first = self.first[active]
        second = self.second[active]
        ports = self.query[active]
        packet[:, first, ports] = np.where(query[:, active], self.high, self.low)
        packet[:, second, ports] = np.where(query[:, active], self.low, self.high)

        # Decode actual packet bytes independently of the algebraic total.
        a = packet[:, self.position, self.write]
        u = packet[:, self.first, self.query]
        v = packet[:, self.second, self.query]
        if (not np.all((u != 0) == active) or not np.all((v != 0) == active)
                or not np.all(u[:, active].astype(np.int64) + v[:, active]
                              == self.low + self.high)):
            raise ValueError('Invalid query phases')
        differs = (a[:, active] != u[:, active]).astype(np.int64)
        total = ((2 * differs - 1) * self.sign[active]).sum(axis=1)
        expected = len(special) * self.sign[j] * (2 * (X ^ Y) - 1) + count % 2
        target = (total > 0).astype(np.int64)
        if (not np.array_equal(total, expected)
                or not np.array_equal(target, X ^ Y ^ int(self.sign[j] < 0))):
            raise ValueError('Signed sum or orientation mismatch')
        if swap:
            for lo, hi in ((0, self.onset), (self.onset, self.switch),
                           (self.switch, self.ticks)):
                sums = packet[:, lo:hi, :].sum(axis=1, dtype=np.int64)
                if not np.all(sums == sums[0]):
                    raise ValueError('Channel sum changed under swap')
        return packet, target, total, int(active.sum()), k


def generate(d, seed, stream):
    root = d / 'wave'
    protocol = Protocol(root / 'ports.json')
    namespace = int.from_bytes(b'wave', 'little')
    rng = np.random.default_rng(np.random.SeedSequence([seed, namespace, stream]))
    row = 0
    with (root / 'test.csv').open('w', newline='') as meta, (root / 'test.u8').open('wb') as raw:
        writer = csv.writer(meta)
        writer.writerow(FIELDS)
        for j in range(protocol.n):
            for index, condition in enumerate(CONDITIONS):
                packet, target, total, q, k = protocol.quartet(rng, j, condition)
                raw.write(packet.tobytes())
                for i in range(4):
                    writer.writerow([row, target[i], condition, row // 4, 1, index, j,
                                     protocol.n, X[i], Y[i], protocol.n, j,
                                     protocol.delay[j], 1, 1, q, total[i], k])
                    row += 1
        if raw.tell() != row * protocol.ticks * protocol.bands:
            raise ValueError('Incomplete packet output')
    print('WAVE', d, 'slots', protocol.n, 'quartets', row // 4, 'rows', row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', nargs='+', type=Path)
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()
    for i, directory in enumerate(args.data):
        generate(directory, args.seed, i)
