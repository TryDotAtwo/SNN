"""Balanced simultaneous remote queries with only one counterfactual address."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recall'))
from query import T, NF, QUERY, HALF, DELAYS, word


FIELDS = ('row target condition pair same_group prompt visit repeat cue flip '
          'load address delay remote new concurrent signed_sum').split()
X = np.array([0, 0, 1, 1], dtype=np.int64)
B = np.array([0, 1, 0, 1], dtype=np.int64)


def inputs(d):
    original = d / 'ports.txt'
    transfer = d / 'ground_truth.json'
    if original.is_file() == transfer.is_file():
        raise ValueError('Expected exactly one source of synthetic port assignments')
    if original.is_file():
        with original.open() as f:
            k = int(f.readline())
            ports = np.loadtxt(f, dtype=np.int64, ndmin=2)
        signs = np.zeros(k, dtype=np.int64)
        stream = 0
    else:
        truth = json.loads(transfer.read_text())
        k = int(truth['K'])
        ports = np.asarray(truth['ports'], dtype=np.int64)
        signs = np.asarray(truth['signs'], dtype=np.int64)
        stream = 1
    if (ports.shape != (k, 2) or k < 2 or signs.shape != (k,)
            or not np.isin(signs, [0, 1]).all()
            or not np.array_equal(np.sort(ports.ravel()), np.arange(NF))):
        raise ValueError('Invalid port permutation or orientation')
    return ports, signs, stream


def quartet(rng, ports, signs, j, q, first, last):
    k = len(ports)
    starts = rng.integers(first + 1, last, size=k)
    bits = rng.integers(0, 2, size=k)
    others = rng.choice(np.delete(np.arange(k), j), q - 1, replace=False)
    keys = np.concatenate(([j], others))

    # Uniform permutation of a fixed multiset gives equal probability to
    # each allowed assignment of positive contributions to the other keys.
    # For q odd there are (q-1)/2 positives, for q even there are q/2.
    positive = rng.permutation(q - 1) < q // 2
    background_b = bits[others] ^ signs[others] ^ positive
    writes = np.broadcast_to(bits, (4, k)).copy()
    writes[:, j] = X
    queries = np.empty((4, q), dtype=np.int64)
    queries[:, 0] = B
    queries[:, 1:] = background_b

    # Use signed arithmetic: negative unit contributions must not wrap.
    c = 2 * (writes[:, keys] ^ queries ^ signs[keys]) - 1
    if not np.all(c[:, 1:].sum(axis=1) == int(q % 2 == 0)):
        raise ValueError('Incorrect background sum')
    total = c.sum(axis=1)
    target = (total > 0).astype(np.int64)
    if not np.array_equal(target, X ^ B ^ signs[j]):
        raise ValueError('Incorrect threshold or quartet orientation')

    packet = np.zeros((4, T, NF), dtype=np.uint8)
    phase = np.arange(2 * HALF)
    second = (phase >= HALF)[None, :, None]
    ticks = phase[:, None] + starts[None, :]
    packet[:, ticks, ports[:, 0][None, :]] = word(writes[:, None, :] ^ second)
    packet[:, QUERY:, ports[keys, 1]] = word(queries[:, None, :] ^ second)

    # Verify counterfactual isolation directly on bytes. The only changes
    # permitted are all samples of the primary write or its remote query.
    for left, right, port, start in (([0, 1], [2, 3], ports[j, 0], starts[j]),
                                    ([0, 2], [1, 3], ports[j, 1], QUERY)):
        expected = np.zeros((T, NF), dtype=bool)
        expected[start:start + 2 * HALF, port] = True
        if not np.all((packet[left] != packet[right]) == expected):
            raise ValueError('Unexpected counterfactual change')
    if not np.all(np.count_nonzero(packet[:, QUERY:], axis=2) == q):
        raise ValueError('Invalid query load')
    return packet, target, total, int(QUERY - 2 * HALF - starts[j])


def generate(d, seed):
    ports, signs, stream = inputs(d)
    k = len(ports)
    namespace = int.from_bytes(b'concurrent', 'little')
    rng = np.random.default_rng(np.random.SeedSequence([seed, namespace, stream]))
    first, last = sorted(QUERY - 2 * HALF - gap for gap in DELAYS)
    if first < 0 or last - first <= 1 or last + 2 * HALF > QUERY or QUERY + 2 * HALF != T:
        raise ValueError('Invalid interior timing range')
    out = d / 'concurrent'
    out.mkdir(exist_ok=True)
    n = 0
    with (out / 'test.csv').open('w', newline='') as f, (out / 'test.u8').open('wb') as raw:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for j in range(k):
            for q in range(2, k + 1):
                packet, target, total, delay = quartet(rng, ports, signs, j, q, first, last)
                raw.write(packet.tobytes())
                for h in range(4):
                    writer.writerow([n, target[h], f'remote{q}', n // 4, 1, q - 2, j, k,
                                     X[h], B[h], k, j, delay, 1, 1, q, total[h]])
                    n += 1
        if n != 4 * k * (k - 1) or raw.tell() != n * T * NF:
            raise ValueError('Incomplete simultaneous query panel')
    print('CONCURRENT', d, 'rows', n, 'quartets', n // 4, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, nargs='+')
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    for directory in args.data:
        generate(directory, args.seed)
