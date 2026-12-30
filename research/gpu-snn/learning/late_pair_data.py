"""Two independent bit banks. Both addresses arrive after both writes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


FIELDS = ('row target condition pair same_group prompt visit repeat cue flip '
          'load address delay remote new src dst signed_sum').split()
X = np.array([0, 0, 1, 1], dtype=np.int64)
Y = np.array([0, 1, 0, 1], dtype=np.int64)


def check_write(window, port, bits, low, high):
    # Compare every time and channel with the first member of the quartet.
    # The selected channel alone must track its designated counterfactual bit.
    expected = np.where(bits, high, low)
    if not np.all(window[:, :, port] == expected[:, None]):
        raise ValueError('Incorrect selected write')
    changed = np.any(window != window[:1], axis=1)
    wanted = np.zeros_like(changed)
    wanted[:, port] = bits != 0
    if not np.array_equal(changed, wanted):
        raise ValueError('Unexpected change in write background')


def generate(d, seed):
    p = json.loads((d / 'format.json').read_text())
    ticks, bands = p['ticks'], p['bands']
    first, second, ask = p['first'], p['second'], p['ask']
    middle, last = p['middle'], p['last']
    low, high, probe, half = p['low'], p['high'], p['probe'], p['half_probe']
    a, b, signs = p['a'], p['b'], p['signs']
    if not (a and b and sorted(a + b) == list(range(bands))
            and len(signs) == len(b) and all(s in (-1, 1) for s in signs)):
        raise ValueError('Invalid channel banks or signs')
    if not (0 <= first < second < ask < middle < last < ticks
            and 0 < low < high <= 255 and 0 < half <= 255 and 0 < probe <= 255):
        raise ValueError('Invalid timing or byte levels')

    namespace = int.from_bytes(b'late_pair', 'little')
    rng = np.random.default_rng(np.random.SeedSequence([seed, namespace]))
    packet = np.empty((4, ticks, bands), dtype=np.uint8)
    load = len(a) + len(b)
    row = 0
    with (d / 'test.csv').open('w', newline='') as meta, (d / 'test.u8').open('wb') as raw:
        writer = csv.writer(meta)
        writer.writerow(FIELDS)
        for i, src in enumerate(a):
            for j, dst in enumerate(b):
                address = i * len(b) + j
                # One independent background per address pair, shared across
                # all four presentations. Only the two selected bits vary.
                background = rng.integers(0, 2, size=bands, dtype=np.uint8)
                levels = np.where(background, high, low).astype(np.uint8)
                packet.fill(0)
                packet[:, first:second, a] = levels[a]
                packet[:, second:ask, b] = levels[b]
                packet[:, first:second, src] = np.where(X, high, low)[:, None]
                packet[:, second:ask, dst] = np.where(Y, high, low)[:, None]
                packet[:, ask:, src] = probe
                packet[:, middle:last, dst] = half
                packet[:, last:, dst] = probe

                check_write(packet[:, first:second], src, X, low, high)
                check_write(packet[:, second:ask], dst, Y, low, high)
                if not np.all(packet[:, ask:] == packet[:1, ask:]):
                    raise ValueError('Late query changed within quartet')

                target = X ^ Y ^ int(signs[j] < 0)
                raw.write(packet.tobytes())
                for k in range(4):
                    # The first query starts at the end of the second write.
                    writer.writerow([row, target[k], 'late_pair', address, 1, 0, i, j,
                                     X[k], Y[k], load, address, 0, 1, 1, src, dst,
                                     2 * target[k] - 1])
                    row += 1
        if raw.tell() != row * ticks * bands:
            raise ValueError('Incomplete test packet file')
    print('LATE_PAIR', 'quartets', row // 4, 'rows', row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    generate(args.directory, args.seed)
