"""Transfer signed address queries to independent interior write times.

The original panel contributes only dimensions and a training row budget.
The simulator receives packet bytes only. Keep ground_truth.json separate
from model construction, selection and scoring.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recall'))
from query import T, NF, HALF, QUERY, DELAYS, word


def dimensions(reference):
    # Only the port count and the byte extent are used, never the previous
    # assignment, packet contents, labels or fitted models.
    with (reference / 'ports.txt').open() as f:
        k = int(f.readline())
    width = 2 * k
    if width != NF:
        raise ValueError('Reference does not match the recall packet width')
    size = (reference / 'train.u8').stat().st_size
    rounds, extra = divmod(size, T * width * k * len(DELAYS) * 2 * 4)
    if extra or not 1 <= rounds <= k:
        raise ValueError('Expected whole balanced recall training strata')
    return k, rounds


def generate(out, split, ports, signs, rounds, rng, times, old):
    k = len(ports)
    training = split == 'train'
    first, last = sorted(QUERY - 2 * HALF - gap for gap in DELAYS)
    if last - first <= 1:
        raise ValueError('No interior start time')
    rows, cols, sizes = (rng.permutation(k) for _ in range(3))
    addresses = np.arange(k)
    relative = np.arange(2 * HALF)[:, None]
    n = 0
    with (out / f'{split}.csv').open('w', newline='') as f, \
            (out / f'{split}.u8').open('wb') as packets:
        writer = csv.writer(f)
        writer.writerow('row target condition pair same_group prompt visit repeat cue flip load address delay remote new'.split())
        for r in range(rounds):
            for j in range(k):
                load = int(sizes[(rows[r] + cols[j]) % k]) + 1
                active = np.zeros(k, dtype=bool)
                active[j] = True
                active[rng.choice(addresses[addresses != j], load - 1, replace=False)] = True
                sites = addresses[active]
                bits = rng.integers(0, 2, k, dtype=np.uint8)
                bits[j] = 0
                tag = (j, np.packbits(active).tobytes(),
                       np.packbits(active & (bits > 0)).tobytes())
                fresh = int(tag not in old)
                if training:
                    old.add(tag)
                # Draw once per background. Both query placements and all
                # counterfactuals share the same vector of write times.
                starts = ([np.full(load, QUERY - 2 * HALF - gap) for gap in DELAYS]
                          if training else [times.integers(first + 1, last, size=load)])
                for start in starts:
                    gap = int(QUERY - 2 * HALF - start[sites == j].item())
                    tick = relative + start[None, :]
                    site = ports[sites, 0][None, :]
                    for remote in (0, 1):
                        condition = ('other' if remote else 'same') + (
                            str(gap) if training else 'Interior')
                        query = ports[j, remote]
                        x = np.zeros((T, NF), dtype=np.uint8)
                        for bit in (0, 1):
                            bits[j] = bit
                            x[tick, site] = word(bits[sites][None, :] ^ (relative >= HALF))
                            for b in (0, 1):
                                x[QUERY:QUERY+HALF, query] = word(b)
                                x[QUERY+HALF:, query] = word(1 - b)
                                packets.write(x.tobytes())
                                target = bit ^ b ^ int(signs[j])
                                writer.writerow([n, target, condition, n // 4, fresh, r, j, load,
                                                 bit, b, load, j, gap, remote, fresh])
                                n += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--reference', required=True, type=Path)
    args = parser.parse_args()
    ref = args.reference.resolve()
    out = args.output.resolve()
    if ref == out:
        parser.error('Use a separate output directory')
    k, rounds = dimensions(ref)
    # A separate seed namespace avoids reusing query.py's child streams
    # even if the same study seed is supplied.
    sequence = np.random.SeedSequence([args.seed, int.from_bytes(b'transfer', 'little')])
    mapping, signs_rng, train, test, times = map(np.random.default_rng, sequence.spawn(5))
    ports = mapping.permutation(2 * k).reshape(k, 2)
    signs = signs_rng.integers(0, 2, k, dtype=np.uint8)
    out.mkdir(exist_ok=True, parents=True)
    old = set()
    generate(out, 'train', ports, signs, rounds, train, times, old)
    generate(out, 'test', ports, signs, k, test, times, old)
    truth = dict(seed=args.seed, K=k, T=T, NF=NF, train_strata=rounds,
                 ports=ports.tolist(), signs=signs.tolist())
    (out / 'ground_truth.json').write_text(json.dumps(truth, indent=2) + '\n')


if __name__ == '__main__':
    main()
