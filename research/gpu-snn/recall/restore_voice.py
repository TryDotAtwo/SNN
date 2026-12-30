"""Class-only, in-memory voice gain intervention. Emit six aggregate rows."""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import ctypes
from pathlib import Path
import re

import numpy as np

from receiver import Receiver


INITIAL = np.float32(0.22)


def intervene(receiver, d, arm):
    # The native constructor reports the three trailing parameter extents.
    log = (d / f'{arm}.log').read_text()
    layouts = set(re.findall(r'input_gains=(\d+)\s+quant_steps=(\d+)\s+transport_edges=(\d+)', log))
    layout, = layouts
    ports, steps, edges = map(int, layout)
    project, = [s.split(',') for s in log.splitlines() if s.startswith('PROJECT,')]
    warps, stride = map(int, project[4:6])
    w = np.fromfile(d / arm / 'weights.f32le', dtype='<f4')
    stop = w.size - edges - steps
    start = stop - ports
    if (ports != 140 or steps != 3 * warps or start < warps * stride
            or not np.isfinite(w).all()):
        raise ValueError('Invalid checkpoint layout')
    gain = w[start:stop].astype(np.float64)
    if np.any((gain < 0) | (gain > 2)):
        raise ValueError('Invalid input gain')
    delta = float(INITIAL) - gain
    w[start:stop] = INITIAL
    receiver.check(receiver.lib.shd_restore(receiver.h, w.ctypes.data, w.size))
    return dict(gain_n=ports, zero=int((gain == 0).sum()), mean=gain.mean(),
                minimum=gain.min(), maximum=gain.max(), std=gain.std(),
                restored=float(INITIAL), changed=int(np.count_nonzero(delta)),
                delta_l1=np.abs(delta).sum(), delta_l2=np.linalg.norm(delta),
                delta_maxabs=np.abs(delta).max())


def measure(root, fold, arm):
    d = root / 'trials' / str(fold)
    receiver = Receiver(root / 'build', d, arm, root)
    try:
        stats = intervene(receiver, d, arm)
        n = correct = both = wrong = full = 0
        # One reusable host packet. Only the two early correctness bits
        # are needed to complete the fixed-mixture pairs (0,2) and (1,3).
        packet = np.empty((100, 140), dtype=np.uint8)
        with (d / 'test.csv').open(newline='') as labels, \
                (d / 'test.u8').open('rb', buffering=0) as stream:
            for row in csv.DictReader(labels):
                if row['condition'] != 'mix':
                    break
                k = n % 4
                if int(row['row']) != n or (int(row['cue']), int(row['flip'])) != divmod(k, 2):
                    raise ValueError('Unexpected mix quartet order')
                if stream.readinto(packet) != packet.nbytes:
                    raise ValueError('Incomplete mix packet')
                hit = receiver(packet) == int(row['target'])
                if k == 0:
                    first = 0
                    complete = True
                if k < 2:
                    first |= int(hit) << k
                else:
                    earlier = (first >> (k - 2)) & 1
                    both += earlier and hit
                    wrong += not (earlier or hit)
                complete = complete and hit
                if k == 3:
                    full += complete
                n += 1
                correct += hit
        if not n or n % 4:
            raise ValueError('Incomplete mix prefix')
        return dict(fold=fold, arm=arm, n=n, correct=correct, both=both,
                    wrong=wrong, full=full, **stats)
    finally:
        receiver.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    rows = [measure(root, fold, arm) for fold in range(3) for arm in ('joint', 'blocks')]
    ctypes.CDLL(None).fflush(None)
    print('AGGREGATES', flush=True)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
