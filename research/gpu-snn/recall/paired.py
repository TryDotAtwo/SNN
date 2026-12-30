"""Summarize saved two-way recall predictions without exporting speaker data."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'acoustic'))
from analysis import write
from direction_loss import LN2, units, upper_bits


def load(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if any(int(r['row']) != i for i, r in enumerate(rows)):
        raise ValueError('Unexpected row order')
    return rows


def panels(d):
    rows = load(d / 'test.csv')
    groups = {}
    for i in range(0, len(rows), 4):
        q = rows[i:i+4]
        key = (q[0]['condition'], int(q[0]['same_group']))
        if ([(int(r['cue']), int(r['flip'])) for r in q] != [(0,0), (0,1), (1,0), (1,1)]
                or any((r['condition'], int(r['same_group'])) != key for r in q)):
            raise ValueError('Unexpected quartet order')
        groups.setdefault(key, []).append(i // 4)
    return np.array([int(r['target']) for r in rows]), groups


def predictions(d, arm, target):
    rows = load(d / f'{arm}-test.csv')
    if len(rows) != len(target):
        raise ValueError('Prediction count')
    scores = np.array([[r['score0'], r['score1']] for r in rows], dtype=np.float32)
    pred = np.array([int(r['pred']) for r in rows])
    ns = np.array([int(r['time_ns']) for r in rows], dtype=np.int64)
    idx = np.arange(len(rows))
    a, b = scores[idx, target], scores[idx, 1 - target]
    delta = a.astype(np.float64) - b.astype(np.float64)
    exact = np.array([units(x) - units(y) for x, y in zip(a, b)], dtype=object)
    return tuple(x.reshape(-1, 4) for x in (pred == target, delta, exact, ns))


def summarize(fold, arm, condition, same, pieces):
    hit, delta, exact, ns = (np.concatenate(v) for v in zip(*pieces))
    D = delta.sum(axis=1)
    signed = sum(exact.flat)
    absolute = sum(map(abs, exact.flat))
    rho = max(0, signed) / absolute if absolute else 0.0
    times = ns[ns >= 0]
    p50, p95 = np.percentile(times, [50, 95]) / 1000 if times.size else ('', '')
    return dict(fold=fold, arm=arm, condition=condition, same_group=same,
                n=hit.size, correct=int(hit.sum()),
                both=int((hit[:, :2] & hit[:, 2:]).sum()),
                wrong=int((~hit[:, :2] & ~hit[:, 2:]).sum()),
                full=int(hit.all(axis=1).sum()), reversed=int((~hit.any(axis=1)).sum()),
                positive=int((D > 0).sum()), equal=int((D == 0).sum()),
                gain_bits=1.0 - np.logaddexp(0., -delta).mean() / LN2,
                s_units=signed, abs_units=absolute, upper_bits=upper_bits(rho),
                p50_us=p50, p95_us=p95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', type=Path)
    parser.add_argument('--arms', nargs='+', required=True)
    parser.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--out', type=Path, default=Path('report'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    with (args.out / 'cases.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['fold', 'condition', 'block', 'arm', 'hit_mask', 'D'])
        for arm in dict.fromkeys(args.arms):
            pool = {}
            for fold in dict.fromkeys(args.folds):
                d = args.trials / str(fold)
                target, groups = panels(d)
                values = predictions(d, arm, target)
                for (condition, same), blocks in groups.items():
                    part = tuple(x[blocks] for x in values)
                    # Bit k records a hit on test row 4*block+k within the fold.
                    mask = part[0] @ np.array([1, 2, 4, 8])
                    for block, bits, D in zip(blocks, mask, part[1].sum(axis=1)):
                        writer.writerow([fold, condition, block, arm, bits, float(D)])
                    for f in (fold, 'all'):
                        for g in ('all', same):
                            pool.setdefault((f, condition, g), []).append(part)
            for (fold, condition, same), pieces in pool.items():
                summary.append(summarize(fold, arm, condition, same, pieces))
    write(args.out / 'summary.csv', summary)


if __name__ == '__main__':
    main()
