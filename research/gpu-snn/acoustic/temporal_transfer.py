"""Apply frozen cue heads to every test bin without fitting or calibration."""
import argparse
import csv
from pathlib import Path

import numpy as np

from analysis import write

BINS = 10
REGIONS = 998
MODELS = ('joint', 'acute', 'cut')


def transfer(directory, model, n):
    with np.load(directory / f'{model}-side.npz', allow_pickle=False) as heads:
        w = heads['w'].astype(np.float64, copy=False)
        b = heads['b'].astype(np.float64, copy=False)
    with np.load(directory / f'{model}-counts.npz', allow_pickle=False) as archive:
        counts = archive['counts'].reshape(n, BINS, REGIONS)

    # Batch all test trials and all ten frozen heads for one test bin at a
    # time, keeping only that slice of the full count matrix in float64.
    margin = np.empty((n, BINS, BINS), dtype=np.float64)
    for j in range(BINS):
        margin[:, :, j] = counts[:, j, :].astype(np.float64) @ w.T + b
    return margin


def evaluate(directory, out, fold, rows):
    with (directory / 'test.csv').open(newline='') as file:
        info = list(csv.DictReader(file))
    cue = np.array([int(row['cue']) for row in info])
    conditions = {}
    for k, row in enumerate(info):
        key = (row['room'], int(row['cross']), int(row['noise']))
        conditions.setdefault(key, []).append(k)

    for model in MODELS:
        margin = transfer(directory, model, len(info))
        np.savez_compressed(out / f'{fold}-{model}.npz', margin=margin)
        for (room, cross, noise), indices in sorted(conditions.items()):
            ix = np.asarray(indices)
            y = margin[ix]
            correct = ((y > 0) == cue[ix, None, None]).sum(axis=0)
            # Each quartet orders cue first, then speech assignment.
            # Compare cue 1 versus cue 0 with the same speech assignment.
            grouped = y.reshape(-1, 2, 2, BINS, BINS)
            diff = grouped[:, 1] - grouped[:, 0]
            equal = (diff == 0).sum(axis=(0, 1))
            side_pair = ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(0, 1))
            for i in range(BINS):
                for j in range(BINS):
                    rows.append(dict(fold=fold, model=model, room=room,
                                     cross=cross, noise=noise, train_bin=i,
                                     test_bin=j, n=len(ix), correct=int(correct[i, j]),
                                     side_pair=float(side_pair[i, j]),
                                     equal=int(equal[i, j])))
        del margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=Path('transfer'))
    parser.add_argument('--folds', nargs='+', type=int, choices=(0, 1, 2), default=[0, 1, 2])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in dict.fromkeys(args.folds):
        evaluate(args.data / str(fold), args.out, fold, rows)
    write(args.out / 'transfer.csv', rows)


if __name__ == '__main__':
    main()
