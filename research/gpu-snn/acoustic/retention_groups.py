"""CPU-only cue probes on fixed driven and indirect region groups."""
import argparse
import csv
from pathlib import Path

import numpy as np

from analysis import bootstrap_sd, write
from probes import fit

REGIONS = 998
INPUTS = 140
BINS = 10
MODELS = ('joint', 'acute', 'cut')
DRIVEN = np.arange(INPUTS) * REGIONS // INPUTS
GROUPS = {'driven': DRIVEN, 'indirect': np.setdiff1d(np.arange(REGIONS), DRIVEN)}


def readout(train, cue, test, regions, path):
    heads = []
    for t in range(BINS):
        x = train[:, t, :][:, regions].astype('d')
        w, b, shrink, active = fit(x, cue)
        heads.append((w[:, 1] - w[:, 0], b[1] - b[0],
                      1. if shrink is None else shrink, active))
    w, b, shrink, active = map(np.asarray, zip(*heads))
    margin = np.empty((len(test), BINS), dtype='d')
    for t in range(BINS):
        margin[:, t] = np.einsum('nr,r->n', test[:, t, :][:, regions], w[t]) + b[t]
    if not np.isfinite(margin).all():
        raise ValueError(f'Nonfinite margin in {path}')
    np.savez_compressed(path, regions=regions, w=w, b=b, shrink=shrink,
                        active=active, margin=margin)
    return margin


def evaluate_fold(data, out, fold, rows, blocks):
    d = data / str(fold)
    with (d / 'train.csv').open() as file:
        train_cue = np.array([int(r['cue']) for r in csv.DictReader(file)])
    with (d / 'test.csv').open() as file:
        info = list(csv.DictReader(file))
    cue = np.array([int(r['cue']) for r in info])
    if len(train_cue) != 5400 or len(cue) != 16000:
        raise ValueError(f'Unexpected delayed-cue split sizes in {d}')
    conditions = {}
    for i, r in enumerate(info):
        key = (r['room'], int(r['cross']), int(r['noise']))
        conditions.setdefault(key, []).append(i)

    values = {g: {} for g in GROUPS}
    for model in MODELS:
        with np.load(d / f'{model}-early.npz', allow_pickle=False) as archive:
            train = archive['counts'].reshape(len(train_cue), BINS, REGIONS)
        with np.load(d / f'{model}-counts.npz', allow_pickle=False) as archive:
            test = archive['counts'].reshape(len(cue), BINS, REGIONS)
        for group, regions in GROUPS.items():
            path = out / f'{fold}-{model}-{group}.npz'
            values[group][model] = readout(train, train_cue, test, regions, path)
        del train, test

    for (room, cross, noise), indices in sorted(conditions.items()):
        ix = np.asarray(indices)
        if (len(ix) != 2000 or not np.array_equal(cue[ix], np.arange(len(ix)) % 4 // 2)
                or not np.array_equal(ix.reshape(-1, 4), ix[::4, None] + np.arange(4))):
            raise ValueError(f'Unexpected trial blocks in {d}: {room}, {cross}, {noise}')
        for group, models in values.items():
            records = {}
            for model, margin in models.items():
                y = margin[ix]
                hit = (y > 0) == cue[ix, None]
                contrast = y.reshape(-1, 2, 2, BINS)
                diff = contrast[:, 1] - contrast[:, 0]
                pair = (diff > 0) + 0.5 * (diff == 0)
                # Preserve all 40 trials sharing a recording number.
                records[model] = hit.reshape(50, 40, BINS).mean(1)
                for t in range(BINS):
                    rows.append(dict(fold=fold, model=model, group=group, room=room,
                                     cross=cross, noise=noise, bin=t, n=len(hit),
                                     correct=int(hit[:, t].sum()),
                                     side_pair=float(pair[:, :, t].mean()),
                                     equal=int((diff[:, :, t] == 0).sum())))
            for other in ('cut', 'acute'):
                key = (group, room, cross, noise, other)
                blocks.setdefault(key, []).append(records['joint'] - records[other])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--folds', nargs='+', type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument('--out', type=Path, default=Path('groups'))
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds):
        parser.error('Duplicate folds would change the bootstrap weights')
    args.out.mkdir(exist_ok=True, parents=True)
    rows, blocks = [], {}
    for fold in args.folds:
        evaluate_fold(args.data, args.out, fold, rows, blocks)
    write(args.out / 'groups.csv', rows)
    paired = []
    for (group, room, cross, noise, other), folds in sorted(blocks.items()):
        for t in range(BINS):
            x = [v[:, t] for v in folds]
            paired.append(dict(group=group, room=room, cross=cross, noise=noise,
                               first='joint', second=other, bin=t,
                               delta=np.mean(x), sd=bootstrap_sd(x)))
    write(args.out / 'groups-pairs.csv', paired)


if __name__ == '__main__':
    main()
