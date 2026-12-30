"""Separate address-dependent offsets from loss of the stored bit."""
import argparse
import csv
from pathlib import Path

import numpy as np

from crossover import apply, table
from paired import load, write
from residual import fisher


def fit(train, labels, address, proposal, count):
    # Only training counts enter the centers. The stored bit is used for
    # checking design balance and fitting the two discriminants.
    bit = labels ^ proposal
    centers = np.empty((count, 2, train.shape[1]), dtype=np.float64)
    heads = []
    for b in (0, 1):
        group = proposal == b
        if not group.any():
            raise ValueError('No training rows for this proposal')
        centers[:, b] = train[group].mean(axis=0)
        for a in np.unique(address[group]):
            ix = group & (address == a)
            if 2 * bit[ix].sum() != ix.sum():
                raise ValueError('Unbalanced training bits within address and proposal')
            centers[a, b] = train[ix].mean(axis=0)
        x = train[group] - centers[address[group], b]
        heads.append(fisher(x, bit[group]))
    fitted, bias = map(np.array, zip(*heads))
    return centers, fitted, bias


def evaluate(path, arm, epoch, training, testing, count):
    y, addr, prop = training[:3]
    target, address, b, fresh = testing[:4]
    with np.load(path / 'answers.npz', allow_pickle=False) as data:
        train, test = data['sound_train'], data['sound_test']
        raw, native = data['sound_refit'], data['native']
        original = data['sound_fitted']

    centers, fitted, bias = fit(train, y, addr, prop, count)
    x = test - centers[address, b]
    centered = apply(fitted, bias, x, b, b)
    transferred = apply(original, np.zeros_like(bias), x, b, b)
    np.savez_compressed(path / 'offset.npz', centers=centers, fitted=fitted,
                        bias=bias, centered=centered, transferred=transferred)

    # Labels and novelty on the held-out stream enter only the report.
    valid = fresh == 1
    if not np.all(valid.reshape(-1, 4) == valid[::4, None]):
        raise ValueError('Partial novelty quartet')
    ix = np.flatnonzero(valid).reshape(-1, 4)
    first, second = ix[:, :2].ravel(), ix[:, 2:].ravel()
    bit = target ^ b
    if not (np.array_equal(address[first], address[second])
            and np.array_equal(b[first], b[second])
            and np.array_equal(bit[first], 1 - bit[second])):
        raise ValueError('Unmatched crossover pairs')
    one = np.where(bit[first] == 1, first, second)
    zero = np.where(bit[first] == 0, first, second)
    hit = centered[valid] == target[valid]
    row = dict(training=arm, epoch=epoch, n=int(valid.sum()),
               correct_native=int((native[valid] == target[valid]).sum()),
               correct_raw=int((raw[valid] == target[valid]).sum()),
               correct_centered=int(hit.sum()),
               correct_transferred=int((transferred[valid] == target[valid]).sum()),
               centered_full=int(hit.reshape(-1, 4).all(axis=1).sum()),
               pairs=len(one),
               n_collisions=int(np.all(test[one] == test[zero], axis=1).sum()))
    for name, values, weights in (('raw', test, original), ('centered', x, fitted)):
        projection = (values * weights[b]).sum(axis=1)
        hi, lo = projection[one], projection[zero]
        row[name + '_forward'] = int((hi > lo).sum())
        row[name + '_reverse'] = int((hi < lo).sum())
        row[name + '_equal'] = int((hi == lo).sum())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    work = args.root / 'age'
    index = work / 'age.csv'
    if not index.exists():
        print('ALREADY_MATCHED: no age.csv')
        return
    d = args.root / 'queries' / '0'
    with (d / 'ports.txt').open() as f:
        count = int(f.readline())
    training = table([r for r in load(d / 'train.csv') if r['condition'] == 'other20'])
    testing = table(load(args.root / 'crossover' / 'test.csv'))
    rows = []
    with index.open(newline='') as f:
        for record in csv.DictReader(f):
            arm, epoch = record['training'], int(record['epoch'])
            path = work / arm / f'epoch-{epoch}'
            rows.append(evaluate(path, arm, epoch, training, testing, count))
    write(work / 'offset.csv', rows)


if __name__ == '__main__':
    main()
