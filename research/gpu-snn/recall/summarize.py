"""Fixed-model sensitivity to deleting one test speaker across all their scenes.

Ranges are descriptive, not confidence intervals. Each deletion is matched
across all models. No speaker indices or individual predictions are exported.
"""
import argparse
from itertools import combinations
from math import isqrt
from pathlib import Path

import numpy as np

from paired import LN2, load, predictions, write


METRICS = ('accuracy', 'both', 'wrong', 'full', 'reversed', 'gain_bits')


def endpoints(pair):
    # panels.py enumerates all unordered pairs in itertools.combinations order.
    count = int(pair.max()) + 1
    people = (1 + isqrt(1 + 8 * count)) // 2
    if people * (people - 1) // 2 != count or not np.array_equal(
            np.unique(pair), np.arange(count)):
        raise ValueError('Incomplete test panel')
    edges = np.array(list(combinations(range(people), 2)), dtype=np.int64)
    return people, edges[pair]


def scores(d, arm, target):
    hit, delta, _, _ = predictions(d, arm, target)
    # Each quartet has four trials and two fixed-mixture pairs.
    return np.column_stack((
        hit.mean(axis=1),
        (hit[:, :2] & hit[:, 2:]).mean(axis=1),
        (~hit[:, :2] & ~hit[:, 2:]).mean(axis=1),
        hit.all(axis=1),
        ~hit.any(axis=1),
        1.0 - np.logaddexp(0.0, -delta).mean(axis=1) / LN2,
    ))


def accumulate(d, arms, totals):
    rows = load(d / 'test.csv')
    target = np.array([int(r['target']) for r in rows])
    people, ends = endpoints(np.array([int(r['pair']) for r in rows[::4]]))
    condition = np.array([r['condition'] for r in rows[::4]])
    same = np.array([int(r['same_group']) for r in rows[::4]])
    values = np.stack([scores(d, arm, target) for arm in arms], axis=1)

    for scene in np.unique(condition):
        for group in ('all', 1):
            keep = condition == scene
            if group != 'all':
                keep &= same == group
            pairs, v = ends[keep], values[keep]
            # Each incident quartet is removed once for each of its two
            # possible speaker deletions. Keep the model axis aligned.
            removed = np.zeros((people, len(arms), len(METRICS)), dtype=np.float64)
            for side in pairs.T:
                np.add.at(removed, side, v)
            counts = np.bincount(pairs.ravel(), minlength=people)
            totals.setdefault((scene, group), []).append(
                (len(v), v.sum(axis=0), counts, removed))


def summarize(key, pieces, arms, sensitivity, differences):
    # Concatenation makes panel-local speaker indices disjoint across folds.
    n = sum(p[0] for p in pieces)
    total = np.sum([p[1] for p in pieces], axis=0)
    left = n - np.concatenate([p[2] for p in pieces])
    removed = np.concatenate([p[3] for p in pieces], axis=0)
    if np.any(left == 0):
        raise ValueError('A speaker deletion leaves no test quartets')
    common = dict(condition=key[0], same_group=key[1], n=n,
                  n_min=int(left.min()), n_max=int(left.max()))

    def report(full, deleted):
        out = {}
        for k, name in enumerate(METRICS):
            out[name] = float(full[k] / n)
            values = (full[k] - deleted[:, k]) / left
            out[name + '_min'] = float(values.min())
            out[name + '_max'] = float(values.max())
        return out

    for i, arm in enumerate(arms):
        sensitivity.append(dict(arm=arm, **common, **report(total[i], removed[:, i])))
    for i, j in combinations(range(len(arms)), 2):
        # Subtract aligned contributions BEFORE taking extrema.
        delta = report(total[i] - total[j], removed[:, i] - removed[:, j])
        differences.append(dict(first=arms[i], second=arms[j], **common, **delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--arms', nargs='+', required=True)
    args = parser.parse_args()
    arms = list(dict.fromkeys(args.arms))
    totals = {}
    for fold in range(3):
        accumulate(args.trials / str(fold), arms, totals)
    sensitivity, differences = [], []
    for key, pieces in totals.items():
        summarize(key, pieces, arms, sensitivity, differences)
    args.report.mkdir(parents=True, exist_ok=True)
    write(args.report / 'sensitivity.csv', sensitivity)
    write(args.report / 'differences.csv', differences)


if __name__ == '__main__':
    main()
