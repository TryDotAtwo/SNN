"""Offline cue-by-assignment contrasts from saved delayed digit scores."""
import argparse
import csv
from pathlib import Path

import numpy as np

from analysis import read, write, bootstrap_sd


PAIRS = (('joint', 'cut'), ('joint', 'acute'), ('joint', 'onebit'),
         ('joint-sensor', 'joint-gated'), ('joint-sensor', 'cut-sensor'),
         ('cut-sensor', 'cut-gated'))


def trials(d):
    with (d / 'test.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    cols = {key: np.array([int(r[key]) for r in rows])
            for key in ('row', 'cue', 'flip', 'target', 'other', 'rep', 'cue_est')}
    idx = np.arange(len(rows))
    if not (np.array_equal(cols['row'], idx) and
            np.array_equal(cols['cue'], idx % 4 // 2) and
            np.array_equal(cols['flip'], idx % 2)):
        raise ValueError(f'Unexpected quartet order in {d}')
    conditions = {}
    for i, r in enumerate(rows):
        key = (r['room'], int(r['cross']), int(r['noise']))
        conditions.setdefault(key, []).append(i)
    for key, indices in conditions.items():
        ix = np.asarray(indices)
        if not (np.array_equal(ix.reshape(-1, 4), ix[::4, None] + np.arange(4))
                and np.array_equal(cols['rep'][ix], np.repeat(np.arange(50), 40))):
            raise ValueError(f'Unexpected recording blocks in {d}: {key}')
        conditions[key] = ix
    return cols, conditions


def sensor(d, arm, cue_est, gated, rev):
    # Match routing.relay's first-bin matmul, dtype and array layout.
    with np.load(d / f'{arm}-side.npz', allow_pickle=False) as h:
        w, b = h['w'][0], h['b'][0]
    with np.load(d / f'{arm}-counts.npz', allow_pickle=False) as f:
        x = f['counts'].reshape(-1, 10, 998)
    side = x[:, 0] @ w + b > 0
    use_gated = side == cue_est
    return np.where(use_gated[:, None], gated, rev), side, use_gated


def predictions(d, fold, cue_est, writer):
    for name in ('joint', 'acute', 'cut', 'local', 'spatial', 'onebit'):
        yield name, read(d, name)[0]
    for arm in ('joint', 'cut'):
        yield arm + '-pooled', read(d, arm + '-pooled')[0]
        gated = read(d, arm + '-gated')[0]
        rev = read(d, arm + '-reversed')[0]
        yield arm + '-gated', gated
        yield arm + '-reversed', rev
        scores, side, use_gated = sensor(d, arm, cue_est, gated, rev)
        model = arm + '-sensor'
        for i, row in enumerate(scores):
            writer.writerow([fold, model, i, int(side[i]), int(cue_est[i]),
                             int(use_gated[i]), int(row.argmax()), *row.tolist()])
        yield model, scores


def assess(scores, cols):
    y, other, idx = cols['target'], cols['other'], cols['row']
    scores = scores.astype(np.float64)
    hit = scores.argmax(axis=1) == y
    diff = scores[idx, y] - scores[idx, other]
    choice = (diff > 0) | ((diff == 0) & (y < other))
    return hit, choice, diff


def contrast(diff):
    D = diff.reshape(-1, 4).sum(axis=1, dtype=np.float64)
    return D, (D > 0) + 0.5 * (D == 0)


def by_recording(*values):
    # Each recording number contributes 40 trials or 10 quartets.
    return np.stack([v.reshape(50, -1).mean(axis=1) for v in values])


def comparisons(blocks, suffixes):
    paired = []
    for (room, cross, noise, first, second, *bins), folds in sorted(blocks.items()):
        rec = dict(room=room, cross=cross, noise=noise, first=first, second=second)
        if bins:
            rec['bin'] = bins[0]
        for k, suffix in enumerate(suffixes):
            x = [v[k] for v in folds]
            rec['delta' + suffix] = float(np.mean(x))
            rec['sd' + suffix] = bootstrap_sd(x)
        paired.append(rec)
    return paired


def evaluate(d, fold, summary, blocks, quartets, sensors):
    cols, conditions = trials(d)
    stats = {}
    for model, scores in predictions(d, fold, cols['cue_est'], sensors):
        hit, choice, diff = assess(scores, cols)
        for key, ix in sorted(conditions.items()):
            room, cross, noise = key
            q = choice[ix].reshape(-1, 4)
            right = (q[:, :2] & q[:, 2:]).sum()
            wrong = (~q[:, :2] & ~q[:, 2:]).sum()
            D, direction = contrast(diff[ix])
            for i, value in zip(ix[::4], D):
                quartets.writerow([fold, model, room, cross, noise, cols['rep'][i],
                                   i // 4, i, float(value)])
            summary.append(dict(fold=fold, model=model, room=room, cross=cross,
                                noise=noise, n=len(ix), ok=int(hit[ix].sum()),
                                choice=int(q.sum()), both_right=int(right),
                                both_wrong=int(wrong), rest=int(len(ix) // 2 - right - wrong),
                                all2=int(q.all(axis=1).sum()), positive=int((D > 0).sum()),
                                equal=int((D == 0).sum()), quartets=len(D),
                                side_pair=float(direction.mean())))
            stats[key, model] = by_recording(hit[ix], choice[ix], direction)
    for key in conditions:
        for a, b in PAIRS:
            blocks.setdefault(key + (a, b), []).append(stats[key, a] - stats[key, b])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=Path('binding'))
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    summary, blocks = [], {}
    with (out / 'binding-quartets.csv').open('w', newline='') as qf, \
            (out / 'binding-sensor.csv').open('w', newline='') as sf:
        quartets, sensors = csv.writer(qf), csv.writer(sf)
        quartets.writerow(['fold', 'model', 'room', 'cross', 'noise', 'rep',
                           'quartet', 'first_row', 'D'])
        sensors.writerow(['fold', 'model', 'row', 'side', 'cue_est', 'use_gated',
                          'pred'] + [f'score{i}' for i in range(10)])
        for fold in range(3):
            evaluate(args.data / str(fold), fold, summary, blocks, quartets, sensors)
    write(out / 'binding.csv', summary)
    write(out / 'binding-pairs.csv', comparisons(blocks, ('10', '2', '_side_pair')))


if __name__ == '__main__':
    main()
