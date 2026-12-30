"""Apply the frozen group-specific joint side heads to acute counts and frozen speech scores."""
import argparse
from pathlib import Path

import numpy as np

from analysis import read, write
from apply_side import branches
from binding import trials, assess, by_recording, comparisons


def evaluate(d, groups, group, fold, out, rows, blocks):
    cols, conditions = trials(d)
    left, right = branches(cols['cue_est'])
    onebit = read(d, 'onebit')[0]
    margins = {}
    for model in ('joint', 'cut', 'acute'):
        with np.load(groups / f'{fold}-{model}-{group}.npz', allow_pickle=False) as f:
            margins[model] = f['margin']
            if model == 'joint':
                regions, w, b = f['regions'], f['w'], f['b']
    with np.load(d / 'acute-counts.npz', allow_pickle=False) as archive:
        counts = archive['counts'].reshape(-1, 10, 998)
    crossed = np.empty_like(margins['joint'], dtype=np.float64)
    for t in range(10):
        crossed[:, t] = np.einsum('nr,r->n', counts[:, t, :][:, regions], w[t]) + b[t]
    del counts
    margins['crossed'] = crossed
    np.savez_compressed(out / f'{fold}-{group}-crossed.npz', margin=crossed)

    for t in range(10):
        stats = {}
        for model, y in margins.items():
            side = y[:, t] > 0
            correct = side == cols['cue']
            hit, choice, _ = assess(onebit[np.where(side, right, left)], cols)
            for key, ix in conditions.items():
                room, cross, noise = key
                quartet = y[ix, t].reshape(-1, 2, 2)
                diff = quartet[:, 1] - quartet[:, 0]
                pair = (diff > 0) + 0.5 * (diff == 0)
                rows.append(dict(fold=fold, model=model, group=group, room=room, cross=cross,
                                 noise=noise, bin=t, n=len(ix),
                                 side_correct=int(correct[ix].sum()),
                                 side_pair=float(pair.mean()), ok=int(hit[ix].sum()),
                                 choice=int(choice[ix].sum())))
                # Each recording contains 40 trials and 20 matched cue pairs.
                stats[key, model] = by_recording(correct[ix], pair, hit[ix], choice[ix])
        for key in conditions:
            for other in ('crossed', 'cut', 'acute'):
                delta = stats[key, 'joint'] - stats[key, other]
                blocks.setdefault(key + ('joint', other, t), []).append(delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('groups', type=Path)
    parser.add_argument('--out', type=Path, default=Path('frozen-groups'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows, pairs = [], []
    for group in ('driven', 'indirect'):
        blocks = {}
        for fold in range(3):
            evaluate(args.data / str(fold), args.groups, group, fold, args.out, rows, blocks)
        for r in comparisons(blocks, ('_side', '_pair', '10', '2')):
            pairs.append(dict(first=r['first'], second=r['second'], group=group) | r)
    write(args.out / 'frozen.csv', rows)
    write(args.out / 'frozen-pairs.csv', pairs)


if __name__ == '__main__':
    main()
