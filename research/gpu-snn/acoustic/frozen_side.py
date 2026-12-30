"""Apply the frozen joint side heads to acute counts and frozen speech scores."""
import argparse
from pathlib import Path

import numpy as np

from analysis import read, write
from apply_side import branches
from binding import trials, assess, by_recording, comparisons


def crossed(d):
    with np.load(d / 'joint-side.npz', allow_pickle=False) as heads:
        w, b = heads['w'], heads['b']
    with np.load(d / 'acute-counts.npz', allow_pickle=False) as archive:
        x = archive['counts'].reshape(-1, 10, 998)
    return np.einsum('ntr,tr->nt', x, w) + b[None]


def evaluate(d, fold, out, rows, blocks):
    cols, conditions = trials(d)
    left, right = branches(cols['cue_est'])
    onebit = read(d, 'onebit')[0]
    margins = {'crossed': crossed(d)}
    np.savez_compressed(out / f'{fold}-crossed.npz', margin=margins['crossed'])
    for model in ('joint', 'acute'):
        with np.load(d / f'{model}-timeline.npz', allow_pickle=False) as archive:
            margins[model] = archive['margin']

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
                rows.append(dict(fold=fold, model=model, room=room, cross=cross,
                                 noise=noise, bin=t, n=len(ix),
                                 side_correct=int(correct[ix].sum()),
                                 side_pair=float(pair.mean()), ok=int(hit[ix].sum()),
                                 choice=int(choice[ix].sum())))
                # Each recording contains 40 trials and 20 matched cue pairs.
                stats[key, model] = by_recording(correct[ix], pair, hit[ix], choice[ix])
        for key in conditions:
            for model in ('joint', 'acute'):
                delta = stats[key, model] - stats[key, 'crossed']
                blocks.setdefault(key + (model, 'crossed', t), []).append(delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=Path('frozen'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows, blocks = [], {}
    for fold in range(3):
        evaluate(args.data / str(fold), fold, args.out, rows, blocks)
    write(args.out / 'frozen.csv', rows)
    pairs = comparisons(blocks, ('_side', '_pair', '10', '2'))
    write(args.out / 'frozen-pairs.csv',
          [dict(first=r['first'], second=r['second']) | r for r in pairs])


if __name__ == '__main__':
    main()
