"""Read out fixed onebit speech scores with a side decision from each bin."""
import argparse
import csv
from pathlib import Path

import numpy as np

from analysis import read, write
from binding import trials, assess, contrast, by_recording, comparisons


PAIRS = (('joint', 'cut'), ('joint', 'acute'), ('joint', 'left'),
         ('joint', 'sensor'), ('cut', 'left'), ('acute', 'left'))


def branches(estimate):
    # i and i xor 2 have identical late speech and differ only in the cue.
    idx = np.arange(len(estimate))
    mate = idx ^ 2
    if not (np.isin(estimate, [0, 1]).all() and
            np.array_equal(estimate[mate], 1 - estimate)):
        raise ValueError('Missing complementary onebit orientations')
    left = np.where(estimate == 0, idx, mate)
    return left, left ^ 2


def decisions(d, estimate):
    for model in ('joint', 'acute', 'cut'):
        with np.load(d / f'{model}-timeline.npz', allow_pickle=False) as archive:
            margin = archive['margin']
        if margin.shape != (len(estimate), 10):
            raise ValueError(f'Unexpected timeline shape for {model}')
        yield model, margin > 0
    yield 'sensor', np.broadcast_to(estimate[:, None], (len(estimate), 10))
    yield 'left', np.zeros((len(estimate), 10), dtype=bool)


def evaluate(d, fold, summary, blocks, writer):
    cols, conditions = trials(d)
    estimate = cols['cue_est']
    left, right = branches(estimate)
    onebit = read(d, 'onebit')[0]
    stats = {}
    for model, bits in decisions(d, estimate):
        preds = np.empty(bits.shape, dtype=int)
        for t in range(10):
            bit = bits[:, t]
            scores = onebit[np.where(bit, right, left)]
            preds[:, t] = scores.argmax(axis=1)
            hit, choice, diff = assess(scores, cols)
            for key, ix in sorted(conditions.items()):
                room, cross, noise = key
                h, q = hit[ix], choice[ix]
                _, direction = contrast(diff[ix])
                summary.append(dict(fold=fold, model=model, room=room, cross=cross,
                                    noise=noise, bin=t, n=len(ix), ok=int(h.sum()),
                                    choice=int(q.sum()),
                                    all10=int(h.reshape(-1, 4).all(axis=1).sum()),
                                    all2=int(q.reshape(-1, 4).all(axis=1).sum()),
                                    side_correct=int((bit[ix] == cols['cue'][ix]).sum())))
                stats[key, model, t] = by_recording(h, q, direction)
        for i, pred in enumerate(preds):
            writer.writerow([fold, model, i, *bits[i].astype(int).tolist(), *pred.tolist()])
    for key in conditions:
        for a, b in PAIRS:
            for t in range(10):
                delta = stats[key, a, t] - stats[key, b, t]
                blocks.setdefault(key + (a, b, t), []).append(delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', type=Path, default=Path('apply'))
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    summary, blocks = [], {}
    with (out / 'apply-decisions.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['fold', 'model', 'row'] + [f'bit{i}' for i in range(10)]
                        + [f'pred{i}' for i in range(10)])
        for fold in range(3):
            evaluate(args.data / str(fold), fold, summary, blocks, writer)
    write(out / 'apply.csv', summary)
    write(out / 'apply-pairs.csv', comparisons(blocks, ('10', '2', '_side_pair')))


if __name__ == '__main__':
    main()
