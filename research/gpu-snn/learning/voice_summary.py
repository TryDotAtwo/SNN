"""Summarize recorded voice decisions without reading audio or features."""
import argparse
import csv
from pathlib import Path

import numpy as np


def quartets(path):
    blocks = {}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            block, pos = divmod(int(r['row']), 4)
            key = (r['fold'], r['model'], r['condition'], block)
            q = blocks.setdefault(key, [None] * 4)
            target, pred = int(r['target']), int(r['pred'])
            same = int(r['same_group'])
            if (q[pos] is not None or target != (0, 1, 1, 0)[pos]
                    or pred not in (0, 1) or same not in (0, 1)):
                raise ValueError(f'Invalid row in quartet {key}')
            q[pos] = (same, int(pred == target), int(r['total_ns']), int(r['encode_ns']))
    if not blocks:
        raise ValueError('Empty predictions')
    for key, q in sorted(blocks.items()):
        if None in q or len({v[0] for v in q}) != 1:
            raise ValueError(f'Incomplete or inconsistent quartet {key}')
        yield key[:3], q[0][0], q


def timing(times, percentile):
    valid = times[times >= 0]
    return float(np.percentile(valid, percentile) / 1000) if valid.size else ''


def summarize(key, blocks):
    fold, model, condition, same = key
    values = np.asarray(blocks, dtype=np.int64)
    hit = values[:, :, 1].astype(bool)
    total = values[:, :, 2]
    encode = values[:, :, 3]
    return dict(fold=fold, model=model, condition=condition, same_group=same,
                n=hit.size, correct=int(hit.sum()), accuracy=float(hit.mean()),
                pairs=2 * len(hit), both=int((hit[:, :2] & hit[:, 2:]).sum()),
                wrong=int((~hit[:, :2] & ~hit[:, 2:]).sum()),
                quartets=len(hit), full=int(hit.all(axis=1).sum()),
                reversed=int((~hit.any(axis=1)).sum()),
                p50_us=timing(total, 50), p95_us=timing(total, 95),
                encode_p50_us=timing(encode, 50),
                timed_n=int((total >= 0).sum()), encode_timed_n=int((encode >= 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    groups = {}
    for (fold, model, condition), same, q in quartets(root / 'predictions.csv'):
        for f in ('all', fold):
            for g in ('all', str(same)):
                groups.setdefault((f, model, condition, g), []).append(q)
    rows = [summarize(key, blocks) for key, blocks in sorted(groups.items())]
    with (root / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r['fold'] == r['same_group'] == 'all' and r['condition'] in ('mix', 'room'):
            print('{model} {condition} correct={correct}/{n} both={both}/{pairs} '
                  'wrong={wrong} full={full}/{quartets} reversed={reversed}'.format(**r))


if __name__ == '__main__':
    main()
