"""Evaluate binary query checkpoints with the existing single-packet receiver."""
import argparse
import csv
import os
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recall'))
from evaluate import base, labels, CLASSES


KEYS = ['model', 'library', 'split', 'mask']
DETAIL = KEYS + ['row', 'pred', 'time_ns', 'score0', 'score1', 'margin',
                 'true', 'condition', 'address', 'load', 'new']
SUMMARY = KEYS + ['condition', 'load', 'new', 'n', 'correct', 'accuracy', 'errors',
                  'pairs', 'both', 'wrong', 'both_rate', 'wrong_rate', 'quartets',
                  'full', 'reversed', 'full_rate', 'reversed_rate', 'p50_us', 'p95_us']


@contextmanager
def library(build, kind):
    # network.scores resolves the installed binary under BUILD/clock.
    if kind == 'clock':
        yield build
    else:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'clock').symlink_to((build / kind).resolve(strict=True),
                                        target_is_directory=True)
            yield root


def load_panel(d, split):
    with (d / f'{split}.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    n = len(rows)
    if not n or n % 4 or (d / f'{split}.u8').stat().st_size != n * base.T * base.NF:
        raise ValueError('Expected a nonempty panel of complete packet quartets')
    target = labels(d, split)
    groups = {}
    for start in range(0, n, 4):
        r = rows[start]
        key = (r['condition'], int(r['load']), int(r['address']), int(r['new']))
        condition, load, address, new = key
        if new not in (0, 1) or load <= 0 or address < 0:
            raise ValueError(f'Invalid query metadata at row {start}')
        block = target[start:start+4].reshape(2, 2)
        if (not np.isin(block, (0, 1)).all() or block.sum() != 2
                or np.any(block[0] == block[1]) or np.any(block[:, 0] == block[:, 1])):
            raise ValueError(f'Unbalanced or nonalternating quartet at row {start}')
        for k in range(4):
            i = start + k
            q = rows[i]
            x, b = divmod(k, 2)
            if (int(q['row']) != i or int(q['cue']) != x or int(q['flip']) != b
                    or (q['condition'], int(q['load']), int(q['address']), int(q['new'])) != key):
                raise ValueError(f'Invalid query quartet at row {i}')
        for scene in ('all', condition):
            for size in ('all', load):
                for fresh in (('all', 1) if new else ('all',)):
                    groups.setdefault((scene, size, fresh), []).append(start // 4)
    return rows, target, groups


def summarize(writer, key, groups, hit, ns):
    results = hit.reshape(-1, 4)
    times = ns.reshape(-1, 4)
    for group, indices in groups.items():
        q = results[indices]
        # Same B, complementary stored bit: (00,10) and (01,11).
        both = int((q[:, :2] & q[:, 2:]).sum())
        wrong = int((~q[:, :2] & ~q[:, 2:]).sum())
        full = int(q.all(axis=1).sum())
        reversed_count = int((~q.any(axis=1)).sum())
        quartets = len(q)
        pairs = 2 * quartets
        correct = int(q.sum())
        p50, p95 = np.percentile(times[indices], [50, 95]) / 1000
        writer.writerow([*key, *group, q.size, correct, correct / q.size,
                         q.size - correct, pairs, both, wrong, both / pairs,
                         wrong / pairs, quartets, full, reversed_count,
                         full / quartets, reversed_count / quartets, p50, p95])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--partition', type=Path)
    parser.add_argument('--ablate', nargs='+', type=int, default=[31])
    parser.add_argument('--library', choices=('clock', 'async'), default='clock')
    args = parser.parse_args()
    base.CLASSES = CLASSES
    base.labels = labels
    if args.partition is None:
        os.environ.pop('SNN_PARTITION', None)
    else:
        os.environ['SNN_PARTITION'] = str(args.partition.resolve(strict=True))
    d = args.data.resolve()
    rows, target, groups = load_panel(d, args.split)
    args.out.mkdir(exist_ok=True, parents=True)
    with library(args.build.resolve(), args.library) as build, \
            (args.out / 'predictions.csv').open('w', newline='') as pf, \
            (args.out / 'summary.csv').open('w', newline='') as sf:
        detail, summary = csv.writer(pf), csv.writer(sf)
        detail.writerow(DETAIL)
        summary.writerow(SUMMARY)
        for model in dict.fromkeys(args.models):
            for mask in dict.fromkeys(args.ablate):
                scores, ns, _ = base.scores(build, d, model, mask, args.split,
                                            export_graph=False)
                if not np.isfinite(scores).all() or (ns < 0).any():
                    raise ValueError('Invalid logits or per-call times')
                pred = scores.argmax(axis=1)
                key = (model, args.library, args.split, mask)
                for i, r in enumerate(rows):
                    a, b = scores[i].tolist()
                    detail.writerow([*key, i, pred[i], ns[i], a, b, b - a, target[i],
                                     r['condition'], r['address'], r['load'], r['new']])
                summarize(summary, key, groups, pred == target, ns)
                pf.flush()
                sf.flush()


if __name__ == '__main__':
    main()
