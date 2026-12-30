"""Compare compact binary inference with saved full-clock decisions and logits."""
import argparse
import csv
import ctypes as c
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from score import base, labels, CLASSES, load_panel


def api(build):
    lib = c.CDLL(str(build / 'libsmall.so'))
    p = c.c_void_p
    for name, args, result in (
        ('small_create', [c.c_char_p], p),
        ('small_error', [], c.c_char_p),
        ('small_infer', [p, p], c.c_int),
        ('small_read', [p, p, p], c.c_int),
        ('small_free', [p], None),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def count_check(build, d, layout, rows, packets, first, observed):
    # Replay only the selected complete quartet on the original clock.
    with TemporaryDirectory(dir=d) as tmp:
        path = Path(tmp)
        (path / layout).symlink_to(d / layout, target_is_directory=True)
        packets[first:first+4].tofile(path / 'test.u8')
        with (path / 'test.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            for i, row in enumerate(rows[first:first+4]):
                writer.writerow(dict(row, row=i))
        full = np.empty_like(observed)
        base.scores(build, path, layout, 31, 'test', counts=full, export_graph=False)
    return dict(count_first_row=first, count_load=int(rows[first]['load']),
                count_values=int(full.size),
                count_differences=int(np.count_nonzero(full != observed)))


def reference(d, layout, n):
    with (d / f'{layout}-test' / 'predictions.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f)
                if r['model'] == layout and r['split'] == 'test'
                and r['library'] == 'clock' and int(r['mask']) == 31]
    if len(rows) != n or any(int(r['row']) != i for i, r in enumerate(rows)):
        raise ValueError('Expected one complete ordered full-clock reference')
    return (np.array([int(r['pred']) for r in rows]),
            np.array([[r['score0'], r['score1']] for r in rows], dtype=np.float32))


def measure(lib, build, d, layout, width, compare_counts):
    rows, target, _ = load_panel(d, 'test')
    n = len(rows)
    packets = np.memmap(d / 'test.u8', dtype='u1', mode='r', shape=(n, base.T, base.NF))
    expected, original = reference(d, layout, n)
    first = n
    if compare_counts:
        # max keeps the first tied quartet in storage order.
        first = max((i for i in range(0, n, 4) if int(rows[i]['remote']) == 1),
                    key=lambda i: int(rows[i]['load']))
        counts = np.empty((4, width), dtype=np.uint32)
    pred = np.empty(n, dtype=np.int32)
    logits = np.empty((n, CLASSES), dtype=np.float32)
    ns = np.empty(n, dtype=np.int64)
    create, infer, read = lib.small_create, lib.small_infer, lib.small_read
    plan = os.fsencode(d / layout / 'plan.bin')
    start = time.perf_counter_ns()
    handle = create(plan)
    create_ns = time.perf_counter_ns() - start
    if not handle:
        raise RuntimeError(lib.small_error())
    try:
        for j in np.random.default_rng(base.SEED).permutation(n):
            src = packets[j].ctypes.data
            start = time.perf_counter_ns()
            answer = infer(handle, src)
            elapsed = time.perf_counter_ns() - start
            if answer < 0:
                raise RuntimeError(lib.small_error())
            pred[j], ns[j] = answer, elapsed
            dst = counts[j-first].ctypes.data if first <= j < first + 4 else None
            if read(handle, logits[j].ctypes.data, dst):
                raise RuntimeError(lib.small_error())
    finally:
        lib.small_free(handle)

    out = d / 'small'
    out.mkdir(exist_ok=True)
    with (out / 'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['row', 'pred', 'time_ns', 'score0', 'score1'])
        for i in range(n):
            writer.writerow([i, pred[i], ns[i], *logits[i].tolist()])

    hit = pred == target
    p50, p95 = np.percentile(ns, [50, 95]) / 1000
    different = logits != original
    delta = np.abs(logits.astype(np.float64) - original)
    info = dict(model=layout, n=n, correct=int(hit.sum()), accuracy=float(hit.mean()),
                quartets=n // 4, full=int(hit.reshape(-1, 4).all(1).sum()),
                create_ns=create_ns, p50_us=float(p50), p95_us=float(p95),
                class_differences=int((pred != expected).sum()),
                logit_differences=int(different.sum()),
                score0_differences=int(different[:, 0].sum()),
                score1_differences=int(different[:, 1].sum()),
                max_abs=float(delta.max()) if np.isfinite(delta).all() else None,
                readout_disagreements=int((pred != logits.argmax(1)).sum()))
    if compare_counts:
        info.update(count_check(build, d, layout, rows, packets, first, counts))
    info['match'] = not any(info[k] for k in
                            ('class_differences', 'logit_differences', 'readout_disagreements'))
    info['match'] &= info.get('count_differences', 0) == 0
    text = json.dumps(info, allow_nan=False)
    (out / 'summary.json').write_text(text + '\n')
    print('MATCH' if info['match'] else 'MISMATCH', d.name, text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('data', nargs='+', type=Path)
    parser.add_argument('--layout', default='connected')
    args = parser.parse_args()
    base.CLASSES, base.labels = CLASSES, labels
    os.environ.pop('SNN_PARTITION', None)
    if args.layout == 'partitioned':
        os.environ['SNN_PARTITION'] = str(Path('partition.txt').resolve(strict=True))
    with (Path(args.layout) / 'meta.csv').open(newline='') as f:
        meta = {r['key']: int(r['value']) for r in csv.DictReader(f)}
    build = args.build.resolve()
    lib = api(build)
    for i, d in enumerate(args.data):
        measure(lib, build, d.resolve(), args.layout, meta['width'], i == 0)


if __name__ == '__main__':
    main()
