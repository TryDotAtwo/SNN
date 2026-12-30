"""Restore only the voice input gains in private inference copies, without fitting."""
import argparse
import csv
import ctypes
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate import CLASSES, base
from witness import profile
from paired import write


# training/shd/shd_full_cuda.cu: constexpr float input_gain = 0.22f.
INITIAL = np.float32(0.22)


def mix_labels(d, split):
    with (d / f'{split}.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    n = sum(r['condition'] == 'mix' for r in rows)
    if not n or any(int(r['row']) != i or (r['condition'] == 'mix') != (i < n)
                    for i, r in enumerate(rows)):
        raise ValueError('Expected ordered mix prefix')
    if (d / f'{split}.u8').stat().st_size != len(rows) * base.T * base.NF:
        raise ValueError('Unexpected packet extent')
    return np.array([int(r['target']) for r in rows[:n]], dtype=np.uint8)


def restore(d, dest, arm, edges, readout_end):
    project, = [s.split(',') for s in (d / f'{arm}.log').read_text().splitlines()
                if s.startswith('PROJECT,')]
    count, removed, warps, stride, first, bias, reverse = map(int, project[2:])
    if (project[1] != 'joint' or removed != 0 or warps <= 0 or stride <= 0
            or count != warps * (bias - first + stride - reverse)):
        raise ValueError('Unexpected PROJECT layout')
    model = d / arm
    summary = dict(s.split('=', 1) for s in (model / 'summary.txt').read_text().splitlines())
    path = model / 'weights.f32le'
    if int(summary['classes']) != CLASSES or path.stat().st_size != 4 * int(summary['parameters']):
        raise ValueError('Unexpected checkpoint dimensions')
    w = np.fromfile(path, dtype='<f4')
    # From the tail: directed edges, three quantization steps per warp,
    # then the per-port gains. The inference head is left untouched.
    stop = len(w) - edges - 3 * warps
    start = stop - base.NF
    if start < max(warps * stride, readout_end) or not np.isfinite(w).all():
        raise ValueError('Invalid weight layout or nonfinite checkpoint')
    gain = w[start:stop].astype(np.float64)
    if len(gain) != base.NF or np.any((gain < 0) | (gain > 2)):
        raise ValueError('Invalid input gain range')
    delta = float(INITIAL) - gain
    w[start:stop] = INITIAL
    dest.mkdir(exist_ok=True, parents=True)
    w.tofile(dest / 'weights.f32le')
    return dict(fold=int(d.name), arm=arm, n=len(gain), zero=int((gain == 0).sum()),
                mean=gain.mean(), minimum=gain.min(), maximum=gain.max(), std=gain.std(),
                restored=float(INITIAL), changed=int(np.count_nonzero(delta)),
                delta_l1=np.abs(delta).sum(), delta_l2=np.linalg.norm(delta),
                delta_maxabs=np.abs(delta).max())


def replay(build, scratch, out, arm, split, n, width):
    counts = np.empty((n, width), dtype=np.uint32)
    # The model path is absolute. Only the packet link lives in scratch.
    logits, times, _ = base.scores(build, scratch, str(out / arm), 31, split,
                                   counts=counts, export_graph=False)
    if not np.isfinite(logits).all() or counts.max() > np.iinfo(np.uint16).max:
        raise ValueError('Invalid readout or counts outside uint16')
    base.save(out, arm, logits, times, split)
    np.save(out / f'{arm}-{split}-counts.npy', counts.astype(np.uint16), allow_pickle=False)


def run(root):
    build = root / 'build'
    work = root / 'restore'
    lib = ctypes.CDLL(str(build / 'clock/libshd_cuda.so'))
    width = lib.study_width()
    readout_end = lib.study_offset() + (width + 1) * CLASSES
    base.CLASSES = CLASSES
    for key in ('STUDY_TRAIN_ARM', 'STUDY_SPLIT', 'SNN_RETAIN', 'SNN_PARTITION'):
        os.environ.pop(key, None)
    stats = []
    for fold in range(3):
        d, out = root / 'trials' / str(fold), work / str(fold)
        labels = {part: mix_labels(d, part) for part in ('train', 'test')}
        base.labels = lambda directory, split: labels[split]
        with TemporaryDirectory(dir=d) as tmp:
            scratch = Path(tmp)
            for split in labels:
                os.link(d / f'{split}.u8', scratch / f'{split}.u8')
            for arm in ('joint', 'blocks'):
                if arm == 'blocks':
                    os.environ['SNN_PARTITION'] = str((root / 'partition.txt').resolve(strict=True))
                else:
                    os.environ.pop('SNN_PARTITION', None)
                shape = profile(root, arm)
                if width != 10 * len(shape) or not np.array_equal(shape['roi'], np.arange(len(shape))):
                    raise ValueError('Graph and clock feature layout disagree')
                edges = int(shape['degree'].sum())
                stats.append(restore(d, out / arm, arm, edges, readout_end))
                for split, y in labels.items():
                    replay(build, scratch, out, arm, split, len(y), width)
    write(work / 'gains.csv', stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(parser.parse_args().root.resolve())
