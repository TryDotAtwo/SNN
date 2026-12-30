"""Compile the same causal CPU rule for each learned paired-port table."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def export(fit, header):
    task = json.loads(fit.read_text())['task']
    signs = {int(k): int(v) for k, v in task['signs'].items()}
    away = {int(k): int(v) for k, v in task['away'].items()}
    width = 2 * len(signs)
    if (not width or set(away) != set(signs) or
            set(away.values()) | set(signs) != set(range(width))):
        raise ValueError('Expected one disjoint alternate port per write channel')
    source = [0] * width
    invert = [0] * ((width + 7) // 8)
    for src, sign in signs.items():
        if sign not in (-1, 1):
            raise ValueError('Invalid learned orientation')
        for key in (src, away[src]):
            source[key] = src
            # identify() stores 2*y(high,low)-1. Negative reverses XOR.
            invert[key // 8] |= int(sign < 0) << (key % 8)
    onset, switch = int(task['onset']), int(task['switch'])
    half = switch - onset
    frames = onset + 2 * half
    last_start = onset - 2 * half
    high = int(task['high'])
    if half <= 0 or last_start < 0 or not 0 < int(task['low']) < high <= 255:
        raise ValueError('Invalid two-phase contract')
    bits = next(b for b in (8, 16, 32, 64) if max(source) < 1 << b)
    header.write_text(
        f'constexpr std::size_t channels={width}, frames={frames}, '
        f'onset={onset}, last_start={last_start};\n'
        f'constexpr std::uint8_t high_level={high};\n'
        f'constexpr std::uint{bits}_t source_port[]={{'
        + ','.join(map(str, source)) + '};\n'
        + 'constexpr std::uint8_t invert[]={' + ','.join(map(str, invert)) + '};\n')
    return dict(packet_bytes=frames * width, packet_frames=frames,
                write_frames_scanned=last_start + 1, answer_frame=onset,
                frames_available=onset + 1, frames_examined=last_start + 2)


def run(d, model):
    destination = d / 'direct-test.csv'
    with TemporaryDirectory() as tmp:
        temp = Path(tmp)
        meta = export(d / model / 'fit.json', temp / 'direct_fit.hpp')
        exe = temp / 'direct'
        subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3',
                        '-march=native', '-I', str(temp),
                        str(Path(__file__).with_name('direct.cpp')), '-o', str(exe)],
                       check=True)
        sizes = subprocess.check_output([exe, d / 'test.u8', destination], text=True)
    history, lut, signs, level = map(int, sizes.split())
    # The classifier has already exited. Labels are used only for evaluation.
    with (d / 'test.csv').open(newline='') as truth, destination.open(newline='') as results:
        correct = 0
        times = []
        for i, (row, pred) in enumerate(zip(csv.DictReader(truth), csv.DictReader(results),
                                            strict=True)):
            if int(row['row']) != i or int(pred['row']) != i:
                raise ValueError('Row alignment')
            correct += int(row['target']) == int(pred['pred'])
            times.append(int(pred['time_ns']))
    n = len(times)
    p50, p95 = np.percentile(times, [50, 95])
    return dict(data=str(d), model=model, n=n, correct=correct, accuracy=correct / n,
                p50_us=p50 / 1000, p95_us=p95 / 1000, state_bytes=history,
                source_bytes=lut, orientation_bytes=signs, level_bytes=level,
                parameter_bytes=lut + signs + level,
                total_bytes=history + lut + signs + level, **meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', nargs='+', type=Path)
    parser.add_argument('--model', default='connected')
    parser.add_argument('--out', type=Path, default=Path('direct-summary.csv'))
    args = parser.parse_args()
    rows = [run(d, args.model) for d in args.data]
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r['data'], r['correct'], '/', r['n'], 'p50_us', r['p50_us'],
              'p95_us', r['p95_us'], 'state_bytes', r['state_bytes'],
              'parameter_bytes', r['parameter_bytes'], 'answer_frame', r['answer_frame'])


if __name__ == '__main__':
    main()
