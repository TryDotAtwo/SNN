"""Offline diagnostic heads on equally binned recall observations.

Each variant is fitted from scratch. Only frozen test observations enter
the test pass. No online timings are inferred from these batched probes.
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from compact import BANDS, BATCH, EPOCHS, SEED, Compact, transform
from witness import profile, read_counts
from paired import load


def features(d, part, arm, gap, shape_dir):
    if arm == 'input':
        raw = np.memmap(d / f'{part}.u8', mode='c', dtype='u1').reshape(-1, 100, 2 * BANDS)
        # compact.transform takes log1p before any averaging.
        return torch.cat([
            transform(raw[j:j+BATCH]).reshape(-1, 3, BANDS, 4, 10).mean(-1)
            for j in range(0, len(raw), BATCH)
        ])

    counts = read_counts(d, arm, part)
    cells = profile(shape_dir, arm)['cells']
    ports = np.arange(2 * BANDS) * len(cells) // (2 * BANDS)

    def branch(interval, indices):
        # Slice time first. Index only the last axis with an array.
        x = counts[:, interval, :][:, :, indices].astype(np.float32)
        x *= 8
        x /= (10 * cells[indices]).astype(np.float32)
        return torch.from_numpy(x).transpose(1, 2)

    even, odd = ports[::2], ports[1::2]
    if gap:
        ref = branch(slice(5, 6), even).expand(-1, -1, 4)
    else:
        ref = branch(slice(0, 4), even)
    late = slice(6, 10)
    return torch.stack((ref, branch(late, even), branch(late, odd)), dim=1).contiguous()


def labels(d, part):
    rows = load(d / f'{part}.csv')
    return torch.tensor([int(r['target']) for r in rows], dtype=torch.long)


def train(d, name, x, y, xv, yv):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = Compact()
    opt = torch.optim.Adam(net.parameters())
    loss = nn.CrossEntropyLoss()
    best = None
    begin = time.perf_counter()
    with (d/f'{name}-epochs.csv').open('w',newline='') as log:
        writer = csv.writer(log)
        writer.writerow(['epoch','valid_correct','loss','elapsed_s'])
        for epoch in range(1,EPOCHS+1):
            net.train()
            for order in torch.randperm(len(y),generator=rng).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss(net(x[order]),y[order]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                logits = torch.cat([net(xv[j:j+BATCH]) for j in range(0, len(xv), BATCH)])
                ok, ce = int((logits.argmax(1)==yv).sum()), float(loss(logits,yv))
                if not np.isfinite(ce):
                    raise ValueError('validation loss')
                writer.writerow([epoch,ok,ce,time.perf_counter()-begin])
                log.flush()
                if best is None or (ok,-ce) > best[0]:
                    best = ((ok,-ce), epoch, copy.deepcopy(net.state_dict()))
    (_, epoch, weights) = best
    net.load_state_dict(weights)
    elapsed = time.perf_counter() - begin
    state = {k: v.numpy() for k, v in weights.items()}
    np.savez_compressed(d / f'{name}-weights.npz', **state)
    return net.eval(), dict(parameters=sum(p.numel() for p in net.parameters()),
                            state_bytes=sum(a.nbytes for a in state.values()),
                            epoch=epoch, valid_ok=best[0][0], valid_n=len(yv),
                            valid_ce=-best[0][1], training_s=elapsed,
                            lr=opt.param_groups[0]['lr'], train_n=len(y))


@torch.no_grad()
def test(d, name, net, x):
    with (d / f'{name}-test.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['row', 'pred', 'time_ns', 'score0', 'score1'])
        for j in range(0, len(x), BATCH):
            scores = net(x[j:j+BATCH])
            for i, row in enumerate(scores, j):
                writer.writerow([i, int(row.argmax()), -1, *row.tolist()])


def run(d, arm, gap, shape_dir):
    name = arm + ('-gap' if gap else '-bin')
    net, meta = train(d, name, features(d, 'train', arm, gap, shape_dir), labels(d, 'train'),
                      features(d, 'valid', arm, gap, shape_dir), labels(d, 'valid'))
    meta.update(variant=name, seed=SEED, epochs=EPOCHS, batch=BATCH, offline=True)
    (d / f'{name}.json').write_text(json.dumps(meta, indent=2) + '\n')
    test(d, name, net, features(d, 'test', arm, gap, shape_dir))
    print('PROBE', d.name, name, meta['epoch'], meta['valid_ok'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', type=Path)
    parser.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--arms', nargs='+', default=['input', 'joint', 'blocks'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for fold in args.folds:
        for arm in args.arms:
            for gap in ((False,) if arm == 'input' else (False, True)):
                run(args.trials / str(fold), arm, gap, Path.cwd())
