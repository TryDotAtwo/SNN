"""Compare a shared temporal encoder and a fixed spectral profile on CPU."""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED, BATCH, EPOCHS = 1, 16, 12
BANDS = 70


def samples(d, split):
    with (d / f'{split}.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    if any(int(r['row']) != i for i, r in enumerate(rows)):
        raise ValueError('packet order')
    labels = torch.tensor([int(r['target']) for r in rows], dtype=torch.long)
    raw = np.memmap(d / f'{split}.u8', mode='c', dtype=np.uint8,
                    shape=(len(rows), 100, 2 * BANDS))
    return raw, labels


def transform(raw):
    # One reference and two late channels, ordered [reference, left, right].
    x = torch.from_numpy(raw)
    branches = torch.stack((x[:, :40, ::2], x[:, 60:, ::2], x[:, 60:, 1::2]), dim=1)
    return branches.transpose(2, 3).contiguous().float().log1p()


class Compact(nn.Module):
    def __init__(self):
        super().__init__()
        # Preserve the per-ear width. Each temporal kernel sees a frame
        # and its two immediate neighbours within the same branch.
        self.encoder = nn.Sequential(
            nn.Conv1d(BANDS, BANDS, 3, padding=1, bias=False),
            nn.BatchNorm1d(BANDS), nn.ReLU(),
            nn.Conv1d(BANDS, BANDS, 3, padding=1, bias=False),
            nn.BatchNorm1d(BANDS), nn.ReLU())
        self.center = nn.BatchNorm1d(BANDS, affine=False)

    def forward(self, x):
        # Combine all branches in a single batch for shared BN statistics.
        z = self.encoder(x.flatten(0, 1)).mean(dim=-1)
        z = self.center(z).reshape(len(x), 3, BANDS)
        return -(z[:, :1] - z[:, 1:]).square().mean(dim=-1)


def profile(x):
    z = F.normalize(x.mean(dim=-1), p=2, dim=-1)
    return -(z[:, :1] - z[:, 1:]).square().sum(dim=-1)


def train(d):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = Compact()
    opt = torch.optim.Adam(net.parameters())
    loss = nn.CrossEntropyLoss()
    x, y = samples(d, 'train')
    xv, yv = samples(d, 'valid')
    best = None
    begin = time.perf_counter()
    with (d/'compact-epochs.csv').open('w',newline='') as log:
        writer = csv.writer(log)
        writer.writerow(['epoch','valid_correct','loss','elapsed_s'])
        for epoch in range(1,EPOCHS+1):
            net.train()
            for order in torch.randperm(len(y),generator=rng).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss(net(transform(x[order.numpy()])),y[order]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                logits = torch.cat([net(transform(xv[j:j+BATCH])) for j in range(0, len(xv), BATCH)])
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
    np.savez_compressed(d / 'compact-weights.npz', **state)
    return net.eval(), dict(parameters=sum(p.numel() for p in net.parameters()),
                            state_bytes=sum(a.nbytes for a in state.values()),
                            epoch=epoch, valid_ok=best[0][0], valid_n=len(yv),
                            valid_ce=-best[0][1], training_s=elapsed,
                            lr=opt.param_groups[0]['lr'], train_n=len(y))


@torch.no_grad()
def test(d, name, model, raw, labels):
    scores = np.empty((len(labels), 2), dtype=np.float32)
    pred = np.empty(len(labels), dtype=np.int64)
    ns = np.empty_like(pred)
    for j in np.random.default_rng(SEED).permutation(len(labels)):
        start = time.perf_counter_ns()
        logits = model(transform(raw[j:j+1]))[0]
        answer = int(logits.argmax())
        ns[j] = time.perf_counter_ns() - start
        pred[j] = answer
        scores[j] = logits.numpy()
    with (d / f'{name}-test.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['row', 'pred', 'time_ns', 'score0', 'score1'])
        for j, row in enumerate(scores):
            writer.writerow([j, pred[j], ns[j], *row.tolist()])
    return dict(n=len(labels), correct=int((pred == labels.numpy()).sum()),
                accuracy=float((pred == labels.numpy()).mean()),
                ce=float(F.cross_entropy(torch.from_numpy(scores), labels)),
                p50_us=float(np.median(ns) / 1000),
                p95_us=float(np.percentile(ns, 95) / 1000),
                timed_s=float(ns.sum() / 1e9),
                template_bytes=BANDS * scores.itemsize)


def run(d):
    net, meta = train(d)
    raw, labels = samples(d, 'test')
    meta.update(seed=SEED, epochs=EPOCHS, batch=BATCH,
                cpu_threads=torch.get_num_threads(), torch=str(torch.__version__),
                template_dtype='float32', template_elements=BANDS,
                compact=test(d, 'compact', net, raw, labels),
                profile=dict(parameters=0, **test(d, 'profile', profile, raw, labels)))
    (d / 'compact.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for fold in args.folds:
        run(args.root / str(fold))
