"""Fit the original Compact on flat-only panels and test all held-out conditions."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import compact


def flat_split(source, scratch, split):
    raw, labels = compact.samples(source, 'test')
    with (source / 'test.csv').open(newline='') as rows, \
            (scratch / f'{split}.u8').open('wb') as packets, \
            (scratch / f'{split}.csv').open('w', newline='') as table:
        writer = csv.writer(table)
        writer.writerow(['row', 'target'])
        n = 0
        for i, row in enumerate(csv.DictReader(rows)):
            if row['condition'] == 'flat':
                packets.write(raw[i].tobytes())
                writer.writerow([n, int(labels[i])])
                n += 1
    if not n:
        raise ValueError(f'No flat examples in {split} panel')


def run(root, fold):
    dest = root / str(fold)
    # compact.train writes its native filenames only in private scratch.
    with TemporaryDirectory(dir=dest, prefix='.flatfit-') as tmp:
        scratch = Path(tmp)
        flat_split(root / str((fold + 1) % 3), scratch, 'train')
        flat_split(root / str((fold + 2) % 3), scratch, 'valid')
        net, meta = compact.train(scratch)
        raw, labels = compact.samples(dest, 'test')
        meta.update(seed=compact.SEED, epochs=compact.EPOCHS, batch=compact.BATCH,
                    cpu_threads=torch.get_num_threads(), torch=str(torch.__version__),
                    template_dtype='float32', template_elements=compact.BANDS,
                    train_condition='flat', valid_condition='flat',
                    compact=compact.test(scratch, 'flatfit', net, raw, labels))
        (scratch / 'flatfit.json').write_text(json.dumps(meta, indent=2) + '\n')
        for src, dst in [('compact-weights.npz', 'flatfit-weights.npz'),
                         ('compact-epochs.csv', 'flatfit-epochs.csv'),
                         ('flatfit-test.csv', 'flatfit-test.csv'),
                         ('flatfit.json', 'flatfit.json')]:
            (scratch / src).replace(dest / dst)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for fold in range(3):
        run(args.trials, fold)
