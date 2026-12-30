"""Train the existing network, evaluate one packet at a time and retain bin counts."""
import argparse
import csv
import ctypes as c
from pathlib import Path
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'acoustic'))
import network as base
from network import HIDDEN, EPOCHS, BATCH, SEED

CLASSES = 2


def labels(d, split):
    with (d/(split+'.csv')).open() as f:
        return np.array([int(v['target']) for v in csv.DictReader(f)],dtype='u1')


def train(build, d, arm):
    path = d/arm
    if not (path/'complete').is_file():
        opts = dict(os.environ, SNN_OUTPUT_CLASSES=str(CLASSES),
                    SNN_VALID_IDS=str(d/'valid.ids'), STUDY_TRAIN_ARM='joint')
        assert 'SNN_RETAIN' not in opts and 'STUDY_SPLIT' not in opts
        print('TRAIN',d.name,arm,flush=True)
        with (d/(arm+'.log')).open('w') as log:
            subprocess.run(list(map(str,[build/'async/shd_train_full','--model','full-adaptive',
                '--seed', SEED,'--hidden',HIDDEN,'--train','train.bin','--batch',BATCH,
                '--lr','0.0003','--epochs',EPOCHS,'--out',arm])), env=opts,
                cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
    summary = dict(line.split('=',1) for line in (path/'summary.txt').read_text().splitlines())
    assert [int(summary[k]) for k in ('train_samples','validation_samples','epochs','seed','batch','classes')] == [len(labels(d,'train')),len(labels(d,'valid')),EPOCHS,SEED,BATCH,CLASSES]
    line, = [x.split(',') for x in (d/(arm+'.log')).read_text().splitlines() if x.startswith('PROJECT,')]
    count, removed, nw, stride, first, bias, reverse = map(int, line[2:])
    assert line[1] == 'joint' and count == nw*(bias-first+stride-reverse)
    weights = np.fromfile(path/'weights.f32le',dtype='<f4')
    assert len(weights) == int(summary['parameters']) and np.isfinite(weights).all()
    slabs = weights[:nw*stride].reshape(nw,stride)
    live = [int(np.count_nonzero(slabs[:,s:t])) for s,t in [(first,bias),(reverse,stride)]]
    assert removed == 0 and all(live)
    print('CHOSEN', d.name, arm, summary['best_epoch'],summary['best_validation_accuracy'],
          summary['training_seconds'],count,live,flush=True)
    (path/'complete').touch()


def execute(args):
    # Use the public single-sample clocked evaluator with the binary head.
    base.CLASSES = CLASSES
    base.labels = labels
    build = args.build.resolve()
    for fold in args.folds:
        d = args.data.resolve()/str(fold)
        for arm in args.arms:
            if arm == 'blocks':
                os.environ['SNN_PARTITION'] = str(args.partition.resolve(strict=True))
            else:
                os.environ.pop('SNN_PARTITION',None)
            train(build,d,arm)
            if args.train_only:
                continue
            for split in args.splits:
                raw = None
                if args.counts:
                    width = c.CDLL(str(build/'clock/libshd_cuda.so')).study_width()
                    raw = np.empty((len(labels(d,split)),width),np.uint32)
                logits, ns, _ = base.scores(build,d,arm,31,split,counts=raw)
                base.save(d,arm,logits,ns,split)
                if raw is not None:
                    # Derived traces stay on the research host.
                    if raw.max()>np.iinfo(np.uint16).max:
                        raise OverflowError('regional counts')
                    np.save(d/(arm+'-'+split+'-counts.npy'),raw.astype(np.uint16))
                    del raw


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('build',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--arms',nargs='+',choices=['joint','blocks'],default=['joint'])
    p.add_argument('--partition',type=Path,default=Path('partition.txt'))
    p.add_argument('--train-only',action='store_true')
    p.add_argument('--counts',action='store_true')
    p.add_argument('--splits',nargs='+',default=['test'])
    execute(p.parse_args())
