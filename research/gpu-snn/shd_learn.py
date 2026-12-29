"""Run the fixed SHD training contrast on an already built study host.

Only the training file is passed to the optimizer. Reuse a completed
arm after interruption, never a partial checkpoint selected on test.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np


def copy_public(src, dst):
    # No shells, credentials, diagnostic command history or host inventories.
    shutil.copyfile(src, dst)


def execute(work, name, args, flags):
    clean = dict(os.environ)
    for s in ('SNN_VALID_IDS', 'SNN_RETAIN', 'STUDY_GRAPH', 'STUDY_SPLIT',
              'SAVE_COUNTS', 'STUDY_TRAIN_ARM', 'SNN_SPIKE_CENSUS'):
        clean.pop(s, None)
    clean.update(flags, SNN_OUTPUT_CLASSES='20')
    before = time.monotonic()
    print('BEGIN', name, flush=True)
    with (work / (name + '.log')).open('w') as log:
        status = subprocess.run(list(map(str,args)), env=clean, cwd=work,
                                stdout=log, stderr=subprocess.STDOUT)
    with (work / 'commands.csv').open('a', newline='') as f:
        csv.writer(f).writerow([name, status.returncode, time.monotonic()-before])
    status.check_returncode()
    print('END', name, flush=True)


def train(work, arm):
    result = work / arm
    trainer = work / 'build/async/shd_train_full'
    files = [('epochs.csv','epochs.csv'), ('weights.f32le','weights.f32le'),
             ('summary.txt','summary.log')]
    if not (work / (arm + '-complete.log')).exists():
        execute(work, arm, [trainer, '--model', 'full-adaptive', '--seed', 1,
            '--hidden', 1059840, '--train', 'train.bin', '--batch', 16,
            '--lr', '0.0003', '--epochs', 12, '--out', arm],
            {'STUDY_TRAIN_ARM':arm})
    summary = dict(line.split('=',1) for line in (result/'summary.txt').read_text().splitlines())
    if [int(summary[k]) for k in ['train_samples','validation_samples','epochs','seed','batch']] != [7340,816,12,1,16]:
        raise ValueError('training protocol mismatch')
    lines = (work / (arm + '.log')).read_text().splitlines()
    row, = [line.split(',') for line in lines if line.startswith('PROJECT,')]
    total, removed, nw, stride, first, bias, reverse = map(int, row[2:])
    if row[1] != arm or total != nw*(bias-first+stride-reverse):
        raise ValueError('interface accounting')
    values=np.fromfile(result/'weights.f32le',dtype='<f4')
    if values.size != int(summary['parameters']) or not np.isfinite(values).all():
        raise ValueError('invalid checkpoint')
    slabs=values[:nw*stride].reshape(nw,stride)
    live=[int(np.count_nonzero(slabs[:,s:t])) for s,t in [(first,bias),(reverse,stride)]]
    if arm=='cut':
        if removed!=total or any(live):
            raise ValueError('a projected weight was updated')
    elif removed or not all(live):
        raise ValueError('missing unrestricted direction')
    for src,dst in files:
        copy_public(result/src,work/(arm+'-'+dst))
    print('CHOSEN',arm,summary['best_epoch'],summary['best_validation_accuracy'],
          summary['training_seconds'],total,live,flush=True)
    (work/(arm+'-complete.log')).write_text('completed\n')


def speaker_groups(work, n):
    import h5py
    with h5py.File(work/'shd_train.h5','r') as a, h5py.File(work/'shd_test.h5','r') as b:
        # Only report aggregate transfer, without speaker identifiers.
        result={'all':np.ones(n,dtype=bool)}
        key='extra/speaker'
        if key in a and key in b:
            known=np.isin(np.asarray(b[key]).reshape(-1),np.asarray(a[key]).reshape(-1))
            if known.shape!=(n,):
                raise ValueError('speaker index shape')
            if known.any() and (~known).any():
                result.update(overlap=known,unseen=~known)
        return result, np.asarray(b['labels']).reshape(-1)


def evaluate(work):
    for arm in ('joint','cut'):
        if not (work/(arm+'-complete.log')).is_file():
            raise RuntimeError('both checkpoints must be selected before testing')
    tests=[('joint','joint',31),('acute','joint',25),('cut','cut',31)]
    groups, y = speaker_groups(work,2264)
    with (work/'service.csv').open('w',newline='') as table, \
         (work/'paired.csv').open('w',newline='') as paired:
        report=csv.writer(table)
        matches=csv.writer(paired)
        report.writerow(['schedule','arm','group','n','correct','accuracy','p50_us','p95_us','mean_us'])
        matches.writerow(['schedule','first','second','group','n','agree','both','first_only','second_only','neither'])
        for schedule in ('clock','async'):
            preds={}
            for name,source,mask in tests:
                tag=schedule+'-'+name
                execute(work,tag,[work/'build/service','service',work/'build'/schedule/'libshd_cuda.so',
                    source+'-weights.f32le','shd_test.h5','TEST',tag],
                    {'SNN_RETAIN':str(mask),'STUDY_GRAPH':'1'})
                with (work/(tag+'.csv')).open() as f:
                    rows=list(csv.DictReader(f))
                if [int(r['i']) for r in rows]!=list(range(len(y))) or any(int(r['y'])!=label for r,label in zip(rows,y)):
                    raise ValueError('test order or label mismatch')
                pred=preds[name]=np.array([int(r['pred']) for r in rows])
                times=np.array([float(r['us']) for r in rows])
                if (pred<0).any() or (pred>=20).any() or not (times>0).all():
                    raise ValueError('invalid answer')
                for key,use in groups.items():
                    elapsed=np.sort(times[use])
                    n=len(elapsed)
                    correct=int(np.count_nonzero(pred[use]==y[use]))
                    report.writerow([schedule,name,key,n,correct,correct/n,
                        elapsed[math.ceil(n*.5)-1],elapsed[math.ceil(n*.95)-1],elapsed.mean()])
            for a,b in [('joint','acute'),('joint','cut'),('acute','cut')]:
                for key,use in groups.items():
                    one,two=preds[a][use],preds[b][use]
                    c,d=one==y[use],two==y[use]
                    matches.writerow([schedule,a,b,key,len(one),sum(one==two),sum(c&d),
                                      sum(c&~d),sum(~c&d),sum(~c&~d)])
    print((work/'service.csv').read_text(),flush=True)
    print((work/'paired.csv').read_text(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('step',choices=['train','test','all'],default='all',nargs='?')
    args=p.parse_args()
    work=args.work.resolve()
    if not (work/'commands.csv').exists():
        (work/'commands.csv').write_text('command,exit_code,wall_seconds\n')
    if args.step!='test':
        if not (work/'train.bin').exists():
            execute(work,'prepare',[work/'build/prepare','train','shd_train.h5','train.bin',140],{})
        for arm in ('joint','cut'):
            train(work,arm)
    if args.step!='train':
        evaluate(work)


if __name__=='__main__':
    main()
