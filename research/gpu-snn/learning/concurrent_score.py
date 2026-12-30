"""Compare the complete signed sum with the actual affine logits."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def analyze(d):
    with (d/'test.csv').open() as f:
        labels = list(csv.DictReader(f))
    width = np.array([int(r['concurrent']) for r in labels])
    target = np.array([int(r['target']) for r in labels])
    totals = np.array([int(r['signed_sum']) for r in labels])
    if not np.all((totals>0) == target):
        raise ValueError('wrong target convention')
    scores = {}
    with (d/'clock/predictions.csv').open() as f:
        for r in csv.DictReader(f):
            out = scores.setdefault(r['model'], [])
            if int(r['row']) != len(out) or int(r['true']) != target[len(out)]:
                raise ValueError('reference alignment')
            out.append([int(r['pred']),float(r['score1'])-float(r['score0']),int(r['time_ns'])])
    with (d/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','q','n','correct','full','pairs','sum_recovered',
                    'max_sum_error','min_class_margin','p50_us','p95_us'])
        for method,records in scores.items():
            pred,logit,ns=np.asarray(records).T
            if not len(pred)==len(labels) or not np.isfinite(logit).all():
                raise ValueError('missing score')
            err = abs(logit+.5-totals)
            signed = logit*(2*target-1)
            for q in ['all',*np.unique(width)]:
                at = np.ones(len(labels),bool) if q=='all' else width==q
                ok = (pred==target)[at].reshape(-1,4)
                both = ok[:,:2] & ok[:,2:]
                p50,p95 = np.percentile(ns[at],[50,95])/1000
                line = [method,q,int(at.sum()),int(ok.sum()),int(ok.all(1).sum()),int(both.sum()),
                        int((err[at]<.5).sum()),err[at].max(),signed[at].min(),p50,p95]
                w.writerow(line)
                if q in ('all',width.min(),width.max()):
                    print('CONTRAST',d,*line,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('panels',type=Path,nargs='+')
    args=ap.parse_args()
    for folder in args.panels:
        analyze(folder)
