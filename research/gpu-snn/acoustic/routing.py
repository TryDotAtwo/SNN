"""Counterfactual use of one bit decoded from a stored SNN regional bin."""
import argparse
import csv
from pathlib import Path

import numpy as np

from network import save
from scenes import labels
from probes import fit
from analysis import write, read, bootstrap_sd
from delayed_eval import test_fold


def relay(d,arm):
    # Only the first-bin probe, already trained independently of the digit labels.
    with np.load(d/(arm+'-side.npz'),allow_pickle=False) as h:
        w=h['w'][0]
        b=h['b'][0]
    def features(tail):
        with np.load(d/(arm+tail),allow_pickle=False) as f:
            x=f['counts'].reshape(-1,10,998)
        side=x[:,0]@w+b>0
        return x[:,2:].reshape(len(x),-1),side
    x,s=features('-early.npz')
    y=labels(d,'train')
    fitted=[]
    meta=[]
    for a in ('pooled','left','right'):
        idx=np.ones(len(s),dtype=bool) if a=='pooled' else s==(a=='right')
        if not idx.any():
            # Constant routing leaves one side untrained. The blind fit is
            # the pre-specified fallback in an empty arm.
            wa,ba=fitted[0]
            alpha,active=None,0
        else:
            wa,ba,alpha,active=fit(x[idx].astype('d'),y[idx])
        fitted.append((wa,ba))
        meta.append(dict(branch=a,rows=int(idx.sum()),shrinkage=alpha,active=active))
    np.savez_compressed(d/(arm+'-router.npz'),
                        w=np.stack([p[0] for p in fitted]),b=np.stack([p[1] for p in fitted]))
    write(d/(arm+'-router.csv'),meta)
    x,s=features('-counts.npz')
    out=np.stack([x@wa+ba for wa,ba in fitted])
    idx=np.arange(len(s))
    for mode,z in [('pooled',out[0]),('gated',out[1+s.astype(int),idx]),
                   ('reversed',out[2-s.astype(int),idx])]:
        # Offline evaluation. Time is not estimated from batched matrix products.
        save(d,arm+'-'+mode,z.astype('f'),np.full(len(z),-1))


def overview(root,out,folds):
    modes=[a+'-'+m for a in ['joint','cut'] for m in ['pooled','gated','reversed']]
    rows=[]
    pairs={}
    for f in folds:
        d=root/str(f)
        test_fold(d,modes,rows,{})
        with (d/'test.csv').open() as handle:
            trials=list(csv.DictReader(handle))
        y=labels(d,'test')
        other=np.array([int(t['other']) for t in trials])
        prop={}
        for m in modes+['onebit','joint','cut']:
            z,p,_=read(d,m)
            idx=np.arange(len(p))
            diff=z[idx,y]-z[idx,other]
            prop[m]=(p==y,(diff>0)|((diff==0)&(y<other)))
        for r in ('bbc','surrey'):
            for c in (0,1):
                for n in (0,1):
                    sel=np.array([(v['room'],int(v['cross']),int(v['noise']))==(r,c,n) for v in trials])
                    for first in ('joint','cut'):
                        a=first+'-gated'
                        for b in [first,first+'-pooled',first+'-reversed','onebit']+(['cut-gated'] if first=='joint' else []):
                            values=[]
                            for i in (0,1):
                                delta=prop[a][i][sel].astype(float)-prop[b][i][sel]
                                values.append(delta.reshape(50,40).mean(1))
                            pairs.setdefault((r,c,n,a,b),[]).append(values)
    for row in rows:
        row['p50_us']=row['p95_us']=''
    write(out/'routing.csv',rows)
    diff=[]
    for (r,c,n,a,b),zs in pairs.items():
        x,z=zip(*zs)
        diff.append(dict(room=r,cross=c,noise=n,first=a,second=b,delta10=np.mean(x),sd10=bootstrap_sd(x),
                         delta2=np.mean(z),sd2=bootstrap_sd(z)))
    write(out/'routing-pairs.csv',diff)
    for m in modes:
        group=[row for row in rows if (row['model'],row['room'],row['cross'],row['noise'])==(m,'surrey',1,1)]
        print(m,*[sum(row[key] for row in group) for key in ['ok','choice','all2']],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['fit','report'])
    p.add_argument('data',type=Path)
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--out',type=Path,default=Path('delayed-report'))
    a=p.parse_args()
    if a.action=='fit':
        for f in a.folds:
            for arm in ('joint','cut'):
                relay(a.data/str(f),arm)
    else:
        a.out.mkdir(exist_ok=True,parents=True)
        overview(a.data,a.out,a.folds)
