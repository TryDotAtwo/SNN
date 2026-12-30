"""Decode the cue using one native 140 ms bin at a time. No earlier bins."""
import argparse
import csv
from pathlib import Path

import numpy as np
from analysis import write,bootstrap_sd
from network import scores
from probes import fit
from scenes import labels

ARMS=('joint','acute','cut')
R=998


def observe(build,d,arm):
    x=np.empty((len(labels(d,'train')),10*R),dtype='u4')
    name,mask=('joint',25) if arm=='acute' else (arm,31)
    scores(build,d,name,mask,'train',counts=x,export_graph=False)
    np.savez_compressed(d/(arm+'-early.npz'),counts=x)


def train_readout(d,arm):
    with (d/'train.csv').open() as f:
        cue=np.array([int(x['cue']) for x in csv.DictReader(f)])
    with np.load(d/(arm+'-early.npz'),allow_pickle=False) as data:
        x=data['counts'].reshape(-1,10,R)
    assert len(cue)==len(x)
    pars=[]
    for j in range(10):
        w,b,shrink,active=fit(x[:,j].astype('d'),cue)
        pars.append((w[:,1]-w[:,0],b[1]-b[0],shrink if shrink is not None else 1.,active))
    w,b,shrink,active=map(np.asarray,zip(*pars))
    np.savez_compressed(d/(arm+'-side.npz'),w=w,b=b,shrink=shrink,active=active)
    with np.load(d/(arm+'-counts.npz'),allow_pickle=False) as data:
        xt=data['counts'].reshape(-1,10,R)
    y=np.einsum('ntr,tr->nt',xt,w)+b[None]
    assert np.isfinite(y).all()
    np.savez_compressed(d/(arm+'-timeline.npz'),margin=y)
    print('TIMELINE',d.name,arm,len(y),flush=True)


def tables(data,out,folds,arms):
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    block={}
    for f in folds:
        d=data/str(f)
        with (d/'test.csv').open() as file:
            info=list(csv.DictReader(file))
        cue=np.array([int(v['cue']) for v in info])
        assert np.array_equal(cue,np.arange(len(info))%4//2)
        values={a:np.load(d/(a+'-timeline.npz'),allow_pickle=False)['margin'] for a in arms}
        for room in ('bbc','surrey'):
            for cross in (0,1):
                for noise in (0,1):
                    key=(room,cross,noise)
                    ix=np.array([(v['room'],int(v['cross']),int(v['noise']))==key for v in info])
                    assert ix.sum()==2000
                    records={}
                    for arm,y in values.items():
                        hit=(y[ix]>0)==cue[ix,None]
                        contrast=y[ix].reshape(-1,2,2,10)
                        margins=contrast[:,1]-contrast[:,0]
                        q=(margins>0)+0.5*(margins==0)
                        records[arm]=hit.reshape(50,40,10).mean(1)
                        if key==('surrey',1,1):
                            print('SIDE',f,arm,hit.sum(0).tolist(),flush=True)
                        for t in range(10):
                            rows.append(dict(fold=f,model=arm,room=room,cross=cross,noise=noise,
                                      bin=t,n=len(hit),correct=int(hit[:,t].sum()),
                                      side_pair=float(q[:,:,t].mean()),
                                      equal=int((margins[:,:,t]==0).sum())))
                    if 'joint' in records:
                        for other in set(records)-{'joint'}:
                            block.setdefault(key+(other,),[]).append(records['joint']-records[other])
    write(out/'timeline.csv',rows)
    diff=[]
    for (r,c,n,a),v in sorted(block.items()):
        for t in range(10):
            x=[z[:,t] for z in v]
            diff.append(dict(room=r,cross=c,noise=n,first='joint',second=a,bin=t,
                             delta=np.mean(x),sd=bootstrap_sd(x)))
    write(out/'timeline-pairs.csv',diff)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['collect','probe','report'])
    p.add_argument('data',type=Path)
    p.add_argument('--build',type=Path,default=Path('build'))
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--arms',nargs='+',default=ARMS)
    p.add_argument('--out',type=Path,default=Path('delayed-report'))
    a=p.parse_args()
    if a.mode=='report':
        tables(a.data,a.out,a.folds,a.arms)
    else:
        for f in a.folds:
            for arm in a.arms:
                d=a.data.resolve()/str(f)
                if a.mode=='collect':
                    observe(a.build.resolve(),d,arm)
                else:
                    train_readout(d,arm)
