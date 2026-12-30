"""Test cross-ear interaction exactly on integer counts. See association.md."""
import argparse
import os
from pathlib import Path
import csv
import json
import numpy as np
import scipy.linalg as la

from analysis import read,write,bootstrap_sd
from network import scores
from scenes import NF,T,B,labels

WIDTH=9980


def messages(d,split):
    return np.memmap(d/(split+'.u8'),mode='r',dtype='u1').reshape(-1,T,NF)


def difference(x):
    # Accumulate as signed integers before subtracting or normalizing.
    return x[0::2].astype('i8')+x[1::2]


def extract(build,d,arm):
    for part in ('train','test'):
        real=messages(d,part)
        joined=np.empty((len(real),WIDTH),dtype='u4')
        logits,_,x=scores(build,d,arm,31,part,True,counts=joined,export_graph=False)
        if part=='test':
            _,class_id,_=read(d,arm)
            if not np.array_equal(class_id,logits.argmax(1)):
                raise ValueError('different clocked predictions')
        assert np.isfinite(x).all() and np.array_equal(x>0,joined>0)
        np.save(d/(arm+'-'+part+'.npy'),x)
        del x
        contrast=difference(joined)
        shuffled=real.copy()
        shuffled[::2,:,1::2]=real[1::2,:,1::2]
        shuffled[1::2,:,1::2]=real[::2,:,1::2]
        scores(build,d,arm,31,part,False,frames=shuffled,counts=joined,export_graph=False)
        contrast-=difference(joined)
        # At most 10 ticks of one region's cells per bin per input.
        assert np.max(np.abs(contrast))<=2*10*1059840
        np.save(d/(arm+'-'+part+'-mixed.npy'),contrast.astype('i4'))
        print('EXTRACT',d.name,arm,part,len(contrast),int(np.any(contrast,axis=1).sum()),flush=True)


def fit(D):
    # Uniform orientation ±1 makes first moments exactly zero. E[x y] is
    # mean(D) and E[x x'] is the uncentered second moment of D.
    x=np.asarray(D,dtype='d',order='C')
    n,p=x.shape
    norms=np.einsum('ij,ij->i',x,x)
    trace=float(norms.sum())
    if not trace:
        return np.zeros(p),None
    k=x@x.T
    fro=float(np.einsum('ij,ij->',k,k))
    delta=fro-trace**2/p
    alpha=float(np.clip((n*(norms@norms)-fro)/(n*delta),0,1)) if delta>0 else 1.
    k*=1-alpha
    k.flat[::n+1]+=alpha*trace/p
    b=np.ones(n)
    if alpha==0:
        w=la.pinvh(k)@b
    else:
        w=la.solve(k,b,assume_a='pos',overwrite_a=True)
    return x.T@w,alpha


def symmetry(d,part):
    e=messages(d,part).reshape(-1,T,B,5,2)[:,:,:,0,:]
    v=np.log1p(e[::2].astype('d'))-np.log1p(e[1::2].astype('d'))
    return -np.einsum('ijk,ijk->i',v[...,0],v[...,1])


def predict(d,arm):
    D=np.load(d/(arm+'-train-mixed.npy'),mmap_mode='r')
    w,alpha=fit(D)
    np.savez_compressed(d/(arm+'-match.npz'),weights=w)
    D=np.load(d/(arm+'-test-mixed.npy'),mmap_mode='r')
    meta=dict(alpha=alpha,nonadditive_columns=int(np.any(D!=0,axis=0).sum()))
    (d/(arm+'-match.json')).write_text(json.dumps(meta,indent=2)+'\n')
    out=D@w
    assert np.isfinite(out).all()
    # Compact independent evidence per pair. Delta matrices are separate.
    table=[]
    for i,(row,margin) in enumerate(zip(D,out)):
        table.append(dict(pair=i,nonzero=int(np.count_nonzero(row)),l1=int(np.abs(row).sum(dtype='i8')),
                          maxabs=int(np.max(np.abs(row))),margin=repr(float(margin))))
    write(d/(arm+'-match.csv'),table)
    print('MATCH',d.name,arm,meta,int((out>0).sum()),int((out==0).sum()),flush=True)


def report(root,out,folds):
    out.mkdir(exist_ok=True,parents=True)
    table=[]
    contrasts={}
    for fold in folds:
        d=root/str(fold)
        with (d/'test.csv').open() as f:
            info=list(csv.DictReader(f))[::2]
        margin={'symmetry':symmetry(d,'test')}
        write(d/'symmetry-match.csv',[dict(pair=k,margin=repr(float(x))) for k,x in enumerate(margin['symmetry'])])
        nnz={}
        for arm in ('joint','cut'):
            with (d/(arm+'-match.csv')).open() as f:
                rows=list(csv.DictReader(f))
            nnz[arm]=np.array([int(v['nonzero']) for v in rows])
            margin[arm]=np.array([float(v['margin']) for v in rows])
        for room in ('bbc','surrey'):
            for cross in (0,1):
                for noise in (0,1):
                    key=(room,cross,noise)
                    idx=np.array([(v['room'],int(v['cross']),int(v['noise']))==key for v in info])
                    assert idx.sum()==500
                    hit={}
                    for arm,v in margin.items():
                        h=v[idx]
                        hit[arm]=(h>0)+0.5*(h==0)
                        rec=dict(fold=fold,room=room,cross=cross,noise=noise,model=arm,n=len(h),
                                 wins=int((h>0).sum()),ties=int((h==0).sum()),
                                 accuracy=hit[arm].mean(),
                                 nonadditive=int((nnz[arm][idx]>0).sum()) if arm in nnz else '',
                                 mean_columns_nonzero=nnz[arm][idx].mean() if arm in nnz else '')
                        table.append(rec)
                        if key==('surrey',1,1):
                            print(fold,arm,rec['accuracy'],rec['nonadditive'],rec['mean_columns_nonzero'])
                    for arm in ['cut','symmetry']:
                        b=(hit['joint']-hit[arm]).reshape(50,10).mean(1)
                        contrasts.setdefault(key+(arm,),[]).append(b)
    write(out/'matching.csv',table)
    write(out/'matching-pairs.csv',[dict(room=k[0],cross=k[1],noise=k[2],first='joint',second=k[3],
        delta=np.mean(v),sd=bootstrap_sd(v)) for k,v in contrasts.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['extract','predict','report'])
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=Path('report'))
    p.add_argument('--build',type=Path,default=Path('build'))
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--models',nargs='+',default=['joint','cut'])
    a=p.parse_args()
    if a.mode=='report':
        report(a.root,a.out,a.folds)
    else:
        for f in a.folds:
            for arm in a.models:
                d=a.root.resolve()/str(f)
                if a.mode=='extract':
                    extract(a.build.resolve(),d,arm)
                else:
                    predict(d,arm)
