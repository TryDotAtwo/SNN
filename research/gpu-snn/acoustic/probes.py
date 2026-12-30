"""Where is the recognisable information available to the same linear decoder?"""
from pathlib import Path
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as la
from network import scores,save,CLASSES
from scenes import labels,NF,T,B
from analysis import read

POOLS=10


def fit(x,y):
    # The SHD probe's centered Ledoit-Wolf estimator. Only the training
    # matrix enters the covariance and shrinkage. No validation sweep.
    n,d=x.shape
    center=x.mean(axis=0)
    x-=center
    target=np.eye(CLASSES)[y]
    intercept=target.mean(axis=0)
    target-=intercept
    norms=np.einsum('ij,ij->i',x,x)
    trace=float(norms.sum())
    if trace==0:
        return np.zeros((d,CLASSES)),intercept,None,0
    dual=n<=d
    k=x@x.T if dual else x.T@x
    fro=float(np.einsum('ij,ij->',k,k))
    delta=fro-trace**2/d
    alpha=float(np.clip((n*(norms@norms)-fro)/(n*delta),0,1)) if delta>0 else 1.
    k*=1-alpha
    k.flat[::len(k)+1]+=alpha*(trace/d)
    b=target if dual else x.T@target
    if alpha==0:
        w=la.pinvh(k)@b
    else:
        w=la.solve(k,b,assume_a='pos',overwrite_a=True)
    if dual:w=x.T@w
    return w,intercept-center@w,alpha,int(np.any(x!=0,axis=0).sum())


def direct(d, split, spatial):
    raw = np.memmap(d/(split+'.u8'),mode='r',dtype='u1').reshape(-1,T,NF)
    # Same calendar as the spike readout. No waveform, labels or oracle.
    def project(x):
        if not spatial:
            return np.log1p(x.astype('d'))
        x=x.astype('d').reshape(len(x),T,B,5,2)
        e=np.log1p(x[:,:,:,0,:])
        r=x[:,:,:,1,:]-x[:,:,:,2,:]
        i=x[:,:,:,3,:]-x[:,:,:,4,:]
        a=np.hypot(i,r)
        den=(a[...,0]*a[...,1]).clip(1)
        return np.stack((e[...,0],e[...,1],e[...,0]-e[...,1],
                    (r[...,0]*r[...,1]+i[...,0]*i[...,1])/den,
                    (i[...,0]*r[...,1]-r[...,0]*i[...,1])/den),axis=-1)
    rows=[]
    # Row-local transformations. Block size only bounds transient storage.
    for begin in range(0,len(raw),256):
        a=project(raw[begin:begin+256])
        rows.append(a.reshape(len(a),POOLS,T//POOLS,-1).mean(axis=2).reshape(len(a),-1))
    return np.vstack(rows)


def decoder(d,name,x,y):
    start=time.perf_counter()
    w,b,alpha,active=fit(np.array(x,dtype='d',order='C',copy=True),y)
    meta=dict(width=len(w),varying=active,shrinkage=alpha,fit_s=time.perf_counter()-start)
    np.savez_compressed(d/(name+'-weights.npz'),weights=w,bias=b)
    (d/(name+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    return w,b


def apply(d,name,x,wb):
    w,b=wb
    out=np.asarray(x,dtype='d')@w+b
    # No latency claim for a matrix computed offline.
    save(d,name,out,np.full(len(out),-1))


def run_direct(d):
    y=labels(d,'train')
    for spatial,name in [(False,'input'),(True,'interaural')]:
        wb=decoder(d,name,direct(d,'train',spatial),y)
        apply(d,name,direct(d,'test',spatial),wb)


def extract(build,d,model):
    for split in ('train','test'):
        # Read the same normalized counts as the production linear readout.
        z,_,x=scores(build,d,model,31,split,True)
        if split=='test':
            expected,p,_=read(d,model)
            if not np.array_equal(p,z.argmax(1)):
                raise ValueError('changed predictions on feature extraction')
        if not np.isfinite(x).all():
            raise ValueError('nonfinite activities')
        np.save(d/(model+'-'+split+'.npy'),x)


def probe(d,model):
    x=np.load(d/(model+'-train.npy'),mmap_mode='r')
    y=labels(d,'train')
    r=x.shape[1]//POOLS
    all_cols=np.arange(x.shape[1])
    own=np.isin(all_cols%r,np.arange(NF)*r//NF)
    assert own.sum()==POOLS*NF
    # No neural intervention. A/B partition the observed readout bins.
    classifiers=[]
    for id_,idx in [('all',all_cols),('driven',all_cols[own]),('indirect',all_cols[~own])]:
        name=model+'-'+id_
        classifiers.append((name,idx,decoder(d,name,x[:,idx],y)))
    test=np.load(d/(model+'-test.npy'),mmap_mode='r')
    for name,idx,wb in classifiers:
        apply(d,name,test[:,idx],wb)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['direct','extract','probe'])
    p.add_argument('data',type=Path)
    p.add_argument('--build',type=Path,default=Path('build'))
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--models',nargs='+',default=['joint','cut'])
    a=p.parse_args()
    for f in a.folds:
        d=a.data.resolve()/str(f)
        if a.mode=='direct':
            run_direct(d)
        else:
            for arm in a.models:
                if a.mode=='extract':
                    extract(a.build.resolve(),d,arm)
                else:
                    probe(d,arm)
