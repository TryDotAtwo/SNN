"""One training-only linear rule for the matched SHD comparisons.

For the centered design X with n rows and d columns let K = X X'.
Use the Ledoit-Wolf (2004) estimate of covariance, inverting
(1-a) X' X + a tr(K)/d I to fit centered one-hot targets.
Apply the dual identity if there are more predictors than examples.
Test arrays are opened only after the corresponding head has been saved.
"""
import argparse
import csv
from pathlib import Path
import os
import time

def available():
    n=len(os.sched_getaffinity(0))
    for files in (['/sys/fs/cgroup/cpu.max'],['/sys/fs/cgroup/cpu/cpu.cfs_quota_us','/sys/fs/cgroup/cpu/cpu.cfs_period_us']):
        try:
            budget,period=map(int,' '.join(Path(f).read_text() for f in files).split())
            if budget>0:return min(n,max(1,(budget+period-1)//period))
        except (OSError,ValueError):pass
    return n

os.environ['OPENBLAS_NUM_THREADS']=str(available())
import numpy as np
import scipy.linalg as la


def fit(x,y):
    n,d=x.shape
    center=x.mean(axis=0)
    x-=center
    target=np.eye(20)[y]
    intercept=target.mean(axis=0)
    target-=intercept
    # Calculate the Ledoit-Wolf coefficient from traces. For C=X'X/n
    # beta = sum_i ||x_i x_i' - C||_F^2/n^2
    # delta = ||C - tr(C)/d I||_F^2
    # See https://doi.org/10.1016/S0047-259X(03)00096-4
    norms=np.einsum('ij,ij->i',x,x)
    trace=float(norms.sum())
    if trace==0:
        return np.zeros((d,20)),intercept,None,0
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


def run(folder,mode):
    def load(part):
        prefix=folder/('%s-%s'%('direct' if mode=='pooled' else mode,part))
        y=np.fromfile(prefix.with_suffix('.y'),np.uint8)
        x=np.fromfile(prefix.with_suffix('.x'),'<f4').reshape(len(y),-1)
        keep=np.ones(x.shape[1],dtype=bool)
        if mode in ('clock','split'):
            r=x.shape[1]//10
            a=np.arange(140)*r//140
            keep.reshape(10,r)[:,a]=False
            x=x[:,keep]
        if mode=='pooled':
            # Same 10 non-overlapping time intervals as the spike readout.
            x=x.reshape(len(y),10,10,140).astype(float).sum(axis=2).reshape(len(y),-1)
            keep=np.ones(x.shape[1],dtype=bool)
        return np.ascontiguousarray(x,dtype=np.float64),y,keep
    start=time.monotonic()
    x,y,keep=load('train')
    w,b,a,v=fit(x,y)
    del x
    # Canonical order in the checkpoint is [class][feature] then 20 biases.
    rows=np.zeros((len(b),len(keep)),dtype='<f4')
    rows[:,keep]=w.T
    params=np.concatenate((rows.ravel(),b.astype('<f4')))
    assert np.isfinite(params).all()
    params.tofile(folder/(mode+'-head.f32le'))
    elapsed=time.monotonic()-start
    z,t,mask=load('test')
    assert np.array_equal(mask,keep)
    pred=(z@rows[:,keep].T+params[-len(b):]).argmax(axis=1)
    with (folder/(mode+'-linear.csv')).open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['i','y','pred'])
        writer.writerows((i,int(y),int(p)) for i,(y,p) in enumerate(zip(t,pred)))
    print('FIT',mode,len(y),len(t),len(w),v,a,elapsed,int((pred==t).sum()),sep=',',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('mode',nargs='+',choices=['clock','split','direct','pooled'])
    args=p.parse_args()
    print('CPU',np.__version__,available(),sep=',',flush=True)
    for m in args.mode:run(args.directory,m)
