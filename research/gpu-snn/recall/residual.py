"""Extract one addressed bit with the whole input/tape up to the question hidden.

The late-only path has no access to counts before bin 6. The distinct
boundary path may retain a single bin immediately preceding the question.
No condition, bit, load or address is supplied by the test generator.
"""
from pathlib import Path
import argparse
import csv
import numpy as np

from witness import read_counts, profile
from paired import load


def observe(d,arm,split,cells,pairs,boundary):
    c=read_counts(d,arm,split)
    ports=np.arange(pairs.size)*len(cells)//pairs.size
    late=c[:,6:,:][:,:,ports]/cells[ports]
    delta=late[:,:2].sum(axis=1)-late[:,2:].sum(axis=1)
    i=np.arange(len(delta))
    physical=np.argmax(abs(delta),axis=1)
    b=(delta[i,physical]<0).astype(int)
    table=np.empty(pairs.size,int)
    table[pairs]=np.arange(pairs.size).reshape(pairs.shape)
    key=table[physical]//2
    remote=table[physical]%2
    src=pairs[key,0]
    if boundary:
        x=(c[i,5,ports[src]]/cells[ports[src]])[:,None]
    else:
        x=late[i,:,src]
    # The question itself affects the written region differently for the
    # two port types and proposed values. Both are decoded from the tape.
    return x,2*remote+b,b


def fisher(x,y):
    # Equal class priors follow from the counterfactual design. Shared
    # within-class covariance with a minimum-norm solution if singular.
    avg=np.array([x[y==k].mean(0) for k in [0,1]])
    centered=x-avg[y]
    pooled=centered.T@centered/len(x)
    w=np.linalg.lstsq(pooled,avg[1]-avg[0],rcond=None)[0]
    return w,-avg.mean(0)@w


def run(d,arm,shape,boundary):
    name=arm+('-boundary' if boundary else '-late')
    cells=profile(shape,arm)['cells']
    pairs=np.loadtxt(d/'ports.txt',skiprows=1,dtype=int)
    x,branch,b=observe(d,arm,'train',cells,pairs,boundary)
    y=np.array([int(row['target']) for row in load(d/'train.csv')]) ^ b
    w=np.empty((4,x.shape[1]))
    bias=np.empty(4)
    for j in range(len(w)):
        mask=(branch==j)
        if mask.any() and len(np.unique(y[mask]))==2:
            w[j],bias[j]=fisher(x[mask],y[mask])
        else:
            w[j],bias[j]=fisher(x,y)
    np.savez(d/(name+'-weights.npz'),weight=w,bias=bias)
    x,branch,b=observe(d,arm,'test',cells,pairs,boundary)
    margin=(np.sum(x*w[branch],axis=1)+bias[branch])*(1-2*b)
    assert np.isfinite(margin).all()
    # Offline scores. Calibration is not assumed for a Fisher discriminant.
    pos=(margin/2).astype(np.float32)
    with (d/(name+'-test.csv')).open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['row','pred','time_ns','score0','score1'])
        for j,value in enumerate(pos):
            out.writerow([j,int(value>0),-1,-value,value])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--shape',type=Path,default=Path('.'))
    p.add_argument('--arms',nargs='+',default=['joint','blocks'])
    a=p.parse_args()
    for arm in a.arms:
        for pre in [False,True]:
            run(a.data,arm,a.shape,pre)
