"""Learn the physical lookup table using training messages and labels only.

No generator metadata, pairing of rows or privileged target addresses are
used for estimation. Reordering examples leaves all intersections unchanged.
"""
import argparse
from pathlib import Path
import csv
import time
import numpy as np


def identify(x,y):
    n,t,f=x.shape
    if t!=100 or f%2 or len(y)!=n:raise ValueError('packet layout')
    candidates=np.ones((f,f),dtype=bool)
    write=np.zeros(f,dtype=bool)
    for row,label in zip(x,y):
        early=row[0] if row[0].any() else row[20]
        write |= early>0
        query,=np.flatnonzero(row[60])
        old=int(label)^int(row[60,query]==1)
        candidates[query] &= (early>0)&((early==1)==old)
    if not np.all(candidates.sum(1)==1):
        raise ValueError('training data do not determine the table uniquely')
    source=candidates.argmax(1)
    assert np.array_equal(np.flatnonzero(write),np.unique(source))
    pairs=[]
    for i in np.flatnonzero(write):
        if source[i]!=i: raise ValueError('write keys')
        j,=np.flatnonzero((source==i)&~write)
        pairs.append((i,j))
    return np.asarray(pairs)


def save(d):
    raw=np.memmap(d/'train.u8',dtype='u1',mode='r')
    with (d/'train.csv').open() as f:
        y=np.array([int(r['target']) for r in csv.DictReader(f)])
    x=raw.reshape(len(y),100,-1)
    t=time.perf_counter()
    pairs=identify(x,y)
    elapsed=time.perf_counter()-t
    np.savetxt(d/'learned.txt',pairs,fmt='%d',header=str(len(pairs)),comments='')
    # Post-fit equivalence of the physical write → read pairs.
    physical=np.loadtxt(d/'ports.txt',dtype=int,skiprows=1)
    assert np.array_equal(pairs,physical[np.argsort(physical[:,0])])
    print('IDENTIFIED',len(pairs),len(y),elapsed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    save(p.parse_args().data)
