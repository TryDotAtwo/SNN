"""Exact rational upper bounds under the independent-bit law, not empirical CIs."""
import argparse
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
from math import comb
import csv
import numpy as np


@lru_cache(None)
def b(k):
    c=F(comb(2*k,k),4**k)
    return min(F(k,4),(k+F(1,4))*c-F(1,4))


def partitioned(k,q):
    m,r=divmod(q,4)
    return (F(1,2)+(F(k-q,2)+(4-r)*b(m)+r*b(m+1))/k)


def record(k,q):
    # With a uniformly selected k-subset of P pairs, crossing counts follow
    # the hypergeometric law conditional on the fixed port layout.
    n=len(q)
    total=int(q.sum())
    weights=[(i,comb(total,i)*comb(n-total,k-i)) for i in
             range(max(0,k-(n-total)),min(k,total)+1)]
    capacity=sum(partitioned(k,i)*w for i,w in weights)/comb(n,k)
    return [k,n,total,float(F(1,2)+b(k)/k),float(capacity),float(F(n-total,n))]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ports',type=Path)
    p.add_argument('shape',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    pairs=np.loadtxt(args.ports,dtype=int,skiprows=1)
    owners=np.genfromtxt(args.shape,dtype=int,names=True,delimiter=',')['component']
    left,right=owners[pairs*len(owners)//pairs.size].T
    q=left!=right
    with args.output.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['k','address_space','separated','additive_accuracy_bound',
                    'component_accuracy_bound','component_log_gain_bound_bits'])
        for k in range(1,len(q)+1):
            row=record(k,q)
            w.writerow(row)
            if k==len(q):
                print('FULL_LOAD',*row)
