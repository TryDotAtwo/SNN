"""FKP1 independent portable reader/executor. Shared FWA1 ABI required by caller.
Each leaf runs from the SAME initial native state; comparing with a continued run is generally incorrect.
Wire assumes a 256-byte raw alphabet and a trusted complete model. No meaning assigned to state IDs.
"""
from fractions import Fraction
from math import gcd
from functools import reduce
from itertools import product
def read_wire(b):
    if b[:4]!=b'FKP1':raise ValueError('format')
    i=4
    def integer():
        nonlocal i
        v=0;t=0
        while i<len(b):
            c=b[i];i+=1;v+=(c&127)<<t
            if c<128:return v
            t+=7
        raise ValueError('truncated integer')
    m,L=integer(),integer();out=[]
    for _ in range(m):
        s=integer()
        if s*L>len(b)-i:raise ValueError('truncated word')
        out.append(tuple(b[i+k*L:i+(k+1)*L] for k in range(s)));i+=s*L
    if i!=len(b):raise ValueError('trailing bytes')
    return out
def query(F,E0,words):
    m=len(E0);w=[1]*m
    for z in words:
        for i in range(m):
            s=i
            for x in z:w[i]*=1+256*int(E0[s][x]);s=int(F[x][s])
        a=reduce(gcd,w);w=[u//a for u in w]
    return w
def retrieve(F,E0,words,payload,prior=None):
    w=query(F,E0,words)
    if len(payload)!=len(w):raise ValueError('payload size')
    if prior is not None:
        if len(prior)!=len(w) or any(x<0 for x in prior) or not any(prior):raise ValueError('prior')
        w=[e*q for e,q in zip(w,prior)]
    return Fraction(sum(v*u for v,u in zip(payload,w)),sum(w))
def audit_wire(F,E0,b):
    import numpy as np
    words=read_wire(b);m=len(words);assert m==len(E0);E=1+256*np.array(E0,dtype=np.int64)
    mins=[];miss=0
    for i,ws in enumerate(words):
        unit=[int(j==i) for j in range(m)]
        p=retrieve(F,E0,ws,unit);assert p>=Fraction(3,4);mins.append(p)
        # Worst-case adversarial others opposite: 0/1 oriented payloads attain these bounds.
        assert retrieve(F,E0,ws,[1-u for u in unit])==1-p
        if len(ws)>1:miss+=1
    # All possible single raw observations of either length 1 or 2, exact threshold 3/4 tested.
    # Broadcast competing sums; denominator bounded by m * 65536**2 for these two frozen CP.
    ok1=((4*E.T>=3*E.sum(axis=0)[:,None]).any(axis=0))
    ok2=ok1.copy()
    for x in range(256):
        a=E[:,x,None]*E[F[x]]
        ok2|=(4*a>=3*a.sum(axis=0)[None,:]).any(axis=1)
    q=min(mins)
    return dict(all_verified=m,worst_exact_posterior=[q.numerator,q.denominator],actual_compiled_multi_leaf=miss,
                all_single_sequential_words_len1_pass=int(sum(ok1)),all_single_sequential_words_len_le2_pass=int(sum(ok2)))
