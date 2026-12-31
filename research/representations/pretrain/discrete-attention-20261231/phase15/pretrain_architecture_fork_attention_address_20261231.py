"""Compile positive raw probes into integer-verified addresses of a native predictor.
Length horizon enumeration charged explicitly; suitable only if caller's memory can hold it.
"""
from collections import Counter
from math import gcd
from time import perf_counter
from functools import reduce
import base64,hashlib
import numpy as np
def horizon(F,E,expected_n,cap):
    # A^l columns in lexicographic order. For this audited CP legal m*(A**cap)*8 bytes.
    F=np.asarray(F,dtype=np.int64);E=np.asarray(E,dtype=np.int64);A=len(F);m=len(E)
    a=np.ones((1,m),dtype=np.int64);q=0;den=int(E[0].sum())
    while len(set(row.tobytes() for row in a.T))!=expected_n:
        if q>=cap or int(a.max())*int(E.max())>np.iinfo(np.int64).max:return None,None
        # Each observed next word x+old has conditional likelihood E[k,x] * old[F_x(k)].
        a=np.concatenate([a[:,F[x]]*E[:,x] for x in range(A)]);q+=1
    assert all(int(tot)==den**q for tot in a.sum(axis=0))
    return a,q
def var(n):
    z=[]
    while n>=128:z.append((n&127)|128);n>>=7
    return bytes(z+[n])
def compile_forks(F,E0,cap,deadline=None):
    F=np.asarray(F);E=1+256*np.asarray(E0,dtype=np.int64);m=len(E);T=perf_counter()
    a,L=horizon(F,E,m,cap)
    if a is None:return dict(status='HORIZON_LIMIT')
    c=a//np.gcd.reduce(a,axis=1)[:,None]
    bank,inds=np.unique(c,axis=0,return_index=True)
    # Positive common rescaling of a complete outcome column cannot change any posterior odds.
    data=[b'FKP1',var(m),var(L)];length=[];distinct=[];masses=[];end=perf_counter();slots=[]
    for i in range(m):
        ints=[1]*m;path=[];w=np.ones(m);w[i]=0
        proposal=np.sqrt(bank.astype(float)/bank[:,i,None])
        while 3*(sum(ints)-ints[i])>ints[i]:
            if deadline is not None and perf_counter()-T>=deadline:break
            b=int(np.argmin(proposal@w));z=int(inds[b]);path.append(z)
            ints=[u*int(v) for u,v in zip(ints,bank[b])];g=reduce(gcd,ints);ints=[u//g for u in ints]
            # Float proposal only. Exact rational current odds and final certificate are authoritative.
            q=np.array([float(u/sum(ints)) for u in ints]);q[i]=0
            w=np.sqrt(q)
        if 3*(sum(ints)-ints[i])>ints[i]:return dict(status='OPERATING_BUDGET',completed=i,elapsed=perf_counter()-T)
        # Re-score from ORIGINAL microtickets, not the compressed columns.
        z=[1]*m
        for j in path:z=[u*int(t) for u,t in zip(z,a[j])]
        assert 3*(sum(z)-z[i])<=z[i] and all(u*ints[i]==v*z[i] for u,v in zip(z,ints))
        length.append(len(path));distinct.append(len(set(path)));masses.append(z[i]/sum(z))
        data.extend((var(len(path)),b''.join(j.to_bytes(L,'big') for j in path)))
    cp=b''.join(data)
    return dict(status='ALL_EXACT',raw_horizon=L,states=m,outcomes=len(a),distinct_likelihood_rays=len(bank),
                initial_table_bytes=a.nbytes,proposal_rows_bytes=proposal.nbytes,preparation_seconds=end-T,
                total_seconds=perf_counter()-T,leaf_counts=length,unique_leaf_counts=distinct,
                verified_min_posterior=min(masses),max_leaf_count=max(length),wire_bytes=len(cp),
                sha=hashlib.sha256(cp).hexdigest(),cp=base64.b64encode(cp).decode())
