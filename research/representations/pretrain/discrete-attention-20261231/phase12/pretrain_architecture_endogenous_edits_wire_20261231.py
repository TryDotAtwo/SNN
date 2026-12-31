"""Exact FWA1 wire consequences for the one-byte index regime. Canonical pack fallback elsewhere."""
import numpy as np
from collections import defaultdict
from pretrain_architecture_finite_actions_20261231 import opwire,var,pack
def inwire(high):
 exc=256-high
 return np.minimum(257,2+np.where(exc<128,1,2)+2*exc)
def deltas(F,E):
 A,m=F.shape;rows,ids,cnt=np.unique(F,axis=0,return_inverse=True,return_counts=True);k=len(rows);res=np.zeros((A,m,m),np.int64)
 if A!=256:raise ValueError('FWA1 protocol alphabet')
 if max(k+1,m)>=128:
    # General wire path, potentially expensive; no false application of the micro-index cost formula.
    b=len(pack(F,E))
    for a in range(A):
        for s in range(m):
            z=F.copy()
            for v in range(m):
                z[a,s]=v;res[a,s,v]=len(pack(z,E))-b
    return res
 holes=defaultdict(dict)
 for i,row in enumerate(rows):
    for s in range(m):holes[s,tuple(row[:s]),tuple(row[s+1:])][row[s]]=i
 dx=np.zeros((k,m,m),int);u=np.arange(m);nn=inwire(int(max(cnt)))
 for j,row in enumerate(rows):
    wc=len(opwire(row));cnt1=cnt.copy();cnt1[j]-=1;h0=int(max(cnt1));n=np.bincount(row,minlength=m);ham=np.count_nonzero(row!=u)
    for s,t in enumerate(row):
        na=n.copy();na[t]-=1;freq=np.maximum(na.max(),na+1);nz=ham-int(t!=s)+(u!=s).astype(int)
        ow=np.minimum(np.minimum(1+m,2+2*nz),3+2*(m-freq));ow[nz==0]=1;ow[freq==m]=2
        known=holes[s,tuple(row[:s]),tuple(row[s+1:])];newcnt=np.ones(m,int)
        for v,idx in known.items():newcnt[v]=cnt1[idx]+1;ow[v]=0
        # If the removed unique old operation is reused by leaving v=t, total wire is unchanged, handled explicitly below.
        dx[j,s]=ow-(wc if cnt[j]==1 else 0)+inwire(np.maximum(h0,newcnt))-nn;dx[j,s,t]=0
 return dx[ids]
