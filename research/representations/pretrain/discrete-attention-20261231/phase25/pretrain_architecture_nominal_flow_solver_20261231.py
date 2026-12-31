"""Discrete min-cost circulation on deviations from a default ticket row.
inc[i,v,j-1] = objective gain for adding seat j to that coordinate, nonnegative and nonincreasing.
Mathematical algorithm exact in exact real arithmetic; NumPy implementation compares binary64 marginal sums.
"""
import numpy as np
from collections import Counter,defaultdict

def seat_row(table,D,default):
    if not table:return np.array(default,dtype=int)
    # Concave rows: select greatest next gain, deterministic tie order by output code.
    own=np.zeros(len(default),dtype=int);keys=sorted(table)
    for t in range(D):
        v=max(keys,key=lambda k:table[k][own[k]] if own[k]<D else -float('inf'))
        own[v]+=1
    return own

def fitrows(inc,d,K):
    d=np.asarray(d,dtype=int);D=int(sum(d));n=len(inc);m=len(d);base=np.tile(d,(n,1))
    if not K:return base,dict(augmentations=0,fp_residual_gain_upper=0)
    if K>=n:return np.asarray([seat_row(x,D,d) for x in inc]),dict(augmentations=None,fp_residual_gain_upper=None)
    vals=np.flatnonzero(d).tolist();L=len(vals);X=np.zeros((n,L),int);Y=np.zeros((n,m),int)
    refund=np.zeros((n,L,D+1))
    for j,v in enumerate(vals):
        for i,row in enumerate(inc):
            if v in row:refund[i,j,1:]=row[v]
    # Avoid silent float predecessor cycles from algebraically equal return routes. Scale from measured
    # magnitudes, graph path length, and machine epsilon, not a correctness proof for binary64.
    scale=max(1.,max((float(t[0]) for row in inc for t in row.values()),default=0.))
    tol=np.finfo(float).eps*scale*(2*L+3)*4;steps=0;peak=0.;added=0.
    for _ in range(K*D+1):
        sums=X.sum(0);dv=np.where(sums<K*d[vals],0.,np.inf);pv=np.full(L,-1,int);di=np.full(n,np.inf);pi=np.full(n,-1,int);a=np.arange(n)
        # Every augmenting path alternates at most L distinct donor labels, hence at most L+1 forward rounds.
        for _it in range(L+1):
            ch=False
            for j,v in enumerate(vals):
                if not np.isfinite(dv[j]):continue
                old=d[v]-X[:,j];cand=dv[j]+refund[a,j,old];imp=(old>0)&(cand+tol<di)
                if np.any(imp):di[imp]=cand[imp];pi[imp]=j;ch=True
            for i,j in zip(*np.nonzero(X)):
                v=vals[j];c=di[i]-refund[i,j,d[v]-X[i,j]+1]
                if c+tol<dv[j]:dv[j]=c;pv[j]=i;ch=True
            if not ch:break
        winner=None
        for i,row in enumerate(inc):
            if not np.isfinite(di[i]):continue
            for v,w in row.items():
                k=d[v]+Y[i,v]
                if k<D:
                    h=float(w[k]-di[i])
                    if winner is None or h>winner[0]:winner=(h,i,v)
        if winner is None or winner[0]<=tol:
            peak=0. if winner is None else max(winner[0],0.);break
        h,i,v=winner;added+=h;Y[i,v]+=1;seen=set()
        while True:
            j=pi[i];assert j>=0 and j not in seen;seen.add(j);X[i,j]+=1
            if pv[j]<0:break
            i=pv[j];assert X[i,j]>0;X[i,j]-=1
        steps+=1
    q=base+Y
    for j,v in enumerate(vals):q[:,v]-=X[:,j]
    assert (q>=0).all() and np.all(q.sum(1)==D) and np.all(np.maximum(d-q,0).sum(0)<=K*d)
    return q,dict(augmentations=steps,fp_residual_gain_upper=peak,fp_path_tolerance=float(tol),objective_gain_path=float(added),overlapping_surplus_deficit=int(sum(np.minimum(X[:,j],Y[:,v]).sum() for j,v in enumerate(vals))))

def smallcheck():
    from itertools import product
    from fractions import Fraction
    # Actual integer products for a deliberately coupled 3-row / 2-output domain.
    C=[[3,0],[1,3],[0,4]];D=3;d=np.array([2,1])
    inc=[{v:c*np.log(np.arange(2,D+2)/np.arange(1,D+1)) for v,c in enumerate(row) if c} for row in C]
    q,r=fitrows(inc,d,1)
    def score(q):return int(np.prod([int((1+int(j))**c) for row,cr in zip(q,C) for j,c in zip(row,cr)],dtype=object))
    allobj=[]
    for a in product(range(D+1),repeat=len(C)):
        z=np.array([[x,D-x] for x in a])
        if np.all(np.maximum(d-z,0).sum(0)<=d):allobj.append(score(z))
    assert score(q)==max(allobj)
    return dict(feasible_rowsystems=len(allobj),exact_best_product=score(q),augmentations=r['augmentations'])
