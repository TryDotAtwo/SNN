"""Data-derived signed operator proposals from repeated raw event
streams. Empirical finite Hankel-like coordinates are proposals only,
not exact population rank or valid prediction until full raw scoring.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import lgamma
from functools import lru_cache
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_signed_grid_20261231 as G
import pretrain_native_class_instrument_20261231 as H

@lru_cache(None)
def oddlog(n):return lgamma(n+.5)-lgamma(.5)
@lru_cache(None)
def denlog(n,A):return lgamma(n+A/2)-lgamma(A/2)
def kt_log(counts,A=256):
    return sum(oddlog(v) for v in counts)-denlog(sum(counts),A)
def proxy(seq):
    """Proper prequential previous-symbol KT vs IID KT raw event
    stream gain. Float ranking only; not a certified raw-base upper."""
    n=len(seq)
    if n<2:return float('-inf')
    c=Counter(seq);p=defaultdict(Counter)
    for a,b in zip(seq,seq[1:]):p[a][b]+=1
    if len(c)<2:return float('-inf')
    import math
    return -math.log(256)+sum(kt_log(tuple(q.values())) for q in p.values())-kt_log(tuple(c.values()))

def partition(seq):
    """One data-derived binary symbol partition from empirical incoming
    and outgoing transition correspondence. Float spectral proposal;
    actual raw score/code uses exact model, no known symbol semantics."""
    import numpy as np
    x=np.frombuffer(bytes(seq),dtype=np.uint8).astype(np.int32);v=np.bincount(x[:-1]*256+x[1:],minlength=65536).reshape(256,256).astype(np.float64)
    a=v.sum(1);b=v.sum(0);n=v.sum();D=np.sqrt(a[:,None]*b[None,:]);R=np.divide(v-a[:,None]*b[None,:]/n,D,out=np.zeros_like(v),where=D>0)
    Z=R@R.T+R.T@R;E,V=np.linalg.eigh(Z);q=V[:,-1];live=np.flatnonzero((a+b)>0)
    if len(live)<2 or E[-1]<=0:return None,dict(reason='no nonconstant empirical relation')
    p=[0]*256
    for i in live:p[int(i)]=int(q[i]>0)
    if len({p[int(i)] for i in live})<2:
        z=sorted((int(i) for i in live),key=lambda i:(q[i],i));n0=(len(z)+1)//2;p=[0]*256
        for i in z[n0:]:p[i]=1
    p=H.canonical(p);y=bytes(p[i] for i in seq)
    if len(set(y))<2:return None,dict(reason='degenerate partition')
    return p,dict(observed_symbols=len(live),spectral_value=float(E[-1]),class_counts=tuple(y.count(a) for a in range(2)))

def rankcols(rows,cap=None):
    """Exact column pivots of actual empirical probability table, no
    population rank claim. Keep constant column first when present."""
    m=len(rows);n=len(rows[0]);basis={};ix=[]
    for j in range(n):
        v=[row[j] for row in rows]
        for p,z in sorted(basis.items()):
            w=v[p]
            if w:v=[a-w*b for a,b in zip(v,z)]
        p=next((i for i,w in enumerate(v) if w),None)
        if p is None:continue
        q=v[p];basis[p]=tuple(w/q for w in v);ix.append(j)
        if cap is not None and len(ix)>=cap:break
    return tuple(ix)

def empirical(seq,maxdim):
    """Minimum empirical context/probe depth in offered code-derived
    rank menu giving rank>=3. Whole raw labels only, KT-smoothed future
    words, weighted least squares next observable conditional states.
    Proposal targets use complete windows, final score uses ALL events."""
    if len(set(seq))!=2:return None
    # A depth whose theoretical rows can support maxdim is a
    # representation-budget-derived proposal limit, not data guarantee.
    depthmax=(maxdim-1).bit_length()
    for depth in range(1,depthmax+1):
        m=1<<depth;mask=m-1;bits=2*depth;h=0;hist=defaultdict(Counter)
        for i,b in enumerate(seq):
            h=((h<<1)|b)&((1<<bits)-1)
            if i+1>=bits:hist[h>>depth][h&mask]+=1
        if len(hist)<3:continue
        P=tuple(sorted(hist));weights=tuple(sum(hist[p].values()) for p in P)
        Q=tuple(tuple(F(2*hist[p][v]+1,2*sum(hist[p].values())+m) for v in range(m)) for p in P)
        r=rankcols(tuple((F(1),)+q for q in Q),maxdim)
        if len(r)<3:continue
        D=tuple(j-1 for j in r if j);N=sum(weights)
        mu=tuple(sum((w*q[j] for w,q in zip(weights,Q)),F(0))/N for j in D)
        Z=tuple(tuple(q[j]-a for j,a in zip(D,mu)) for q in Q)
        rho=G.sqrt_up(max(C.dot(z,z) for z in Z))
        if not rho:continue
        X=tuple((F(1),)+tuple(v/rho for v in z) for z in Z);d=len(X[0]);at={p:i for i,p in enumerate(P)}
        cone=C.Cone(C.eye(d-1),F(1));center=cone.xi
        T0=tuple(tuple(sum((w*x[i]*x[j] for w,x in zip(weights,X)),F(0)) for j in range(d)) for i in range(d));V=C.inv(T0)
        K=[]
        for a in range(2):
            Y=[]
            for p,q in zip(P,Q):
                f=sum((q[v] for v in range(a*(m//2),(a+1)*(m//2))),F(0));n0=((p<<1)|a)&mask
                y=X[at[n0]] if n0 in at else center;Y.append(C.scale(y,f))
            A=tuple(tuple(sum((w*x[i]*y[j] for w,x,y in zip(weights,X,Y)),F(0)) for j in range(d)) for i in range(d));K.append(C.mm(V,A))
        assert C.mv(C.sumop(K,d),cone.xi)==cone.xi
        return dict(cone=cone,K=tuple(K),depth=depth,empirical_rows=len(P),weights=weights,rank=d,probes=D,
            scale=rho,alpha=center,windows=N)
    return None

def quantize(K,p):
    q=F(2)**(-p);n=len(K[0]);V=[]
    # Independent rounded entries, then last class mass column
    # exactly restored to total normalization.
    for A in K:V.append([list(q*G.nearest(x/q) for x in r) for r in A])
    for i in range(n):V[-1][i][0]=F(int(i==0))-sum(A[i][0] for A in V[:-1])
    return tuple(tuple(tuple(r) for r in A) for A in V)

def bound_terms(A,cone):
    d=cone.d;a=A[0][0];b=C.mv(A,cone.xi)[1:];c=A[0][1:];D=tuple(r[1:] for r in A[1:])
    u=G.sqrt_up(cone.H*C.qform(cone.GI,b));v=G.sqrt_up(C.qform(cone.G,c)/cone.H)
    M=C.mm(C.mm(C.mm(cone.GI,D),cone.G),C.tr(D));z=G.sqrt_up(sum((M[i][i] for i in range(d-1)),F(0)))
    return a,u,v,z

def attenuation(K,cone,marginal):
    """Exact positive fallback mix with interior rank-one center reset.
    Uniform block-norm certificate gives a nonzero dyadic scale if
    marginal positive; not optimization of hidden arithmetic."""
    n=cone.d;I=cone.xi;R=tuple(tuple(C.scale(I,p*x) for x in I) for p in marginal)
    D=tuple(C.msub(A,B) for A,B in zip(K,R));v=[]
    for p,A in zip(marginal,D):
        a,u,b,c=bound_terms(A,cone);L=abs(a)+u+b+c
        v.append(p/L if L else F(1))
    hi=min((F(1),)+tuple(v));b=G.two(-G.ceil_log2(1/hi)) if hi<1 else F(1)
    assert b>0
    X=tuple(tuple(C.add(r,C.scale(s,b)) for r,s in zip(A,B)) for A,B in zip(R,D))
    assert all(a>=u+v+z for a,u,v,z in (bound_terms(A,cone) for A in X))
    return X,b
