"""Unsupervised native byte-class candidate masks. No separator list or task metadata.
Agglomerate a tied source/destination class-bigram model by least conditional
log-likelihood loss at each step; freeze the special begin-document predecessor.
All nodes and complements may be proposed to downstream causal likelihood search.
This is Brown-style clustering, not a claim about global optimality of the hierarchy.
"""
import numpy as np
from math import isfinite
def f(x):
    x=np.asarray(x,dtype=float);out=np.zeros_like(x);m=x>0
    out[m]=x[m]*np.log(x[m]);return out
def statistics(docs,weights=None):
    docs=[bytes(x) for x in docs];weights=[1.]*len(docs) if weights is None else list(weights)
    if len(weights)!=len(docs) or any(not isfinite(w) or w<0 for w in weights):raise ValueError("bad doc weights")
    # First observed order (not numeric ID) resolves genuine symmetries under token relabeling.
    alph=list(dict.fromkeys(x for d,w in zip(docs,weights) if w for x in d));A=len(alph);ix={c:i for i,c in enumerate(alph)}
    C=np.zeros((A+1,A+1));BOS=A
    for d,w in zip(docs,weights):
        if not w:continue
        prev=BOS
        for x in d:j=ix[x];C[prev,j]+=w;prev=j
    return alph,C
def objective(C):
    # Drop constant term sum over raw b of n_b log n_b (unchanged under class merges).
    return float(f(C).sum()-f(C.sum(0)).sum()-f(C.sum(1)).sum())
def merge_table(C,a,b):
    # b disappears, a survives, BOS remains last.
    x=C.copy();x[a,:]+=x[b,:];x[:,a]+=x[:,b]
    return np.delete(np.delete(x,b,axis=0),b,axis=1)
def deltas(C):
    """All legal single-merge deltas. O(A^3) native scalar work, O(A^2) temporary space."""
    K=len(C)-1
    u=f(C);ro=C.sum(1);ci=C.sum(0);fr=f(ro);fc=f(ci)
    out=np.full((K,K),-np.inf)
    for a in range(K-1):
        bs=np.arange(a+1,K)
        rr=f(C[a,:]+C[bs,:])-u[a,:]-u[bs,:]
        cc=f(C[:,a][:,None]+C[:,bs])-u[:,a][:,None]-u[:,bs]
        n=np.arange(len(bs)); cross=rr.sum(1)-rr[:,a]-rr[n,bs]+cc.sum(0)-cc[a,:]-cc[bs,n]
        same=C[a,a]+C[a,bs]+C[bs,a]+C[bs,bs]
        internal=f(same)-u[a,a]-u[a,bs]-u[bs,a]-u[bs,bs]
        den=f(ro[a]+ro[bs])-fr[a]-fr[bs]+f(ci[a]+ci[bs])-fc[a]-fc[bs]
        out[a,bs]=cross+internal-den
    return out
def byte_classes(docs,weights=None):
    alph,C=statistics(docs,weights);cl=[(a,) for a in alph];nodes=cl[:];merges=[]
    while len(cl)>=2:
        D=deltas(C);a,b=np.unravel_index(D.argmax(),D.shape);a=int(a);b=int(b)
        node=cl[a]+cl[b];merges.append((len(cl),cl[a],cl[b],float(D[a,b])));nodes.append(node)
        C=merge_table(C,a,b);cl[a]=node;del cl[b]
    return alph,nodes,merges
def masks(docs,weights=None):
    alph,nodes,merges=byte_classes(docs,weights);univ=frozenset(alph);out={}
    for n in nodes:
        k=frozenset(n)
        for mask in (k,univ-k):
            if mask and mask!=univ:out.setdefault(mask,tuple(sorted(mask)))
    return list(out.values()),dict(alphabet=len(alph),merges=len(merges),proposals=len(out))
