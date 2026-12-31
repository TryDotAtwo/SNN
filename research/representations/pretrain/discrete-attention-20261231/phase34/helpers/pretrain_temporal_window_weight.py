"""Exact grouped fixed-support tied temporal weight bank.
Arbitrary nonnegative rational coefficients on overlapping inclusive bands.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from dataclasses import dataclass
from math import prod
import heapq
import mixture_power as P
from temporal_positions import band

def dot(a,b):return sum(x*y for x,y in zip(a,b))
def factor(u,v,w):return (1+dot(u,w))/(1+dot(v,w))
def box_range(u,v,L,H):
    """Exact linear-fractional extrema over nonnegative weight box.
    At optimum r, set upper iff u_j-r v_j>0 for max, lower iff <0;
    sort slopes and sweep at most J+1 threshold vertices each direction."""
    assert len(u)==len(v)==len(L)==len(H)and all(0<=a<=b for a,b in zip(L,H))
    I=[j for j in range(len(u))if L[j]!=H[j]and(u[j]or v[j])]
    I.sort(key=lambda j:(not bool(v[j]),u[j]/v[j]if v[j]else F(0)))
    a=1+dot(u,L);d=1+dot(v,L);lo=hi=a/d
    x,y=a,d
    for j in I:
        diff=H[j]-L[j];x+=u[j]*diff;y+=v[j]*diff
        lo=min(lo,x/y)
    x,y=a,d
    for j in reversed(I):
        diff=H[j]-L[j];x+=u[j]*diff;y+=v[j]*diff
        hi=max(hi,x/y)
    return lo,hi

@dataclass(frozen=True)
class Candidate:
    key:object
    W:tuple
    bits:int
    def __post_init__(self):
        object.__setattr__(self,'W',tuple(map(F,self.W)))
        assert all(x>=0 for x in self.W)and isinstance(self.bits,int)and self.bits>=0

class Bank:
    """Relative likelihood to declared anchor weights; fixed other mixture
    masses must be in same per-group anchor gauge. Count scans once per
    distinct band, actual causal route fixed.
    """
    def __init__(self,traces,bands,alpha=1,anchor=None,fixed=None,ticket=None,extra=None):
        self.bands=tuple(band(*b)for b in bands);J=len(self.bands);self.J=J
        self.anchor=tuple(F(0)for _ in self.bands)if anchor is None else tuple(map(F,anchor))
        assert len(self.anchor)==J and all(x>=0 for x in self.anchor)
        alpha=F(alpha);assert alpha>0
        self.G={};self.log=Counter();self.traces=tuple(traces)
        for d,tr in enumerate(self.traces):
            V={b:tr.counts(*b,cache=False)for b in dict.fromkeys(self.bands)}
            self.log['count_vectors_built']+=len(V);self.log['source_count_cells']+=2*tr.T*len(V)
            for t,(q,y,b) in enumerate(tr.rows):
                a,n=(alpha*b,alpha)if extra is None else tuple(map(F,extra[d][t]));assert 0<a<=n
                g=(d,q);R=self.G.setdefault(g,Counter());self.log['observations']+=1
                u=tuple(F(V[b][1][t])/a for b in self.bands);v=tuple(F(V[b][0][t])/n for b in self.bands)
                if u==v:self.log['neutral_rows']+=1;continue
                R[u,v,factor(u,v,self.anchor)]+=1
        self.fixed={g:F(0 if fixed is None else fixed[g])for g in self.G}
        self.ticket={g:F(1 if ticket is None else ticket[g])for g in self.G}
        assert all(self.fixed[g]>=0 and self.ticket[g]>=0 and self.fixed[g]+self.ticket[g]>0 for g in self.G)
        self.pure=all(self.fixed[g]==0 and self.ticket[g]==1 for g in self.G)
        self.H=Counter()
        if self.pure:
            for R in self.G.values():self.H.update(R)
        self.log['unique_rows']=len(self.H)if self.pure else sum(len(r)for r in self.G.values())
        self.cache={}
    def score_rows(self,fun,bits):
        if self.pure:return P.product(((fun(*x),n)for x,n in self.H.items()),bits)
        return P.product(((self.fixed[g]+self.ticket[g]*prod(fun(*x)**m for x,m in R.items()),1)for g,R in self.G.items()),bits)
    def score(self,c):
        assert len(c.W)==self.J
        key=c.W,c.bits
        if key not in self.cache:
            self.cache[key]=self.score_rows(lambda u,v,r:factor(u,v,c.W)/r,c.bits)
            self.log['evaluated_candidates']+=1;self.log['factor_row_evals']+=self.log['unique_rows']
        return self.cache[key]
    def bound(self,C):
        L=tuple(min(c.W[j]for c in C)for j in range(self.J));H=tuple(max(c.W[j]for c in C)for j in range(self.J))
        z=self.score_rows(lambda u,v,r:box_range(u,v,L,H)[1]/r,min(c.bits for c in C))
        self.log['bound_row_evals']+=self.log['unique_rows'];return z

class Item:
    def __init__(self,C,z):self.C=C;self.z=z
    def __lt__(self,b):return self.z>b.z
def optimize(B,candidates,node_cap=None):
    D={}
    for c in candidates:
        assert len(c.W)==B.J
        if c.W not in D or c.bits<D[c.W].bits:D[c.W]=c
    C=tuple(D.values())
    if not C:return None,None,None,{'infeasible':True}
    ans=min(C,key=lambda c:c.bits);best=B.score(ans);Q=[];L=Counter()
    def add(C):
        nonlocal best,ans
        if len(C)<=2:
            for c in C:
                z=B.score(c)
                if z>best:best,ans=z,c
            return
        z=B.bound(C);L['bounds']+=1
        if z<=best:L['pruned']+=1;return
        heapq.heappush(Q,Item(C,z))
    add(C)
    while Q and (node_cap is None or L['splits']<node_cap):
        n=heapq.heappop(Q)
        if n.z<=best:continue
        k=max(range(B.J),key=lambda j:len({c.W[j]for c in n.C}))
        S=sorted(n.C,key=lambda c:c.W[k]);m=len(S)//2
        add(tuple(S[:m]));add(tuple(S[m:]));L['splits']+=1
    hi=max([best]+[n.z for n in Q])
    return best,ans,hi,dict(L,complete=hi<=best,bank=dict(B.log))
