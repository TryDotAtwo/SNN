"""Exact all-grid one-coordinate renewal/DAG likelihood. No float scoring.
P[k] is coefficient of x^k (1-x)^(degree-k), with binomial multiplicity INCLUDED.
Graph vertices are ordered integers 0..N; each edge weight has this positive form.
A positive *observed* path need not take every parameter draw; pad via x+(1-x)=1.
"""
from fractions import Fraction as F
from math import comb,prod
from collections import defaultdict,Counter
from functools import lru_cache

ZERO=(F(0),); ONE=(F(1),)
def constant(x):return (F(x),)
def canon(p):
    p=tuple(map(F,p))
    assert p and all(x>=0 for x in p)
    d=len(p)-1
    # Safe compression of a constant polynomial only.
    if all(a==p[0]*comb(d,k) for k,a in enumerate(p)):return (p[0],)
    return p
def affine(a,b):return canon((a,b))
def add(p,q):
    if p==ZERO:return q
    if q==ZERO:return p
    d=max(len(p),len(q))-1
    p=elevate(p,d);q=elevate(q,d)
    return canon(tuple(a+b for a,b in zip(p,q)))
def mul(p,q):
    if p==ZERO or q==ZERO:return ZERO
    if p==ONE:return q
    if q==ONE:return p
    if len(p)==1:return tuple(p[0]*x for x in q)
    if len(q)==1:return tuple(q[0]*x for x in p)
    a=[F(0)]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q):a[i+j]+=x*y
    return canon(a)
@lru_cache(None)
def binrow(n):return tuple(F(comb(n,k)) for k in range(n+1))
def elevate(p,d):
    assert d>=len(p)-1
    n=d-len(p)+1
    if not n:return p
    r=binrow(n);a=[F(0)]*(d+1)
    for i,x in enumerate(p):
        for j,y in enumerate(r):a[i+j]+=x*y
    return tuple(a)
def evaluate(p,x):
    x=F(x);assert 0<=x<=1
    if len(p)==1:return p[0]
    a=x.numerator;b=x.denominator-a;d=len(p)-1
    if not a:return p[0]
    if not b:return p[-1]
    return sum((v*a**k*b**(d-k) for k,v in enumerate(p)),F(0))/x.denominator**d
def restrict(p,lo,hi):
    lo,hi=F(lo),F(hi)
    assert 0<=lo<=hi<=1
    if lo==hi:return constant(evaluate(p,lo))
    if len(p)==1:return p
    # Restrict standard Bernstein controls to [lo,hi].
    d=len(p)-1
    def split(vals,x):
        l=[vals[0]];r=[vals[-1]]
        while len(vals)>1:
            vals=[(1-x)*a+x*b for a,b in zip(vals,vals[1:])]
            l.append(vals[0]);r.append(vals[-1])
        return l,r[::-1]
    v=[p[k]/comb(d,k) for k in range(d+1)]
    _,v=split(v,lo)
    v,_=split(v,(hi-lo)/(1-lo))
    return canon(tuple(z*comb(d,k) for k,z in enumerate(v)))
def bounds(p,lo=0,hi=1):
    q=restrict(p,lo,hi);d=len(q)-1
    z=[x/comb(d,k) for k,x in enumerate(q)]
    return min(z),max(z)
def edge_lists(n,edges):
    E=[{} for _ in range(n+1)]
    for u,v,p in edges:
        assert 0<=u<v<=n
        p=canon(p)
        if p!=ZERO:E[u][v]=add(E[u].get(v,ZERO),p)
    return E
def path_rows(E,x=None):
    """Exact DP on already canonicalized adjacency rows."""
    n=len(E)-1
    if x is None:
        A=[ZERO]*(n+1);A[0]=ONE
        for u,row in enumerate(E):
            for v,w in row.items():A[v]=add(A[v],mul(A[u],w))
        return A[-1]
    A=[F(0)]*(n+1);A[0]=F(1)
    for u,row in enumerate(E):
        for v,w in row.items():A[v]+=A[u]*evaluate(w,x)
    return A[-1]
def paths(n,edges,x=None):
    """Full direct exact fallback with construction charged."""
    return path_rows(edge_lists(n,edges),x)
def factored(n,edges):
    E=edge_lists(n,edges)
    a=0;out=[]
    while a<n:
        b=a+1;p=a;rows=[]
        while p<b:
            for v,w in E[p].items():
                rows.append((p-a,v-a,w));b=max(b,v)
            p+=1
        out.append((b-a,rows));a=b
    return out
def changed_depth(n,edges):
    d=[-1]*(n+1);d[0]=0
    E=edge_lists(n,edges)
    for u,row in enumerate(E):
        if d[u]<0:continue
        for v,p in row.items():d[v]=max(d[v],d[u]+(len(p)>1))
    return d[-1]
def one_use(n,edges):
    """Sum exact constant-only bridges, then one changed edge (mutually exclusive)."""
    assert changed_depth(n,edges)<=1
    A=[F(0)]*(n+1);B=[F(0)]*(n+1);A[0]=B[-1]=F(1)
    E=edge_lists(n,edges)
    for u,row in enumerate(E):
        for v,p in row.items():
            if len(p)==1:A[v]+=A[u]*p[0]
    for u in range(n-1,-1,-1):
        for v,p in E[u].items():
            if len(p)==1:B[u]+=p[0]*B[v]
    z=constant(A[-1])
    for u,row in enumerate(E):
        for v,p in row.items():
            if len(p)>1:z=add(z,mul(constant(A[u]*B[v]),p))
    return z

def contract(n,edges,pair_cap):
    """Exact neutral-only elimination. Aborted compilation leaves original graph valid.
    pair_cap counts cross products, not total RAM/wall clock.
    """
    E=edge_lists(n,edges);I=[set() for _ in E];keep={0,n}
    for u,row in enumerate(E):
        for v,p in row.items():
            I[v].add(u)
            if len(p)>1:keep.update((u,v))
    work=0
    for v in range(1,n):
        if v in keep:continue
        back=tuple(I[v]);ahead=tuple(E[v].items())
        assert all(len(E[u][v])==1 for u in back) and all(len(p)==1 for t,p in ahead)
        k=len(back)*len(ahead)
        if work+k>pair_cap:return n,edges,dict(contract_aborted=1,contract_pairs=work,eliminated=0)
        work+=k
        for u in back:
            a=E[u].pop(v)[0]
            for t,p in ahead:
                b=constant(a*p[0]);E[u][t]=add(E[u].get(t,ZERO),b);I[t].add(u)
        for t,_ in ahead:I[t].discard(v)
        E[v].clear();I[v].clear()
    K=sorted(keep);idx={x:i for i,x in enumerate(K)}
    z=[(idx[u],idx[v],w) for u in K for v,w in E[u].items()]
    assert all(v in keep for u in K for v in E[u])
    return len(K)-1,z,dict(contract_aborted=0,contract_pairs=work,eliminated=n+1-len(K))

def estimates(n,edges,nq):
    """Structural term-operation estimates, not calibrated time or bit costs."""
    rows=edge_lists(n,edges)
    D=[0]*(n+1)
    for u,row in enumerate(rows):
        for v,p in row.items():D[v]=max(D[v],D[u]+len(p)-1)
    # DP convolution + worst full degree elevation when equalizing *at the merge*.
    coeff=0;direct=0
    for u,row in enumerate(rows):
        for v,p in row.items():
            a=D[u];b=len(p)-1;t=a+b;diff=D[v]-t
            coeff+=(a+1)*(b+1)+(t+1)*(diff+1)+D[v]+1
            direct+=len(p)+2
    coeff+=nq*(D[-1]+1);direct*=nq
    return coeff,direct,D[-1]

class Family:
    def __init__(self,n,edges,candidates,force=None):
        self.f=F(1);self.parts=[];self.poly=Counter();self.log=Counter()
        self.log["original_vertices"]=n+1;self.log["raw_edges"]=len(edges)
        self.log['grid']=len(candidates);assert candidates
        for m,E in factored(n,edges):
            self.log["components"]+=1
            if not any(len(p)>1 for u,v,p in E):
                self.f*=paths(m,E,0);continue
            self.log['changed_components']+=1
            if force=="direct":
                self.parts.append(edge_lists(m,E));self.log["direct"]+=1;continue
            if force is None and changed_depth(m,E)<=1:
                z=one_use(m,E);self.addpoly(z);self.log["one_use"]+=1
                self.log["max_degree"]=max(self.log["max_degree"],len(z)-1);continue
            # Spend at most one structural replay's number of edge products to
            # prepare neutral contraction, unless caller explicitly forces polynomial.
            m2,E2,log=contract(m,E,len(E))
            self.log.update(log)
            a,b,d=estimates(m2,E2,len(candidates))
            self.log['projected_polynomial_terms']+=a;self.log['projected_direct_terms']+=b
            if force=="poly" or a<=b:
                z=paths(m2,E2);self.addpoly(z);self.log["poly"]+=1
                self.log["max_degree"]=max(self.log["max_degree"],len(z)-1)
            else:
                self.parts.append(edge_lists(m2,E2));self.log["direct"]+=1
        self.log["stored_coefficients"]=sum(len(p) for p in self.poly)+sum(len(w) for R in self.parts for row in R for w in row.values())
        self.log["unique_polynomial_factors"]=len(self.poly)
    def addpoly(self,p):
        # Equivalent factors up to positive scale: group exactly, retain multiplicity.
        q=evaluate(p,F(1,2));self.f*=q
        if q and len(p)>1:self.poly[tuple(z/q for z in p)]+=1
    def exact(self,x):
        z=self.f
        for p,count in self.poly.items():z*=evaluate(p,x)**count
        for E in self.parts:z*=path_rows(E,x)
        return z
    def scores(self,xs):return [self.exact(x) for x in xs]
    def bounds(self,lo,hi):
        a=b=self.f
        for p,count in self.poly.items():
            x,y=bounds(p,lo,hi);a*=x**count;b*=y**count
        for E in self.parts:
            R=[{v:bounds(w,lo,hi)for v,w in row.items()}for row in E]
            x=path_rows([{v:constant(z[0])for v,z in row.items()}for row in R],0)
            y=path_rows([{v:constant(z[1])for v,z in row.items()}for row in R],0)
            a*=x;b*=y
        return a,b

def choose(families,grid,wire_bits,inc_index=None):
    """Exact best finite point (candidate-index ties), including genuine code cost.
    grid sorted unique rationals; wire_bits is total objective bits per candidate.
    Uses interval upper from product of DAG factors and minimum actual code bits.
    May be slower than vector scoring; no wall or operation guarantee.
    """
    grid=tuple(map(F,grid));assert grid and all(a<b for a,b in zip(grid,grid[1:]))
    assert len(grid)==len(wire_bits) and all(isinstance(k,int) and k>=0 for k in wire_bits)
    def score(i):return prod(f.exact(grid[i]) for f in families)/F(2**wire_bits[i])
    seen={};i=0 if inc_index is None else inc_index
    seen[i]=score(i);best=i
    # Controls require exact indexed tie. Weakly bounded later candidates can be skipped.
    stack=[(0,len(grid)-1)];nodes=pruned=0
    while stack:
        a,b=stack.pop();nodes+=1
        if a==b and a in seen:continue
        ub=prod(f.bounds(grid[a],grid[b])[1]for f in families)/F(2**min(wire_bits[a:b+1]))
        if ub<seen[best] or (ub==seen[best] and a>=best):
            pruned+=b-a+1;continue
        m=(a+b)//2
        if m not in seen:seen[m]=score(m)
        if seen[m]>seen[best] or (seen[m]==seen[best] and m<best):best=m
        if m<b:stack.append((m+1,b))
        if a<m:stack.append((a,m-1))
    return best,seen[best],dict(exact_point_evaluations=len(seen),bounded_nodes=nodes,pruned_points=pruned)
