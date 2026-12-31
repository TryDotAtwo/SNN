"""Certified expected native-proposal call compiler. Exact finite laws/costs; scipy only proposes a primal-dual basis."""
from fractions import Fraction as F
from math import lcm
def solve(A,b):
    m=len(b);a=[[F(x) for x in row]+[F(y)] for row,y in zip(A,b)]
    if len(A)!=m or any(len(row)!=m for row in A):return None
    for i in range(m):
        t=next((j for j in range(i,m) if a[j][i]),None)
        if t is None:return None
        a[i],a[t]=a[t],a[i];s=a[i][i];a[i]=[v/s for v in a[i]]
        for j in range(m):
            if j!=i and a[j][i]:
                s=a[j][i];a[j]=[v-s*w for v,w in zip(a[j],a[i])]
    return [row[-1] for row in a]
def canon(P,Q,c):
    P=tuple(tuple(map(F,p)) for p in P);Q=tuple(map(F,Q));c=tuple(map(F,c))
    if not P or not Q or len(c)!=len(P) or any(x<0 for x in c):raise ValueError('nonnegative cost for each source')
    for p in (*P,Q):
        if len(p)!=len(Q) or any(x<0 for x in p) or sum(p)!=1:raise ValueError('normalized finite rational laws')
    return P,Q,c
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def certify(P,Q,c,n,y):
    return all(v>=0 for v in (*n,*y)) and all(dot(row,n)>=v for row,v in zip(zip(*P),Q)) and all(dot(row,y)<=v for row,v in zip(P,c)) and dot(c,n)==dot(Q,y)
def compile_plan(P,Q,c):
    P,Q,c=canon(P,Q,c);m=len(P);v=len(Q)
    rows=list(zip(*P));tot=[sum(row) for row in rows]
    if any(q>0 and not z for q,z in zip(Q,tot)):return dict(status='infeasible_support')
    # Explicit robust fallback assuming density/evaluation access, not a time guarantee.
    A=max(q/z for q,z in zip(Q,tot) if z);n0=[A]*m
    fall=dict(status='feasible_fallback_not_certified_optimal',n=n0)
    import numpy as np
    from scipy.optimize import linprog
    E=[tuple(F(i==j) for j in range(m)) for i in range(m)]
    a=np.array(rows,float); b=np.array(Q,float)
    try:r=linprog(np.array(c,float),A_ub=-a,b_ub=-b,bounds=(0,None),method='highs')
    except (ValueError,ArithmeticError):return fall
    if not r.success:return fall
    allrows=rows+E;rhs=list(Q)+[F(0)]*m
    sl=list(a@r.x-b)+list(r.x);dual=list(-r.ineqlin.marginals)+list(r.lower.marginals)
    # No epsilon used for certificate: priority only. Exact row independence and final primal/dual validation.
    order=sorted(range(v+m),key=lambda i:(-dual[i],abs(sl[i]),i))
    B=[];I=[];pivots=[]
    for idx in order:
        row=list(allrows[idx])
        for j,z in sorted(pivots):
            f=row[j];row=[u-f*w for u,w in zip(row,z)]
        first=next((j for j,x in enumerate(row) if x),None)
        if first is None:continue
        pivots.append((first,[x/row[first] for x in row]));B.append(allrows[idx]);I.append(idx)
        if len(I)==m:break
    if len(B)!=m:return fall
    n=solve(B,[rhs[i] for i in I]);lam=solve(list(zip(*B)),c)
    if n is None or lam is None or any(x<0 for x in lam):return fall
    y=[F(0)]*v
    for idx,z in zip(I,lam):
        if idx<v:y[idx]=z
    return dict(status='certified_optimum',n=n,y=y,expected_cost=dot(c,n)) if certify(P,Q,c,n,y) else fall
def inttable(w):
    den=lcm(*(x.denominator for x in w));z=[int(x*den) for x in w];return z,sum(z)
def draw(z,total,rng):
    v=rng.randrange(total)
    for i,k in enumerate(z):
        v-=k
        if v<0:return i
    raise AssertionError()
def sampler(P,Q,n):
    P,Q,_=canon(P,Q,[1]*len(P));n=tuple(map(F,n))
    if len(n)!=len(P) or any(x<0 for x in n):raise ValueError('invalid expected calls')
    w=[dot(row,n) for row in zip(*P)]
    if any(x<q for x,q in zip(w,Q)):raise ValueError('infeasible measure cover')
    source=inttable(n);ps=[inttable(p) for p in P];accept=[q/x if x else F(0) for q,x in zip(Q,w)]
    def fn(rng):
        calls=[0]*len(P)
        while True:
            j=draw(*source,rng);calls[j]+=1;x=draw(*ps[j],rng);t=accept[x]
            if rng.randrange(t.denominator)<t.numerator:return x,calls
    return fn
