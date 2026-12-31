"""Exact affine parameter cells of a deployed low-bit posterior trace.
Causal raw provider factors assumed fixed routes, one common positive denominator
per event. Cells certify identical actual rounding *trace*, sufficient but
not necessary for identical final ticket states. No corpus.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from itertools import combinations
from math import prod
from random import Random

def af(c=0,s=0):return F(c),F(s)
def at(a,t):return a[0]+a[1]*F(t)
def add(a,b):return a[0]+b[0],a[1]+b[1]
def sc(a,k):return a[0]*k,a[1]*k
def sub(a,b):return add(a,sc(b,-1))
def asum(V):
    z=af()
    for a in V:z=add(z,a)
    return z

@dataclass(frozen=True)
class Interval:
    lo:F
    hi:F
    left:bool=True   # inclusive
    right:bool=True
    def contains(self,x):
        return (x>self.lo or self.left and x==self.lo) and (x<self.hi or self.right and x==self.hi)
    def cut(self,a,strict=False):
        # a(theta) >= 0, or >0
        c,s=a
        if not s:return self if (c>0 if strict else c>=0) else None
        x=-c/s
        lo,hi,L,R=self.lo,self.hi,self.left,self.right
        if s>0:
            if x>lo:lo,L=x,not strict
            elif x==lo:L=L and not strict
        else:
            if x<hi:hi,R=x,not strict
            elif x==hi:R=R and not strict
        if lo>hi or lo==hi and not (L and R):return None
        return Interval(lo,hi,L,R)

def ceil(x):return -((-x.numerator)//x.denominator)

def projection(A,D,mode='ratio'):
    A=tuple(map(F,A));S=sum(A);J=[i for i,a in enumerate(A) if a]
    assert all(x>=0 for x in A) and S>0 and D>=len(J)
    assert mode in ('ratio','additive')
    M=D-len(J)+1;z=[ceil(M*a/S) for a in A];start=tuple(z);seq=[]
    while sum(z)<D:
        j=min(J,key=lambda i:(F(z[i])/A[i] if mode=='ratio' else F(z[i],D)-A[i]/S,i))
        z[j]+=1;seq.append(j)
    assert all(F(x,D)>=F(M,D)*a/S for x,a in zip(z,A))
    return tuple(z),(start,tuple(seq))

def cell(A,theta,D,domain,mode='ratio'):
    # A are affine unnormalized weights after fixed incoming tickets,
    # positive common denominator cancelled. Keep support and trace exact.
    A=tuple(A);S=asum(A);value=tuple(at(a,theta) for a in A)
    out,trace=projection(value,D,mode);z=list(trace[0]);J=[i for i,a in enumerate(value) if a]
    M=D-len(J)+1;cuts=[]
    for i,a in enumerate(A):
        if i not in J:
            cuts.extend(((a,False),(sc(a,-1),False)));continue
        cuts.append((a,True))
        cuts.append((sub(sc(a,M),sc(S,z[i]-1)),True))
        cuts.append((sub(sc(S,z[i]),sc(a,M)),False))
    for j in trace[1]:
        for i in J:
            if i==j:continue
            # chosen j <= i, strict if i earlier in deterministic tie order
            a=sub(sc(A[j],z[i]),sc(A[i],z[j])) if mode=='ratio' else add(sc(S,z[i]-z[j]),sc(sub(A[j],A[i]),D))
            cuts.append((a,i<j))
        z[j]+=1
    assert tuple(z)==out
    I=domain
    for a,s in cuts:
        I=I.cut(a,s)
        assert I is not None and I.contains(theta)
    return I,out,trace,tuple(cuts)

def trace_cell(rows,prior,D,theta,domain,mode='ratio'):
    # rows=(observed causal q, vector of affine observed provider weights
    # numerators, common affine denominator); independent persistent row.
    W={};cuts=[];F0=[];states=[];traces=[];I=domain
    for q,N,den in rows:
        # For supplied valid proper law domain this is already true; retain
        # explicit observed scalar-domain checks, not a proof full law.
        I=I.cut(den,True)
        for n in N:
            I=I.cut(n);I=I.cut(sub(den,n))
            assert I is not None and I.contains(theta)
        m=W.get(q,prior);states.append(m)
        A=tuple(sc(a,w)for a,w in zip(N,m));S=asum(A)
        I,z,tr,C=cell(A,theta,D,I,mode);W[q]=z
        traces.append(tr);F0.append((S,sc(den,D)));cuts.extend(C)
    return I,tuple(states),tuple(traces),tuple(F0),tuple(cuts)

def replay(rows,prior,D,theta,mode):
    W={};states=[];traces=[];P=F(1)
    for q,N,den in rows:
        m=W.get(q,prior);states.append(m)
        a=tuple(w*at(n,theta)for n,w in zip(N,m));d=at(den,theta)
        assert d>0 and all(0<=at(n,theta)<=d for n in N) and sum(a)>0
        P*=sum(a)/(D*d)
        W[q],tr=projection(a,D,mode);traces.append(tr)
    return tuple(states),tuple(traces),P

def endpoint_ratio(n,d,x):
    a,b=at(n,x),at(d,x)
    if b:
        assert b>0 and 0<=a<=b
        return a/b
    # A legal open endpoint can have common affine 0/0; limiting ratio.
    # Positive-proper interior rules out a nonzero numerator in this case.
    if a or not d[1]:raise ValueError('cannot bound affine endpoint')
    z=n[1]/d[1];assert 0<=z<=1
    return z

def factor_box(F0,I):
    # Exact per-factor extrema on interval closure (sup/inf if open).
    L=U=F(1)
    for (a,d),n in Counter(F0).items():
        x=endpoint_ratio(a,d,I.lo);y=endpoint_ratio(a,d,I.hi)
        L*=min(x,y)**n;U*=max(x,y)**n
    return L,U

def exact_score(F0,theta,bits=0):
    # Large-instance caller can substitute exact signed power-product
    # comparison. Here reference full exact rational objective.
    assert isinstance(bits,int) and bits>=0
    P=F(1,1<<bits)
    for (a,d),n in Counter(F0).items():
        x,y=at(a,theta),at(d,theta)
        assert 0<x<=y
        P*=(x/y)**n
    return P

def optimize_menu(rows,prior,D,candidates,domain,mode='ratio',initial=None,max_cells=None):
    """Exact finite menu; one complete actual replay per visited trace cell.
    Inside reuse actual score factors (never incumbent probabilities).
    Outside or support change: compile its own cell by full replay.
    Optional logical cell cap leaves proper code-only unseen upper.
    """
    rows=tuple(rows);C={}
    for t,b in candidates:
        t=F(t);assert domain.contains(t) and isinstance(b,int) and b>=0
        C[t]=min(b,C.get(t,b))
    pending=set(C);best=None;arg=None;cells=evals=pruned=covered=0
    while pending and (max_cells is None or cells<max_cells):
        seed=F(initial) if initial is not None and F(initial) in pending else min(pending)
        I,S,T,P,cuts=trace_cell(rows,prior,D,seed,domain,mode);cells+=1
        G=sorted(t for t in pending if I.contains(t));assert seed in G
        z=exact_score(P,seed,C[seed]);evals+=1
        if best is None or z>best:best,arg=z,seed
        # Actual grid endpoints, even if some code labels infeasible interior;
        # independent-factor per-row supremum times best actual code upper.
        lo,hi=factor_box(P,Interval(G[0],G[-1]));u=hi/F(1<<min(C[t] for t in G))
        assert u>=z
        if u<=best:pruned+=len(G)-1
        else:
            for t in G:
                if t==seed:continue
                z=exact_score(P,t,C[t]);evals+=1
                if z>best:best,arg=z,t
        for t in G:pending.remove(t)
        covered+=len(G)
    unseen=max((F(1,1<<C[t]) for t in pending),default=F(0))
    U=max(unseen,best or F(0))
    return dict(best=best,parameter=arg,upper=U,complete=not pending or best is not None and U==best,
                cells=cells,exact_score_evals=evals,bound_pruned=pruned,covered=covered,unknown=len(pending))

def selftest():
    rng=Random(67);checks=paths=equal_state_different_trace=boxes=menus=unknown=0
    dom=Interval(F(0),F(12))
    # Positive affine mass grids, arbitrary slopes with positive endpoints.
    for _ in range(180):
        k=rng.randrange(2,7);D=k+rng.randrange(1,14)
        A=[]
        for j in range(k):
            a=rng.randrange(0,15);b=rng.randrange(0,15)
            if not a and not b:b=1
            A.append(af(a,F(b-a,12)))
        # Ensure nonzero total and D admissible all grid; baseline not all0.
        if not sum(at(a,0)for a in A) or not sum(at(a,12)for a in A):continue
        theta=F(rng.randrange(13))
        for mode in ('ratio','additive'):
            I,z,tr,C=cell(A,theta,D,dom,mode)
            for t in range(13):
                v,T=projection([at(a,t)for a in A],D,mode)
                assert I.contains(t)==(tr==T)
                if v==z and tr!=T:equal_state_different_trace+=1
                checks+=1
    for _ in range(60):
        k=rng.randrange(2,6);D=k+rng.randrange(1,12);prior=(D-k+1,)+(1,)*(k-1)
        rows=[]
        for j in range(10):
            d0=rng.randrange(10,30);d1=rng.randrange(10,30);den=af(d0,F(d1-d0,12))
            N=[]
            for i in range(k):
                a=rng.randrange(1,d0+1);b=rng.randrange(1,d1+1);N.append(af(a,F(b-a,12)))
            rows.append((rng.randrange(3),tuple(N),den))
        theta=F(rng.randrange(13))
        for mode in ('ratio','additive'):
            I,S,T,P,C=trace_cell(rows,prior,D,theta,dom,mode)
            for t in range(13):
                s,tr,p=replay(rows,prior,D,t,mode)
                assert I.contains(t)==(S==s and T==tr)
                if I.contains(t):
                    assert prod(at(a,t)/at(d,t) for a,d in P)==p
                paths+=1
            lo,hi=factor_box(P,I)
            for t in range(13):
                if I.contains(t):assert lo<=exact_score(P,t)<=hi;boxes+=1
            menu=[(F(t),rng.randrange(0,9)) for t in range(13)]
            r=optimize_menu(rows,prior,D,menu,dom,mode,theta)
            true=max(replay(rows,prior,D,t,mode)[2]/(1<<b) for t,b in menu)
            assert r['complete'] and r['best']==r['upper']==true;menus+=1
            u=optimize_menu(rows,prior,D,menu,dom,mode,theta,1)
            assert u['best']<=true<=u['upper'];unknown+=int(u['unknown']>0)
    # Support change at an endpoint is excluded unless trace really matches.
    R=((0,(af(0,1),af(1,-1)),af(1)),)
    I,*_=trace_cell(R,(2,6),8,F(0),Interval(F(0),F(1)))
    assert I.lo==I.hi==0 and I.contains(0) and not I.contains(F(1,100))
    F0=((af(0,F(1,2)),af(0,1)),)
    assert factor_box(F0,Interval(F(0),F(1),False,True))==(F(1,2),F(1,2))
    return dict(local_trace_cells=checks,trajectory_cells=paths,same_final_different_trace=equal_state_different_trace,interval_factor_bounds=boxes,exact_menu_optima=menus,honest_capped_unknown=unknown,status='PASS')
if __name__=='__main__':
    import json
    print(json.dumps(selftest()))
