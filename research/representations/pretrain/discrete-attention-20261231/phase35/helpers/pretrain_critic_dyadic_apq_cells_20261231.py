"""Exact final-ticket dyadic cells and per-observed-state exponent search.
APQ1 ratio apportionment. Finite wire domain or symbolic asymptotic tails.
No corpus. Common affine numerator/positive denominator observed-law contract.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import Counter,defaultdict
from math import prod
from itertools import product
from random import Random
import heapq
try:
    from pretrain_critic_rounded_training_cells_20261231 import af,at,add,sub,sc,asum,projection,exact_score,endpoint_ratio,replay
except ImportError:
    pass

def pow2(e):return F(1<<e) if e>=0 else F(1,1<<(-e))

def floor_log2(x):
    x=F(x);assert x>0
    n,d=x.numerator,x.denominator;k=n.bit_length()-d.bit_length()
    a,b=(n,d<<k) if k>=0 else (n<<(-k),d)
    return k-1 if a<b else k

def is_pow2(x):
    x=F(x);n,d=x.numerator,x.denominator
    return n>0 and n&(n-1)==0 and d&(d-1)==0

@dataclass(frozen=True)
class EInterval:
    lo:object=None # None = -infinity
    hi:object=None # None = +infinity
    def contains(self,e):return (self.lo is None or self.lo<=e) and (self.hi is None or e<=self.hi)
    def intersect(self,B):
        lo=B.lo if self.lo is None else self.lo if B.lo is None else max(self.lo,B.lo)
        hi=B.hi if self.hi is None else self.hi if B.hi is None else min(self.hi,B.hi)
        return None if lo is not None and hi is not None and lo>hi else EInterval(lo,hi)
    def cut(self,A,strict=False):
        # A(2**e)>=0 or >0, no materialization of large e
        c,s=A
        if not s:return self if (c>0 if strict else c>=0) else None
        x=-c/s
        if s>0:
            if x<=0:return self
            k=floor_log2(x)+(1 if strict or not is_pow2(x) else 0)
            return self.intersect(EInterval(k,None))
        if x<=0:return None
        k=floor_log2(x)-(1 if strict and is_pow2(x) else 0)
        return self.intersect(EInterval(None,k))

def adams(A,D):
    A=tuple(map(F,A));J=[i for i,a in enumerate(A) if a];z=[int(a>0) for a in A]
    assert all(a>=0 for a in A) and J and D>=len(J)
    while sum(z)<D:
        j=min(J,key=lambda i:(F(z[i])/A[i],i));z[j]+=1
    return tuple(z)

def tail_sign(A,side):
    c,s=A;v=(c,s) if side=='small' else (s,c)
    for a in v:
        if a:return (a>0)-(a<0)
    return 0

def tail_adams(A,D,side):
    sg=[tail_sign(a,side) for a in A];assert min(sg)>=0
    J=[i for i,s in enumerate(sg) if s];z=[int(s>0) for s in sg]
    assert J and D>=len(J) and side in ('small','large')
    while sum(z)<D:
        b=J[0]
        for j in J[1:]:
            # priority A_j/z_j > A_b/z_b, ties retain earlier
            if tail_sign(sub(sc(A[j],z[b]),sc(A[b],z[j])),side)>0:b=j
        z[b]+=1
    return tuple(z)

def tail_project(A,D,side):
    # Fast actual ceil + spare rule at an infinitesimal/asymptotic anchor.
    S=asum(A);sg=[tail_sign(a,side) for a in A];assert min(sg)>=0
    J=[i for i,x in enumerate(sg) if x];assert J and D>=len(J)
    M=D-len(J)+1
    order=(0,1) if side=='small' else (1,0)
    k=next(k for k in order if S[k]);z=[0]*len(A)
    for i in J:
        x=M*A[i][k]/S[k];a=-((-x.numerator)//x.denominator)
        if x.denominator==1 and tail_sign(sub(sc(A[i],M),sc(S,a)),side)>0:a+=1
        assert a>0;z[i]=a
    assert sum(z)<=D
    while sum(z)<D:
        b=J[0]
        for j in J[1:]:
            if tail_sign(sub(sc(A[j],z[b]),sc(A[b],z[j])),side)>0:b=j
        z[b]+=1
    return tuple(z)

def final_cuts(A,z):
    # All selected priorities before all next unselected, incl deterministic tie.
    # Exact iff of final vector under ratio apportionment (not additive).
    J=[i for i,w in enumerate(z) if w];C=[]
    for i,a in enumerate(A):
        if i in J:C.append((a,True))
        else:C.extend(((a,False),(sc(a,-1),False)))
    for i in J:
        if z[i]<=1:continue
        for j in J:
            if j==i:continue
            C.append((sub(sc(A[i],z[j]),sc(A[j],z[i]-1)),j<i))
    return tuple(C)

def final_cell(A,z,I):
    for a,s in final_cuts(A,z):
        I=I.cut(a,s)
        if I is None:break
    return I

def compile_row(rows,prior,D,domain,seed=None,side=None):
    # One observed persistent state q, no q interleaving needed. Each
    # event (N_i affine observed numerators, common affine denominator).
    assert (seed is None)!=(side is None)
    I=domain if side is None else EInterval()
    m=prior;P=[];W=[]
    theta=pow2(seed) if seed is not None else None
    for N,d in rows:
        C=[(d,True)]+[(a,False) for a in N]+[(sub(d,a),False) for a in N]
        if side is not None and any(tail_sign(a,side)<0 or s and tail_sign(a,side)==0 for a,s in C):
            return None
        A=tuple(sc(a,w) for a,w in zip(N,m));W.append(m)
        if side is None:z=projection([at(a,theta) for a in A],D,'ratio')[0]
        else:z=tail_project(A,D,side)
        for a,s in C:
            I=I.cut(a,s)
            if I is None:return None
        I=final_cell(A,z,I)
        if I is None:return None
        if seed is not None:assert I.contains(seed)
        P.append((asum(A),sc(d,D)));m=z
    # Symbolic tail interval remains unbounded at proper side; clip to wire.
    if side=='small':assert I.lo is None
    if side=='large':assert I.hi is None
    tail=I;I=I.intersect(domain)
    if I is None:return None
    return I,tuple(P),tuple(W),m,tail

def extrema_ratio(a,d,E):
    assert E.lo is not None and E.hi is not None
    x=endpoint_ratio(a,d,pow2(E.lo));y=endpoint_ratio(a,d,pow2(E.hi))
    return min(x,y),max(x,y)

def factors_upper(P,E):
    return prod((extrema_ratio(a,d,E)[1]**k for (a,d),k in Counter(P).items()),start=F(1))

def state_free_upper(rows,prior,D,E):
    # Universal upper for ANY ticket state on admissible domain. All positive
    # factors+prior implies support remains all experts, each ticket>=1.
    T=F(1);positive=all(prior)
    for k,(N,d) in enumerate(rows):
        if k==0:
            T*=extrema_ratio(asum(sc(a,w)for a,w in zip(N,prior)),sc(d,D),E)[1]
        else:
            U=[extrema_ratio(a,d,E)[1] for a in N]
            T*=(sum(U)+(D-len(U))*max(U))/D if positive else max(U)
        if any(extrema_ratio(a,d,E)[0]==0 for a in N):positive=False
    return T

def share_upper(rows,prior,D,E):
    """Exact optimistic continuous refresh (clairvoyant per event).
    Every rounded posterior satisfies q'=lam*u+(1-lam)*r, r simplex.
    Parameter range: independent p_i maxima safe.
    """
    J=len(prior);assert J<=D
    lam=F(D-J+1,D);V=[F(1)]*J
    for N,d in reversed(rows):
        z=max(V);V=[extrema_ratio(a,d,E)[1]*(lam*v+(1-lam)*z) for a,v in zip(N,V)]
    return sum(F(w,D)*v for w,v in zip(prior,V))

def bayes_lower(rows,prior,D,E):
    """Uniform lower, not actual candidate score. Shared fixed latent
    expert exact mixture dominated by rounded consumer pathwise."""
    J=len(prior);lam=F(D-J+1,D);A=[F(1)]*J
    for N,d in rows:
        A=[v*extrema_ratio(a,d,E)[0] for a,v in zip(N,A)]
    return lam**max(0,len(rows)-1)*sum(F(w,D)*v for w,v in zip(prior,A))

class RowCache:
    def __init__(self,rows,prior,D,domain,tails=True,share=True):
        self.rows=tuple(rows);self.prior=prior;self.D=D;self.dom=domain;self.share=share;self.cells=[];self.compile_count=0;self.compile_events=0;self.scores={};self.bounds=0
        if tails:
            for side in ('small','large'):
                C=compile_row(self.rows,prior,D,domain,side=side)
                self.compile_count+=1;self.compile_events+=len(self.rows)
                if C is not None:self.put(C)
    def put(self,C):
        I=C[0]
        for c in self.cells:
            J=c[0]
            if I.intersect(J) is not None:
                # Exact final-state trajectories are unique; their maximal
                # domain cells coincide if they intersect.
                assert I==J and C[1:4]==c[1:4]
                return
        self.cells.append(C);self.cells.sort(key=lambda c:c[0].lo)
    def get(self,e):
        for c in self.cells:
            if c[0].contains(e):return c
        c=compile_row(self.rows,self.prior,self.D,self.dom,seed=e)
        assert c is not None;self.compile_count+=1;self.compile_events+=len(self.rows);self.put(c);return c
    def score(self,e):
        if e not in self.scores:self.scores[e]=exact_score(self.get(e)[1],pow2(e))
        return self.scores[e]
    def unknown_upper(self,E):
        z=state_free_upper(self.rows,self.prior,self.D,E)
        return min(z,share_upper(self.rows,self.prior,self.D,E)) if self.share else z
    def upper(self,E):
        self.bounds+=1
        # Partition requested exponent span by already certified local cells;
        # unknown intervals get state-free optimistic bound.
        l=E.lo;U=F(0)
        for c in self.cells:
            J=c[0].intersect(E)
            if J is None:continue
            if l<J.lo:U=max(U,self.unknown_upper(EInterval(l,J.lo-1)))
            U=max(U,factors_upper(c[1],J));l=J.hi+1
        if l<=E.hi:U=max(U,self.unknown_upper(EInterval(l,E.hi)))
        return U

def search(rows,prior,D,candidates,domain,initial=None,tails=True,node_cap=None,share=True):
    """Finite real code menu, per-q independent final-state cell caches.
    Global branch upper relaxes shared exponent across q. Honest cap.
    """
    G=defaultdict(list)
    for q,N,d in rows:G[q].append((N,d))
    C={}
    for e,b in candidates:
        assert isinstance(e,int) and domain.contains(e) and isinstance(b,int) and b>=0
        C[e]=min(b,C.get(e,b))
    if not C:return dict(best=None,upper=None,complete=True)
    R=[RowCache(v,prior,D,domain,tails,share) for v in G.values()]
    def score(e):return prod((r.score(e) for r in R),start=F(1))/ (1<<C[e])
    def upper(E):
        a,b=E[0],E[-1];I=EInterval(a,b)
        return prod((r.upper(I) for r in R),start=F(1))/(1<<min(C[e] for e in E))
    e=initial if initial in C else min(C);best=score(e);arg=e;Q=[];serial=0;visited=1;pruned=0
    def add(E):
        nonlocal serial,pruned
        if not E:return
        u=upper(E)
        if u<=best:pruned+=len(E);return
        serial+=1;heapq.heappush(Q,(-u,serial,E))
    E=sorted(C);add([x for x in E if x<e]);add([x for x in E if x>e])
    while Q and (node_cap is None or visited<node_cap):
        u,_,E=heapq.heappop(Q);u=-u
        if u<=best:pruned+=len(E);continue
        k=len(E)//2;e=E[k];v=score(e);visited+=1;assert v<=u
        if v>best:best,arg=v,e
        add(E[:k]);add(E[k+1:])
    U=max([best]+[-x[0] for x in Q]);return dict(best=best,parameter=arg,upper=U,complete=U==best,
        evaluated=visited,pruned=pruned,unknown=sum(len(x[2]) for x in Q),local_cells=sum(len(r.cells) for r in R),
        compile_events=sum(r.compile_events for r in R),local_bound_calls=sum(r.bounds for r in R))

def selftest():
    rng=Random(20261231);N=ad=fc=ta=opt=box=tighter=refresh=0
    for _ in range(200):
        x=F(rng.randrange(1,500),rng.randrange(1,500));c=F(rng.randrange(-10,11))*x;s=F(rng.choice((-10,-1,1,10)))
        I=EInterval(-10,10)
        for strict in (False,True):
            J=I.cut((c,s),strict)
            for e in range(-10,11):
                v=c+s*pow2(e);assert (J is not None and J.contains(e))==(v>0 if strict else v>=0);N+=1
    for _ in range(400):
        k=rng.randrange(2,7);D=k+rng.randrange(15);A=tuple(af(rng.randrange(1,20),rng.randrange(0,9)) for j in range(k))
        e0=rng.randrange(-6,7);z=projection([at(a,pow2(e0)) for a in A],D,'ratio')[0]
        assert z==adams([at(a,pow2(e0)) for a in A],D);ad+=1
        for side in ('small','large'):assert tail_project(A,D,side)==tail_adams(A,D,side)
        I=final_cell(A,z,EInterval(-6,6))
        for e in range(-6,7):
            v=projection([at(a,pow2(e)) for a in A],D,'ratio')[0];assert v==adams([at(a,pow2(e)) for a in A],D);ad+=1
            assert I.contains(e)==(z==v);fc+=1
    for _ in range(48):
        k=rng.randrange(2,5);D=k+rng.randrange(7);prior=(D-k+1,)+(1,)*(k-1);R=[]
        for t in range(7):
            d0,d1=rng.randrange(1,10),rng.randrange(1,10);d=af(d0,d1)
            N0=tuple(af(rng.randrange(0,d0+1),rng.randrange(0,d1+1)) for j in range(k))
            N0=tuple(x if any(x) else af(1,0) for x in N0)
            R.append((rng.randrange(2),N0,d))
        G=defaultdict(list)
        for q,n,d in R:G[q].append((n,d))
        E0=EInterval(-5,5)
        for rows in G.values():
            for side,e in [('small',-80),('large',80)]:
                E=EInterval(-100,100);c=compile_row(rows,prior,D,E,side=side)
                assert c is not None and c[0].contains(e)
                S=compile_row(rows,prior,D,E,seed=e)
                assert c[:4]==S[:4];ta+=1
            u=state_free_upper(rows,prior,D,E0);v=share_upper(rows,prior,D,E0);L=bayes_lower(rows,prior,D,E0);tighter+=int(v<u)
            for e in range(-5,6):
                r=replay([(0,n,d)for n,d in rows],prior,D,pow2(e),'ratio')[2]
                assert L<=r<=min(u,v);box+=1
        menu=[(e,rng.randrange(0,6)) for e in range(-5,6)]
        r=search(R,prior,D,menu,E0,initial=0,tails=True)
        true=max(replay(R,prior,D,pow2(e),'ratio')[2]/(1<<b) for e,b in menu)
        assert r['complete'] and r['best']==true;opt+=1
        q=search(R,prior,D,menu,E0,initial=0,tails=False,node_cap=1)
        assert q['best']<=true<=q['upper']
    # Exact optimistic refresh DP against brute all share vertices.
    for _ in range(80):
        k=rng.randrange(2,5);D=k+rng.randrange(1,8);prior=(D-k+1,)+(1,)*(k-1)
        P=[[F(rng.randrange(1,9),8) for j in range(k)] for t in range(4)]
        R=[(tuple(af(x) for x in p),af(1)) for p in P]
        lam=F(D-k+1,D);best=F(0)
        for picks in product(range(k),repeat=3):
            A=[F(w,D) for w in prior]
            for t,p in enumerate(P):
                A=[x*y for x,y in zip(A,p)];S=sum(A)
                if t<3:A=[lam*x for x in A];A[picks[t]]+=(1-lam)*S
            best=max(best,sum(A));refresh+=1
        assert share_upper(R,prior,D,EInterval(0,0))==best
    # Trace at alpha=1,D3 has singleton initial ceil tie, while actual
    # final vector continues for alpha>=1 under deterministic Adams.
    A=(af(0,1),af(1,0));z=projection([F(1),F(1)],3,'ratio')[0]
    assert final_cell(A,z,EInterval(-10,10))==EInterval(0,10)
    assert floor_log2(pow2(32767))==32767 and floor_log2(pow2(-32768))==-32768
    return dict(exponent_cuts=N,adams_agreement=ad,final_cell_iff=fc,tail_cells=ta,state_free_bounds=box,share_tighter_local_ranges=tighter,exhaustive_refresh_paths=refresh,exact_global_optima=opt,status='PASS')
if __name__=='__main__':
    import json
    print(json.dumps(selftest()))
