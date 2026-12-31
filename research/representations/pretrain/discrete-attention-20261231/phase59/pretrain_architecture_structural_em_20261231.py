"""Exact structural EM for finite stochastic causal raw sources.
Old posterior adjacent-edge sufficient statistics, deterministic/stochastic
law-preserving state refinements, exact integer ticket M-step and actual wire.
No training data in this generic module.
"""
from fractions import Fraction as F
from decimal import Decimal,Context,ROUND_HALF_EVEN
from functools import lru_cache
from collections import defaultdict,Counter
from itertools import combinations
from math import comb,gcd,lcm
import math,struct
import numpy as np

def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)
@lru_cache(None)
def ln_i(z,prec):
    assert z>0
    if z==1:return F(0),F(0)
    m=Decimal(z).ln(context=Context(prec=prec,rounding=ROUND_HALF_EVEN));a=m.as_tuple()
    u=int(''.join(map(str,a.digits)) or '0')*(-1 if a.sign else 1)
    s=F(10)**a.exponent
    return s*(u-1),s*(u+1)
@lru_cache(None)
def log2_i(r,prec):
    l,u=ln_i(r.numerator,prec);a,b=ln_i(r.denominator,prec);c,d=ln_i(2,prec)
    x=l-b;y=u-a
    return min(x/c,x/d),max(y/c,y/d)
@lru_cache(None)
def factors(x):
    assert x>0;q=Counter();i=2
    while i*i<=x:
        while x%i==0:q[i]+=1;x//=i
        i+=1
    if x>1:q[x]+=1
    return dict(q)

def addterm(out,c,x):
    c=F(c);x=F(x)
    if not c or x==1:return
    if x<=0:raise ValueError('positive posterior on zero candidate')
    # Ticket/route probabilities only: factor small integer numerators/denominators.
    for p,e in factors(x.numerator).items():out[p]+=c*e
    for p,e in factors(x.denominator).items():out[p]-=c*e

def termdiff(a,b):
    c=defaultdict(F,a)
    for p,v in b.items():c[p]-=v
    return {p:v for p,v in c.items() if v}

def interval(t,prec=20):
    lo=hi=F(0)
    for p,c in t.items():
        if c:
            l,u=log2_i(F(p),prec)
            lo+=min(c*l,c*u);hi+=max(c*l,c*u)
    return lo,hi

def sign(t,max_prec=None):
    t={p:F(v) for p,v in t.items() if v}
    if not t:return 0
    prec=16
    while max_prec is None or prec<=max_prec:
        l,u=interval(t,prec)
        if l>0:return 1
        if u<0:return -1
        prec*=2
    return None
@lru_cache(None)
def logticket(k,b):
    K=1<<b;l,u=log2_i(F(k+1,k),b+4)
    return floor(l*K),ceil(u*K)
@lru_cache(None)
def ratiof(k):
    q=Counter(factors(k+1));q.subtract(factors(k));return dict(q)

def cmp_marginal(a,k,b,h):
    if k==h:return (a>b)-(a<b)
    if a==0 or b==0:return (a>b)-(a<b)
    p=48
    while True:
        l,u=logticket(k,p);x,y=logticket(h,p)
        if a*l>b*y:return 1
        if a*u<b*x:return -1
        left=ratiof(k);right=ratiof(h)
        if all(a*left.get(p,0)==b*right.get(p,0) for p in set(left)|set(right)):return 0
        p*=2

def integer_counts(c):
    z=lcm(*(v.denominator for v in map(F,c)))
    a=[int(F(v)*z) for v in c];g=gcd(*a)
    return tuple(v//g for v in a) if g else tuple(a)

@lru_cache(None)
def rowfit_integer(C,D):
    if sum(v>0 for v in C)>D:return None
    q=[int(v>0) for v in C]
    if not any(q):q[0]=D;return tuple(q)
    for _ in range(D-sum(q)):
        j=next(i for i,v in enumerate(C) if v)
        for i,v in enumerate(C):
            if v and cmp_marginal(v,q[i],C[j],q[j])>0:j=i
        q[j]+=1
    return tuple(q)

def rowfit(c,D):return rowfit_integer(integer_counts(c),D)

def comp_bits(D,n):return (comb(D+n-1,n-1)-1).bit_length()
def comp_rank(row,D):
    z=0;n=len(row);assert n and sum(row)==D and all(v>=0 for v in row)
    for i,a in enumerate(row[:-1]):
        k=n-i-1;z+=comb(D+k,k)-comb(D-a+k,k);D-=a
    return z

def comp_unrank(z,D,n):
    assert 0<=z<comb(D+n-1,n-1);out=[]
    for i in range(n-1):
        k=n-i-1;Z=comb(D+k,k);l=0;h=D
        while l<h:
            m=(l+h+1)//2
            if Z-comb(D-m+k,k)<=z:l=m
            else:h=m-1
        out.append(l);z-=Z-comb(D-l+k,k);D-=l
    out.append(D);assert z==0;return tuple(out)

class Model:
    def __init__(self,a,b,pi,T):
        self.a=tuple(a);self.b=int(b);self.D=1<<b;self.pi=tuple(map(int,pi));self.n=len(pi)
        self.K=len(a)+int(len(a)<256);self.map={v:i for i,v in enumerate(a)}
        self.T=tuple(tuple(tuple(map(int,row)) for row in Y) for Y in T)
        assert len(set(a))==len(a) and len(a)<=256 and self.n>0 and len(self.T)==self.K
        assert len(self.pi)==self.n and sum(self.pi)==self.D and min(self.pi)>=0
        assert all(len(Y)==self.n and all(len(row)==self.n and min(row)>=0 for row in Y) for Y in self.T)
        assert all(sum(self.row(s))==self.D for s in range(self.n))
    def row(self,s):return tuple(v for Y in self.T for v in Y[s])
    def ids(self,w):return tuple(self.map.get(x,len(self.a)) for x in w)
    def pack(self):
        n=self.n;D=self.D;w0=comp_bits(D,n);w1=comp_bits(D,self.K*n)
        z=comp_rank(self.pi,D);k=w0
        for s in range(n):z|=comp_rank(self.row(s),D)<<k;k+=w1
        return b'LST1'+struct.pack('<H',len(self.a))+bytes(self.a)+struct.pack('<HB',n,self.b)+z.to_bytes((k+7)//8,'little')
    @classmethod
    def unpack(cls,body):
        assert body[:4]==b'LST1';L,=struct.unpack_from('<H',body,4);a=body[6:6+L];n,b=struct.unpack_from('<HB',body,6+L)
        D=1<<b;K=L+int(L<256);w0=comp_bits(D,n);w1=comp_bits(D,K*n);z=int.from_bytes(body[9+L:],'little');expected=w0+n*w1
        assert len(body)==9+L+(expected+7)//8 and z>>expected==0
        pi=comp_unrank(z&((1<<w0)-1),D,n);z>>=w0
        rows=[]
        for _ in range(n):rows.append(comp_unrank(z&((1<<w1)-1),D,K*n));z>>=w1
        return cls(a,b,pi,[[row[y*n:(y+1)*n] for row in rows] for y in range(K)])
    def law(self,p):
        q=[sum(F(p[s])*self.T[y][s][t] for s in range(self.n) for t in range(self.n))/self.D for y in range(self.K)]
        if len(self.a)<256:v=[q[-1]/(256-len(self.a))]*256
        else:v=[F(0)]*256
        for x,j in self.map.items():v[x]=q[j]
        return v
    def initial(self):return [F(v,self.D) for v in self.pi]
    def observe(self,p,x):
        y=self.map.get(x,len(self.a));r=[sum(p[s]*self.T[y][s][t] for s in range(self.n))/self.D for t in range(self.n)]
        z=sum(r)
        if not z:raise ValueError('impossible raw event')
        return [v/z for v in r],z/(256-len(self.a)) if y==len(self.a) else z

def fwd(model,ys):
    n=model.n;f=[tuple(model.pi)]
    for y in ys:f.append(tuple(sum(f[-1][s]*model.T[y][s][t] for s in range(n)) for t in range(n)))
    return f

def fb(model,ys):
    n=model.n;f=fwd(model,ys);B=[None]*len(f);B[-1]=[1]*n
    for t in range(len(ys)-1,-1,-1):
        A=model.T[ys[t]];B[t]=[sum(A[s][j]*B[t+1][j] for j in range(n)) for s in range(n)]
    Z=sum(f[-1]);assert Z==sum(f[0][s]*B[0][s] for s in range(n))
    if not Z:raise ValueError('old model zero raw probability')
    return f,B,Z

def probability(model,w):
    ys=model.ids(w);Z=sum(fwd(model,ys)[-1]);m=ys.count(len(model.a))
    return F(Z,model.D**(len(w)+1)*(256-len(model.a))**m)

BOS=(-1,-1)
class Stats:
    """Exact adjacent posterior edge cells. For large corpora the equivalent
    rank-one per-visit factorization is a selectable alternative, not materialized
    by this reference. Counts include final target and external empty docs."""
    def __init__(self,model,docs):
        self.model=model;self.docs=sum(docs.values());self.raw_bytes=sum(len(w)*m for w,m in docs.items())
        n=model.n;self.start=[F(0)]*n;self.pairs=[defaultdict(F) for _ in range(n)]
        self.unique_docs=len(docs)
        for w,mult in docs.items():
            ys=model.ids(w);f,b,Z=fb(model,ys)
            local=[defaultdict(int) for _ in range(n)]
            for s in range(n):self.start[s]+=F(mult*f[0][s]*b[0][s],Z)
            for h,y in enumerate(ys):
                A=model.T[y]
                for s in range(n):
                    incoming={BOS:f[0][s]} if h==0 else {(r,ys[h-1]):f[h-1][r]*model.T[ys[h-1]][r][s] for r in range(n) if f[h-1][r]*model.T[ys[h-1]][r][s]}
                    out={(y,t):A[s][t]*b[h+1][t] for t in range(n) if A[s][t]*b[h+1][t]}
                    for k,a in incoming.items():
                        for j,c in out.items():
                            if a*c:local[s][k,j]+=a*c
            for s in range(n):
                for k,v in local[s].items():self.pairs[s][k]+=F(v*mult,Z)
        self.edge=[defaultdict(F) for _ in range(n)]
        for s,P in enumerate(self.pairs):
            for (a,b),v in P.items():self.edge[s][b]+=v
        assert sum(self.start)==self.docs and sum(sum(p.values()) for p in self.edge)==self.raw_bytes
        self.cells=[(s,a,b,v) for s,P in enumerate(self.pairs) for (a,b),v in P.items()]
        self.keys=[set([BOS]) if self.start[s] else set() for s in range(n)]
        for s,P in enumerate(self.edge):
            for y,t in P:self.keys[t].add((s,y))
        self.old_score=defaultdict(F)
        for s,c in enumerate(self.start):
            if c:addterm(self.old_score,c,F(model.pi[s],model.D))
        for s,P in enumerate(self.edge):
            for (y,t),w in P.items():addterm(self.old_score,w,F(model.T[y][s][t],model.D))

def plain_counts(st):
    n=st.model.n;K=st.model.K;return list(st.start),[[st.edge[s].get((y,t),F(0)) for y in range(K) for t in range(n)] for s in range(n)]

class RouteCounts:
    """Fixed old posterior; any simultaneous one-edge signature channels.
    R[(s,a)] = tuple[(new_state,prob)], default old state. Edit union of all
    cells involving changed source/target assignments; self-incidence once."""
    def __init__(self,st,m,route=None,parent=None):
        self.st=st;self.m=m;self.R={} if route is None else dict(route);self.K=st.model.K
        self.parent=tuple(range(st.model.n)) if parent is None else tuple(parent)
        assert len(self.parent)==m and self.parent[:st.model.n]==tuple(range(st.model.n)) and all(0<=p<st.model.n for p in self.parent)
        for (s,a),v in self.R.items():self.check_route(s,v)
        self.pi=[F(0)]*m;self.rows=[[F(0)]*(self.K*m) for _ in range(m)]
        self.index=defaultdict(set);self.uses=0
        for i,(s,a,(y,t),v) in enumerate(st.cells):
            self.index[s,a].add(i);self.index[t,(s,y)].add(i)
            self.put(i,1)
        for s,v in enumerate(st.start):
            for j,p in self.route(s,BOS):self.pi[j]+=v*p
    def check_route(self,s,new):
        assert sum(q for j,q in new)==1 and len({j for j,q in new})==len(new) and all(0<=j<self.m and self.parent[j]==s and q>=0 for j,q in new)
    def route(self,s,a):return self.R.get((s,a),((s,F(1)),))
    def put(self,i,sign):
        s,a,(y,t),v=self.st.cells[i];v*=sign
        for r,p in self.route(s,a):
            for j,q in self.route(t,(s,y)):
                if p*q:self.rows[r][y*self.m+j]+=v*p*q
        self.uses+=1
    def edit(self,edits):
        affected=set().union(*(self.index[k] for k in edits)) if edits else set()
        for i in affected:self.put(i,-1)
        for (s,a),new in edits.items():
            if a==BOS:
                for j,p in self.route(s,a):self.pi[j]-=self.st.start[s]*p
            self.check_route(s,new)
            self.R[s,a]=tuple(new)
            if a==BOS:
                for j,p in self.route(s,a):self.pi[j]+=self.st.start[s]*p
        for i in affected:self.put(i,1)
        return len(affected)
    def ref_score(self):
        v=defaultdict(F,self.st.old_score)
        for s,w in enumerate(self.st.start):
            for j,p in self.route(s,BOS):
                if p and w:addterm(v,w*p,p)
        for s,row in enumerate(self.st.edge):
            for (y,t),w in row.items():
                for j,p in self.route(t,(s,y)):
                    if p:addterm(v,w*p,p)
        return v
    def validate(self):
        assert min(self.pi)>=0 and all(min(r)>=0 for r in self.rows)
        assert sum(self.pi)==self.st.docs and sum(map(sum,self.rows))==self.st.raw_bytes

def candidate_from_counts(a,b,counts):
    pi,rows=counts;n=len(pi);D=1<<b;K=len(a)+int(len(a)<256)
    p=rowfit(pi,D);Q=[rowfit(r,D) for r in rows]
    if p is None or any(r is None for r in Q):return None
    return Model(a,b,p,[[r[y*n:(y+1)*n] for r in Q] for y in range(K)])

def complete_score(model,counts):
    pi,rows=counts;S=defaultdict(F);D=model.D
    try:
        for c,q in zip(pi,model.pi):
            if c:addterm(S,c,F(q,D))
        for s,row in enumerate(rows):
            for c,q in zip(row,model.row(s)):
                if c:addterm(S,c,F(q,D))
    except ValueError:return None
    return S

def paid_terms(st,model,counts,reference):
    S=complete_score(model,counts)
    if S is None:return None
    t=defaultdict(F,termdiff(S,reference));t[2]-=8*(len(model.pack())-len(st.model.pack()));return dict(t)

def best_precision(st,counts,reference,widths,collect=None):
    best=None
    for b in widths:
        model=candidate_from_counts(st.model.a,b,counts)
        if model is None:continue
        t=paid_terms(st,model,counts,reference)
        if collect is not None:collect(model,t)
        if best is None or sign(termdiff(t,best[1]))>0:
            best=model,t
    return best

def ordinary(st,widths):
    return best_precision(st,plain_counts(st),st.old_score,widths)

def full_score(model,docs,prec=24):
    l=u=F(0)
    for w,m in docs.items():
        z=probability(model,w)
        if not z:return None
        a,b=log2_i(z,prec);l+=m*a;u+=m*b
    cost=8*len(model.pack());return l-cost,u-cost

def exact_paid_delta(old,new,docs,max_product_bits=None):
    """Exact raw full-replay fallback by product of rational probabilities.
    Returns exact ratio if actual multiplication fits declared bit budget.
    A failed resource check is unresolved, not a rejection.
    """
    r=F(2)**(8*(len(old.pack())-len(new.pack())))
    for w,m in docs.items():
        q=probability(new,w)/probability(old,w)
        if not q:return F(0)
        if max_product_bits is not None and (max(q.numerator.bit_length(),q.denominator.bit_length())*m+max(r.numerator.bit_length(),r.denominator.bit_length())>max_product_bits):return None
        r*=q**m
    return r

def split_search(st,widths,max_routes,collect=None):
    """One new clone; all admissible incoming binary route assignments if
    finite menu fits. Hard routes and soft one-ticket margins from old D.
    All widths exact ticket M-step; exact paid lower-bound ranking. No claim
    outside declared signature/route/width menu.
    """
    n=st.model.n;D=st.model.D;epss=(F(0),F(1,D)) if D>2 else (F(0),)
    menus=[]
    for s in range(n):
        keys=sorted(st.keys[s])
        if not keys:continue
        for eps in epss:menus.append((s,keys,eps,1<<max(0,len(keys)-1)))
    need=sum(v[3] for v in menus)
    if need>max_routes:return {'status':'unresolved','routes_needed':need}
    best=None;scored=0;scored_widths=0;cells=0;direct_cells=0;ref_route=None
    for s,keys,eps,N in menus:
        def law(bit):
            p=(1-eps) if bit else eps
            return tuple((j,w) for j,w in ((s,1-p),(n,p)) if w)
        R={(s,a):law(0) for a in keys};C=RouteCounts(st,n+1,R,tuple(range(n))+(s,))
        ref=C.ref_score();old=0
        for i in range(N):
            gray=i^(i>>1)
            if i:
                pos=((gray^old)&-(gray^old)).bit_length()-1;key=keys[pos+1]
                C.edit({(s,key):law((gray>>pos)&1)})
            old=gray
            # Hard all-same split is unused state; not a birth.
            if not eps and not gray:continue
            # With constant epsilon and binary complement, entropy is unchanged.
            C.validate();res=best_precision(st,(C.pi,C.rows),ref,widths,collect);direct_cells+=len(st.cells)
            if res is None:continue
            model,t=res;scored+=1
            if best is None or sign(termdiff(t,best[1]))>0:
                best=model,t
                ref_route={'state':s,'eps':str(eps),'keys':keys,'gray':gray}
        cells+=C.uses
    return {'status':'exact_menu' if best else 'no_supported_candidate','best':best,'route':ref_route,'routes_needed':need,'scored':scored,'incremental_cell_calls':cells,'direct_cell_calls':direct_cells}

def refined_model(C):
    """Exact law-preserving dyadic lift, useful for verification and a
    general full forward/backward fallback when route history is deeper."""
    old=C.st.model;D=old.D;L=lcm(*(p.denominator for v in C.R.values() for j,p in v))
    if L&(L-1):raise ValueError('reference split not dyadic')
    m=C.m;pi=[0]*m;T=[[[0]*m for _ in range(m)] for _ in range(old.K)]
    for s in range(old.n):
        for j,p in C.route(s,BOS):pi[j]+=int(old.pi[s]*L*p)
    for i,s in enumerate(C.parent):
        for y in range(old.K):
            for t in range(old.n):
                for j,p in C.route(t,(s,y)):T[y][i][j]+=int(old.T[y][s][t]*L*p)
    return Model(old.a,old.b+L.bit_length()-1,pi,T)

def merge_counts(st,g):
    """Exact merge variational certificate via normalized comparison within
    each old target fiber; no clone reference required."""
    n=st.model.n;K=st.model.K;D=st.model.D;m=max(g)+1
    assert sorted(set(g))==list(range(m)) and len(g)==n
    pi=[F(0)]*m;rows=[[F(0)]*(K*m) for _ in range(m)]
    z=[sum(st.model.pi[s] for s in range(n) if g[s]==i) for i in range(m)]
    ref=defaultdict(F)
    for s,c in enumerate(st.start):
        if c:
            pi[g[s]]+=c;addterm(ref,c,F(z[g[s]],D))
    for s,P in enumerate(st.edge):
        for (y,t),w in P.items():
            j=g[t];rows[g[s]][y*m+j]+=w
            mass=sum(st.model.T[y][s][v] for v in range(n) if g[v]==j)
            addterm(ref,w,F(mass,D))
    assert sum(pi)==st.docs and sum(map(sum,rows))==st.raw_bytes
    return (pi,rows),ref

def continuous_complete(counts,prec=30):
    """Exact interval of unrestricted row ML complete-data score in bits."""
    lo=hi=F(0)
    pi,rows=counts
    for row in [pi]+list(rows):
        n=sum(row)
        for c in row:
            if c:
                l,u=log2_i(c/n,prec);lo+=c*l;hi+=c*u
    return lo,hi

def route_information(C,prec=30):
    """Unrestricted architecture-only split gain sum N_s I(route;outedge)."""
    lo=hi=F(0)
    for s,pair in enumerate(C.st.pairs):
        J=defaultdict(F);I=defaultdict(F);B=defaultdict(F);N=F(0)
        for (a,b),w in pair.items():
            for i,r in C.route(s,a):
                z=w*r
                if z:J[i,b]+=z;I[i]+=z;B[b]+=z;N+=z
        for (i,b),z in J.items():
            l,u=log2_i(z*N/(I[i]*B[b]),prec);lo+=z*l;hi+=z*u
    return lo,hi

