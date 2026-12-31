"""Exact finite ticket mixture global bounds with row-wise normalization.
Inputs are rational observed source probabilities, positive rational gate weights,
integer multiplicities, actual variable wire bits. No dataset or fitted code.
"""
from fractions import Fraction as F
from math import prod
from collections import Counter,defaultdict
from heapq import heappush,heappop

def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def factor(bits):return F(2)**(-bits)
def product_value(terms,bits,backend=None):
    return backend.product(terms,bits)if backend else prod(x**w for x,w in terms)*factor(bits)
def envelope_value(P,m,W,bits,backend=None):
    return backend.envelope(P,m,W,bits)if backend else min(F(1),P*m**W)*factor(bits)
def zero_value(backend=None):return backend.zero()if backend else F(0)
class UpperKey:
    def __init__(self,value):self.value=value
    def __lt__(self,other):return self.value>other.value
    def __eq__(self,other):return self.value==other.value
def box(l,u,D):
    l=tuple(l);u=tuple(u)
    assert len(l)==len(u) and all(isinstance(t,int)and t>=0 for t in l+u)
    if any(a>b for a,b in zip(l,u))or sum(l)>D or sum(u)<D:return None
    while True:
        L=sum(l);U=sum(u)
        a=tuple(max(x,D-U+y)for x,y in zip(l,u))
        b=tuple(min(y,D-L+x)for x,y in zip(l,u))
        if any(x>y for x,y in zip(a,b)):return None
        if (a,b)==(l,u):return l,u
        l,u=a,b
def extreme(c,l,u,D,maximum=True):
    """Exact box/simplex linear optimizer, integral because l,u,D integral."""
    k=list(l);n=D-sum(l);J=len(k)
    for j in sorted(range(J),key=lambda i:((-c[i]if maximum else c[i]),i)):
        d=min(n,u[j]-l[j]);k[j]+=d;n-=d
    assert not n
    return dot(c,k),tuple(k)
def center(l,u,D):
    n=D-sum(l);g=sum(y-x for x,y in zip(l,u))
    if not g:return tuple(map(F,l))
    return tuple(F(x)+F(n*(y-x),g)for x,y in zip(l,u))

class AdditiveWire:
    """Exact additive per-ticket-count bits plus one optional shared activation header.
    cost[j][k] can encode WGA program payload/ticket/lexical fields and zero omission.
    native flag controls whether shared_header is present, independent of k otherwise.
    """
    def __init__(self,cost,common=0,native=None,shared_header=0):
        self.c=tuple(tuple(r)for r in cost);self.J=len(self.c)
        assert self.J and all(r and all(isinstance(x,int)and x>=0 for x in r)for r in self.c)
        assert isinstance(common,int)and common>=0 and isinstance(shared_header,int)and shared_header>=0
        self.common=common;self.native=tuple(native)if native is not None else (False,)*self.J
        assert len(self.native)==self.J
        self.header=shared_header
    @classmethod
    def active(cls,active_bits,D,common=0,native=None,shared_header=0):
        return cls([(0,)+(b,)*D for b in active_bits],common,native,shared_header)
    def cost(self,k):
        return self.common+sum(self.c[j][x]for j,x in enumerate(k))+self.header*any(a and x for a,x in zip(self.native,k))
    def lower(self,l,u,D):
        # Easy safe lower; exact coupled envelope below handles the ticket sum.
        active=any(a and l[j]for j,a in enumerate(self.native))
        # At least one native also forced if nonnative upper capacity insufficient.
        active|=sum(u[j]for j,a in enumerate(self.native)if not a)<D
        return self.common+sum(min(self.c[j][l[j]:u[j]+1])for j in range(self.J))+self.header*active
    def discontinuous(self,j,l,u):
        return l==0<u and (self.c[j][1]>self.c[j][0]or (self.header and self.native[j]))

class CallbackWire:
    """Caller supplies exact actual bits and a PROVED safe lower on each feasible box."""
    def __init__(self,cost,lower):self.cost=cost;self.lower=lower
    def discontinuous(self,j,l,u):return False

class Mix:
    def __init__(self,rows,D):
        """rows = (probability-vector, positive gate-vector, integer multiplicity)."""
        assert isinstance(D,int)and D>0
        rows=list(rows);assert rows
        self.D=D;self.J=len(rows[0][0]);assert self.J
        C=Counter()
        for p,d,w in rows:
            p,d=tuple(map(F,p)),tuple(map(F,d));assert len(p)==len(d)==self.J
            assert all(0<=x<=1 for x in p)and all(x>0 for x in d)
            assert isinstance(w,int)and w>0
            # Same row ratio under any positive common scale of d.
            d=tuple(x/d[0]for x in d);n=tuple(a*b for a,b in zip(p,d));C[n,d]+=w
        self.R=tuple((n,d,w)for (n,d),w in C.items());self.W=sum(w for n,d,w in self.R)
    def valid(self,k,l=None,u=None):
        return len(k)==self.J and all(isinstance(x,int)and x>=0 for x in k)and sum(k)==self.D and (
            l is None or all(a<=x<=b for a,x,b in zip(l,k,u)))
    def terms(self,k):
        return ((dot(n,k)/dot(d,k),w)for n,d,w in self.R)
    def likelihood(self,k):
        return prod(p**w for p,w in self.terms(k))
    def score(self,k,wire,cap=None,backend=None):
        assert self.valid(k);b=wire.cost(k)
        assert isinstance(b,int)and b>=0
        if cap is not None and b>cap:return None
        return product_value(self.terms(k),b,backend)

def row_max(n,d,l,u,D,steps,log):
    """Safe linear-fractional upper, exact Dinkelbach if iterations sufficient.
    Each inner maximizer integral, stop at zero residual; bounded fallback.
    """
    m,k=extreme(d,l,u,D,False);M,_=extreme(n,l,u,D);log['linear_calls']+=2
    assert m>0
    cheap=min(F(1),M/m);r=dot(n,k)/dot(d,k)
    if not M:return F(0)
    for _ in range(steps):
        c=tuple(a-r*b for a,b in zip(n,d));g,k=extreme(c,l,u,D);log['linear_calls']+=1
        assert g>=0
        if not g:return r
        cheap=min(cheap,r+g/m)
        z=dot(n,k)/dot(d,k);assert z>r;r=z
    return cheap

def envelope(M,l,u,anchor,log,factorized=False):
    """P(k)<=P(anchor)*(gamma+c·k)^W, exact rational affine mean.
    Query normalization bounded by chord of max(L/d_min,L/d_max).
    """
    assert len(anchor)==M.J and sum(anchor)==M.D and all(a<=x<=b for a,x,b in zip(l,anchor,u))
    G=F(0);C=[F(0)]*M.J;P=[]if factorized else F(1);D=M.D
    for n,d,w in M.R:
        N0=dot(n,anchor);D0=dot(d,anchor)
        if not N0:return None # caller must use relative-interior anchor to infer identically zero
        r=N0/D0
        if factorized:P.append((r,w))
        else:P*=r**w
        if all(x==d[0]for x in d):
            # Exact affine relative ratio, unconditional case.
            for j,x in enumerate(n):C[j]+=w*x/N0
            continue
        a,_=extreme(d,l,u,D,False);b,_=extreme(d,l,u,D,True)
        c=tuple(x-r*y for x,y in zip(n,d));x,_=extreme(c,l,u,D,False);y,_=extreme(c,l,u,D,True)
        log['linear_calls']+=4;assert a>0
        g=lambda t:max(t/a,t/b)
        if x==y:s=F(0);z=g(x)
        else:s=(g(y)-g(x))/(y-x);z=g(x)-s*x
        G+=w*(1+z/r)
        for j,q in enumerate(c):C[j]+=w*s*q/r
    return P,G/M.W,tuple(x/M.W for x in C)

def insert(R,c,z):
    if c not in R or z[0]>R[c][0]or (z[0]==R[c][0]and z[1]<R[c][1]):R[c]=z
def pareto(R):
    Q={};best=None
    for b,z in sorted(R.items()):
        if best is None or z[0]>best:Q[b]=z;best=z[0]
    return Q

def envelope_wire(M,env,l,u,wire,cap,max_pairs,log,backend=None):
    """Exact max of affine-mean^W * actual additive wire price over ticket sum.
    Returns (completed, upper or None for infeasible, witness).
    If declared pair cap exhausted, caller keeps other safe upper bound.
    """
    P,G,C=env;D=M.D;J=M.J;A={(0,False):{0:(F(0),())}};work=0
    L=[0]*(J+1);U=[0]*(J+1)
    for j in range(J-1,-1,-1):L[j]=L[j+1]+l[j];U[j]=U[j+1]+u[j]
    for j in range(J):
        B={}
        for (t,active),R in A.items():
            for k in range(max(l[j],D-t-U[j+1]),min(u[j],D-t-L[j+1])+1):
                s=t+k;h=active or (wire.native[j]and k>0)
                Q=B.setdefault((s,h),{});b=wire.c[j][k]
                for c,(a,y)in R.items():
                    if work>=max_pairs:
                        log['envelope_pairs']+=work;log['envelope_aborted']+=1
                        return False,None,None
                    work+=1
                    if cap is None or c+b+wire.common+wire.header*h<=cap:
                        insert(Q,c+b,(a+C[j]*k,y+(k,)))
        A={k:pareto(q)for k,q in B.items()if q}
    log['envelope_pairs']+=work;log['envelope_complete']+=1
    best=None;ans=None
    for (t,h),R in A.items():
        assert t==D
        for c,(x,k)in R.items():
            b=c+wire.common+wire.header*h;assert b==wire.cost(k)
            mean=G+x;assert mean>=0
            z=envelope_value(P,mean,M.W,b,backend)
            if best is None or z>best:best,ans=z,k
    return True,best,ans

def solve(M,wire,lower=None,upper=None,cap=None,seed=None,max_nodes=100000,
          ratio_steps=0,envelope_pairs=0,try_laminar=True,backend=None):
    """Global exact score or honest interval. Quotas count nodes/inner linear
    iterations/transition attempts, not wall clock or physical RAM.
    """
    assert max_nodes>=1 and ratio_steps>=0 and envelope_pairs>=0
    J,D=M.J,M.D;L=(0,)*J if lower is None else tuple(lower);U=(D,)*J if upper is None else tuple(upper)
    assert len(L)==len(U)==J and (cap is None or isinstance(cap,int)and cap>=0)
    B=box(L,U,D)
    if B is None:return dict(certified=True,infeasible=True,lower=None,upper=None,tickets=None,ledger={})
    L,U=B;log=Counter()
    if isinstance(wire,AdditiveWire):assert wire.J==J and all(len(r)>D for r in wire.c)
    best=None;ans=None
    def consider(k):
        nonlocal best,ans
        if k is None:return
        assert M.valid(k,L,U);r=M.score(k,wire,cap,backend);log['exact_scores']+=1
        if r is not None and (best is None or r>best):best,ans=r,k
    if seed is not None:
        seed=tuple(seed);assert M.valid(seed,L,U);consider(seed)
    # Start from a legal box extreme; this is a candidate, not a bound.
    consider(extreme((F(0),)*J,L,U,D)[1]);log['linear_calls']+=1
    # Optional structure-specific exact specialization uses declared envelope work.
    if backend is None and try_laminar and isinstance(wire,AdditiveWire) and envelope_pairs:
        from mixture_laminar import laminar,solve_laminar
        T=laminar(M)
        if T is not None:
            ready,k,z,ll=solve_laminar(M,T,wire,L,U,cap,envelope_pairs)
            log.update(ll)
            if ready:
                if k is not None:consider(k);assert best==z
                return dict(certified=True,infeasible=best is None,lower=best,upper=best,tickets=ans,ledger=dict(log))
    todo=[];serial=nodes=0
    def attempt(l,u):
        nonlocal serial,nodes
        z=box(l,u,D)
        if z is None:return
        l,u=z;nodes+=1;log['boxes']+=1
        c=wire.lower(l,u,D);assert isinstance(c,int)and c>=0
        if cap is not None and c>cap:return
        if l==u:consider(l);return
        # Relative interior continuous anchor has all potentially positive
        # components positive. Zero numerator here => entire box's row zero.
        a=center(l,u,D)
        env=envelope(M,l,u,a,log,backend is not None)
        if env is None:
            ub=zero_value(backend);k=extreme((F(0),)*J,l,u,D)[1];log['linear_calls']+=1;consider(k)
        else:
            P,G,C=env
            x,k=extreme(C,l,u,D);log['linear_calls']+=1;assert G+x>=0;consider(k)
            ub=envelope_value(P,G+x,M.W,c,backend)
            if best is None or ub>best:
                # Current feasible anchor in this box can strengthen the rational mean.
                if ans is not None and all(a<=x<=b for a,x,b in zip(l,ans,u)):
                    q=envelope(M,l,u,ans,log,backend is not None)
                    if q is not None:
                        p,g,H=q;y,k2=extreme(H,l,u,D);log['linear_calls']+=1;consider(k2)
                        v=envelope_value(p,g+y,M.W,c,backend)
                        if v<ub:ub,env=v,q
                if best is None or ub>best:
                    r=product_value(((row_max(n,d,l,u,D,ratio_steps,log),w)for n,d,w in M.R),c,backend)
                    ub=min(ub,r)
                if (best is None or ub>best)and isinstance(wire,AdditiveWire)and envelope_pairs:
                    done,v,k=envelope_wire(M,env,l,u,wire,cap,envelope_pairs,log,backend)
                    if done:
                        if v is None:return
                        consider(k);ub=min(ub,v)
        if best is None or ub>best:
            heappush(todo,(UpperKey(ub),serial,l,u));serial+=1;log['peak_open']=max(log['peak_open'],len(todo))
    attempt(L,U)
    while todo and (best is None or todo[0][0].value>best):
        neg,i,l,u=heappop(todo)
        if nodes+2>max_nodes:
            heappush(todo,(neg,i,l,u));break
        j=max((j for j in range(J)if l[j]<u[j]),key=lambda j:(wire.discontinuous(j,l[j],u[j]),u[j]-l[j],-j))
        m=0 if wire.discontinuous(j,l[j],u[j]) else (l[j]+u[j])//2
        a=list(u);a[j]=m;attempt(l,tuple(a))
        b=list(l);b[j]=m+1;attempt(tuple(b),u)
    ub=max(best,todo[0][0].value) if best is not None and todo else (todo[0][0].value if todo else best)
    cert=(ub==best) if best is not None else not todo
    return dict(certified=cert,infeasible=cert and best is None,lower=best,upper=ub,tickets=ans,ledger=dict(log))

def pair_improvement(M,k,wire,cap=None):
    """All finite two-coordinate transfers, exact. Not a global certificate."""
    k=tuple(k);z=M.score(k,wire,cap);assert z is not None
    best=z;winner=k
    for i,n in enumerate(k):
        for j in range(M.J):
            if i==j:continue
            for t in range(1,n+1):
                h=list(k);h[i]-=t;h[j]+=t;h=tuple(h)
                q=M.score(h,wire,cap)
                if q is not None and q>best:best,winner=q,h
    return best,winner

def uniform_transfer_dominance(M,wire,a,b,l,u):
    """Sufficient global value-preserving deletion of b in favor of a.
    Actual wire checked for complete transfers; preserves existence of optimum,
    not all tied models or unseen-query behavior. Cost O(rows*J + D^2).
    Use only after deciding that proof cost is justified.
    """
    if a==b or l[b]>0 or not isinstance(wire,AdditiveWire):return False
    z,_=extreme(tuple(F(j in (a,b))for j in range(M.J)),l,u,M.D)
    if z>u[a]:return False
    for n,d,w in M.R:
        P=[n[j]/d[j]for j in range(M.J)if u[j]>0]
        x=n[a]-n[b];y=d[a]-d[b]
        if min(x-y*min(P),x-y*max(P))<0:return False
    L=sum(l)-l[a]-l[b];U=sum(u)-u[a]-u[b];D=M.D
    for x in range(l[a],u[a]+1):
        for y in range(max(1,l[b],D-U-x),min(u[b],D-L-x)+1):
            assert x+y<=u[a]
            # Worst header increase even if no other native was active;
            # if a already active or b native, no extra shared charge.
            extra=wire.header*(wire.native[a] and not wire.native[b] and x==0)
            if wire.c[a][x+y]+wire.c[b][0]+extra>wire.c[a][x]+wire.c[b][y]:return False
    return True
