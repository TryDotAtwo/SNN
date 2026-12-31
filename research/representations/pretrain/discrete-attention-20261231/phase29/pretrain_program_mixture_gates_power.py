"""Joint tickets and tied dyadic gate parameters: safe interval relaxation + exact finite search.
Fixed causal feature-activation coefficient matrix; no data or feature invention.
"""
from fractions import Fraction as F
from math import prod
from collections import Counter
from heapq import heappush,heappop
from mixture_global import AdditiveWire,box,center,extreme,dot,factor,envelope_wire,product_value,envelope_value,zero_value,UpperKey

class Gates:
    """Each row=(proper realized p_j, integer base exponent b_j,
    coefficient vector c_j over shared integer gate parameters, multiplicity).
    s_ij=b_ij+sum_t c_ijt*theta_t. All actual gate weights positive dyadics.
    """
    def __init__(self,rows,D):
        rows=list(rows);assert rows and isinstance(D,int)and D>0
        self.D=D;self.J=len(rows[0][0]);self.T=len(rows[0][2][0])
        assert self.J>0;self.R=[]
        for p,b,C,w in rows:
            p=tuple(map(F,p));b=tuple(b);C=tuple(map(tuple,C))
            assert len(p)==len(b)==len(C)==self.J and all(0<=x<=1 for x in p)
            assert all(isinstance(x,int)for x in b)and all(len(c)==self.T and all(isinstance(x,int)for x in c)for c in C)
            assert isinstance(w,int)and w>0
            self.R.append((p,b,C,w))
        self.W=sum(w for p,b,C,w in self.R)
    def terms(self,k,g):
        assert len(k)==self.J and sum(k)==self.D and len(g)==self.T
        for p,b,C,w in self.R:
            s=[x+sum(a*v for a,v in zip(c,g))for x,c in zip(b,C)];z=min(s)
            d=tuple(F(2)**(v-z)for v in s)
            yield sum(a*t*x for a,t,x in zip(p,d,k))/dot(d,k),w
    def likelihood(self,k,g):
        return prod(r**w for r,w in self.terms(k,g))
    def canonical(self):
        """Exact observed-row common exponent gauge and multiplicity quotient."""
        R=Counter()
        for p,b,C,w in self.R:
            if all(x==p[0]for x in p):
                a=(0,)*self.J;Z=((0,)*self.T,)*self.J
            else:
                a=tuple(x-b[0]for x in b);Z=tuple(tuple(x-y for x,y in zip(c,C[0]))for c in C)
            R[p,a,Z]+=w
        return Gates([(p,b,C,w)for (p,b,C),w in R.items()],self.D)
    def intervals(self,L,U,anchor,active=None):
        """Per-row independent enclosing gate box, common scale removed."""
        A=[]
        for p,b,C,w in self.R:
            # Remove assignment-dependent common exponent of an actually
            # possible active source before interval relaxation, not after.
            if active is not None:
                j=next(j for j,x in enumerate(active)if x)
                b=tuple(x-b[j]for x in b);C=tuple(tuple(x-y for x,y in zip(c,C[j]))for c in C)
            a=[z+sum(min(c*x,c*y)for c,x,y in zip(v,L,U))for z,v in zip(b,C)]
            d=[z+sum(max(c*x,c*y)for c,x,y in zip(v,L,U))for z,v in zip(b,C)]
            r=[z+sum(c*x for c,x in zip(v,anchor))for z,v in zip(b,C)]
            z=min(a)
            A.append((p,tuple(F(2)**(s-z)for s in a),
                        tuple(F(2)**(s-z)for s in d),
                        tuple(F(2)**(s-z)for s in r),w))
        return A
    def gauge(self,t,u):
        """If equal exponent coefficient across every possibly active column
        for each row, this gate coordinate scales all row weights equally.
        """
        A=[j for j,x in enumerate(u)if x>0]
        return all(len({C[j][t]for j in A})<=1 for p,b,C,w in self.R)

class OwnerWire:
    """Exact WGA-like additive gate-entry codec.
    Each entry cost table indexed by signed gate value, charged iff owner
    component active; owner=None is unconditional global entry. Shared
    activation header is in base AdditiveWire. No shared-token compression assumed.
    """
    def __init__(self,base,owner,cost):
        assert isinstance(base,AdditiveWire);self.base=base;self.owner=tuple(owner)
        self.table=tuple(dict(r)for r in cost)
        assert len(self.owner)==len(self.table) and all(x is None or 0<=x<base.J for x in self.owner)
        assert all(r and all(isinstance(k,int)and isinstance(v,int)and v>=0 for k,v in r.items())for r in self.table)
    def cost(self,k,g):
        return self.base.cost(k)+sum(r[v]for r,v,h in zip(self.table,g,self.owner)if h is None or k[h]>0)
    def cheapest(self,L,U):
        return tuple(min(range(a,b+1),key=lambda v:(r[v],v))for r,a,b in zip(self.table,L,U))
    def lower_wire(self,L,U):
        g=self.cheapest(L,U);C=[list(r)for r in self.base.c];b=self.base.common
        for h,r,v in zip(self.owner,self.table,g):
            q=r[v]
            if h is None:b+=q
            else:
                for t in range(1,len(C[h])):C[h][t]+=q
        return AdditiveWire(C,b,self.base.native,self.base.header)
    def lower(self,l,u,L,U,D):return self.lower_wire(L,U).lower(l,u,D)
    def discontinuous(self,j,l,u):return self.base.discontinuous(j,l,u)or (l==0<u and j in self.owner)

class GateCallbackWire:
    """Exact general codec with independently proved box lower."""
    def __init__(self,cost,lower):self.cost=cost;self.lower=lower
    def discontinuous(self,j,l,u):return False

def endpoint_coeff(p,L,U,r):
    return tuple((x-r)*(hi if x>=r else lo)for x,lo,hi in zip(p,L,U))

def robust_row(p,L,U,l,u,D,steps,log):
    """Upper of row ratio over independent dyadic/rational gate intervals
    and integer ticket box. Exact Dinkelbach if enough finite vertices reached.
    """
    m,k=extreme(L,l,u,D,False);n,_=extreme(tuple(x*y for x,y in zip(p,U)),l,u,D)
    log['linear_calls']+=2;assert m>0
    bound=min(max(p[j]for j in range(len(p))if u[j]),n/m)
    r=dot(tuple(x*y for x,y in zip(p,L)),k)/dot(L,k)
    for _ in range(steps):
        c=endpoint_coeff(p,L,U,r);v,k=extreme(c,l,u,D);log['linear_calls']+=1
        assert v>=0
        if not v:return r
        bound=min(bound,r+v/m)
        a=tuple(hi if x>=r else lo for x,lo,hi in zip(p,L,U))
        z=dot(tuple(x*y for x,y in zip(p,a)),k)/dot(a,k);assert z>r;r=z
    return bound

def robust_envelope(Q,rows,l,u,k0,log,factorized=False):
    """Simultaneous all-(k,g) affine relative-mean bound.
    For any actual d in interval: L_actual=sum k d(p-r0)
    <= linear endpoint upper c.k. max(L/m,L/M) is increasing convex.
    """
    A=[]if factorized else F(1);G=F(0);C=[F(0)]*Q.J
    for p,L,U,d0,w in rows:
        N0=dot(tuple(x*y for x,y in zip(p,d0)),k0);D0=dot(d0,k0)
        if not N0:return None
        r=N0/D0
        if factorized:A.append((r,w))
        else:A*=r**w
        m,_=extreme(L,l,u,Q.D,False);M,_=extreme(U,l,u,Q.D)
        c=endpoint_coeff(p,L,U,r);a,_=extreme(c,l,u,Q.D,False);b,_=extreme(c,l,u,Q.D)
        log['linear_calls']+=4;assert m>0
        f=lambda z:max(z/m,z/M)
        if a==b:s=F(0);z=f(a)
        else:s=(f(b)-f(a))/(b-a);z=f(a)-s*a
        G+=w*(1+z/r)
        for j,v in enumerate(c):C[j]+=w*s*v/r
    return A,G/Q.W,tuple(c/Q.W for c in C)

def solve_joint(Q,wire,gL,gU,lower=None,upper=None,cap=None,seed=None,max_nodes=100000,
                ratio_steps=0,envelope_pairs=0,backend=None):
    if backend is not None:Q=Q.canonical()
    J,D,T=Q.J,Q.D,Q.T;L=(0,)*J if lower is None else tuple(lower);U=(D,)*J if upper is None else tuple(upper)
    gL,gU=tuple(gL),tuple(gU)
    assert len(gL)==len(gU)==T and all(isinstance(x,int)for x in gL+gU)and all(a<=b for a,b in zip(gL,gU))
    assert len(L)==len(U)==J and max_nodes>=1 and ratio_steps>=0 and envelope_pairs>=0
    assert cap is None or isinstance(cap,int)and cap>=0
    if isinstance(wire,OwnerWire):
        assert wire.base.J==J and len(wire.table)==T and all(len(r)>D for r in wire.base.c)
        assert all(all(x in r for x in range(a,b+1))for r,a,b in zip(wire.table,gL,gU))
    B=box(L,U,D)
    if B is None:return dict(certified=True,infeasible=True,lower=None,upper=None,state=None,ledger={})
    L,U=B;best=None;ans=None;log=Counter()
    def consider(k,g):
        nonlocal best,ans
        assert all(a<=x<=b for a,x,b in zip(L,k,U))and sum(k)==D and all(a<=x<=b for a,x,b in zip(gL,g,gU))
        c=wire.cost(k,g);assert isinstance(c,int)and c>=0;log['actual_scores']+=1
        if cap is not None and c>cap:return
        z=product_value(Q.terms(k,g),c,backend)
        if best is None or z>best:best,ans=z,(tuple(k),tuple(g))
    def choose_gate(a,b):
        return wire.cheapest(a,b)if isinstance(wire,OwnerWire)else tuple((x+y)//2 for x,y in zip(a,b))
    if seed is not None:consider(*seed)
    consider(extreme((F(0),)*J,L,U,D)[1],choose_gate(gL,gU));log['linear_calls']+=1
    todo=[];serial=nodes=0
    def attempt(l,u,a,b):
        nonlocal serial,nodes
        z=box(l,u,D)
        if z is None:return
        l,u=z
        if isinstance(wire,OwnerWire):
            a=list(a);b=list(b)
            for t in range(T):
                if a[t]!=b[t] and Q.gauge(t,u):
                    v=min(range(a[t],b[t]+1),key=lambda k:(wire.table[t][k],k));a[t]=b[t]=v
                    log['gauge_collapses']+=1
            a,b=tuple(a),tuple(b)
        nodes+=1;log['boxes']+=1
        c=wire.lower(l,u,a,b,D);assert isinstance(c,int)and c>=0
        if cap is not None and c>cap:return
        if l==u and a==b:consider(l,a);return
        g=tuple((x+y)//2 for x,y in zip(a,b));cheap=choose_gate(a,b);k0=center(l,u,D)
        R=Q.intervals(a,b,g,u if backend is not None else None);env=robust_envelope(Q,R,l,u,k0,log,backend is not None)
        if env is None:
            ub=zero_value(backend);k=extreme((F(0),)*J,l,u,D)[1];log['linear_calls']+=1;consider(k,cheap)
        else:
            P,G,C=env;x,k=extreme(C,l,u,D);log['linear_calls']+=1;assert G+x>=0
            consider(k,g)
            if cheap!=g:consider(k,cheap)
            ub=envelope_value(P,G+x,Q.W,c,backend)
            if best is None or ub>best:
                r=product_value(((robust_row(p,d,e,l,u,D,ratio_steps,log),w)for p,d,e,d0,w in R),c,backend)
                ub=min(ub,r)
            if (best is None or ub>best)and isinstance(wire,OwnerWire)and envelope_pairs:
                W=wire.lower_wire(a,b)
                done,v,k=envelope_wire(Q,env,l,u,W,cap,envelope_pairs,log,backend)
                if done:
                    if v is None:return
                    # Independent cheapest gate entries attain this lower wire table.
                    assert wire.cost(k,cheap)==W.cost(k)
                    consider(k,cheap);ub=min(ub,v)
        if best is None or ub>best:
            heappush(todo,(UpperKey(ub),serial,l,u,a,b));serial+=1;log['peak_open']=max(log['peak_open'],len(todo))
    attempt(L,U,gL,gU)
    while todo and (best is None or todo[0][0].value>best):
        neg,i,l,u,a,b=heappop(todo)
        if nodes+2>max_nodes:
            heappush(todo,(neg,i,l,u,a,b));break
        # Exact coverage; deterministic structural width order, no claimed optimal branch.
        J0=[(wire.discontinuous(j,l[j],u[j]),u[j]-l[j],0,-j,j)for j in range(J)if l[j]<u[j]]
        T0=[(False,b[t]-a[t],1,-t,t)for t in range(T)if a[t]<b[t]]
        _,_,typ,_,j=max(J0+T0)
        if not typ:
            m=0 if wire.discontinuous(j,l[j],u[j])else(l[j]+u[j])//2
            x=list(u);x[j]=m;attempt(l,tuple(x),a,b)
            y=list(l);y[j]=m+1;attempt(tuple(y),u,a,b)
        else:
            m=(a[j]+b[j])//2
            x=list(b);x[j]=m;attempt(l,u,a,tuple(x))
            y=list(a);y[j]=m+1;attempt(l,u,tuple(y),b)
    ub=max(best,todo[0][0].value)if best is not None and todo else (todo[0][0].value if todo else best)
    cert=(ub==best)if best is not None else not todo
    return dict(certified=cert,infeasible=cert and best is None,lower=best,upper=ub,state=ans,ledger=dict(log))
