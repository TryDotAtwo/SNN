"""Exact neutral source role acquisition for proper PRE-query latent span.

Actual proper prior pi(s,e) chosen before query from learned direct
context-only raw interval law (no query-derived starts). Existing
old QFC query body q=(1-g)B+gH/N, g physical inherited ticket.
Conditional query donor uses prefix (<endpoint) or suffix (>=endpoint)
of actual nonempty prior fragment starts. For cut class L=#positions
<endpoint, eligible count K=L or N-L, matching count h. Replace old
D=H/N by (1-theta)D+theta h/K, same base B and QFC reserve; empty
subset exact original D fallback. Relative observed body factor
R=1+beta*(N*h/K-H), beta=g/(N*q). Actual common terminator cancels.

A causal previous-fragment key (None first sentinel, bytes otherwise)
selects one physical role: start/prefix, start/suffix, end/prefix,
end/suffix. Tied local theta on ALL source uses, no per-token mask.
At theta0 query neutral. With new expert answer copying SAME prior
span, complete joint target numerator H_theta=Σ actual target hits
pi(s,e) prod(1+theta*(R-1)). Query marginal Z_theta from ALL prior
spans, for one role exact endpoint marginal contraction. Matched
detached prior redraw joint H0*Z_theta. Outer gamma chosen before
query, full old joint ratio 1-gamma+gamma*H_theta/P0(answer|query).
Query ratio 1-gamma+gamma*Z_theta, conditional answer quotient.

Mixed derivative at gamma0,theta0:
 joint H'/P0; query Z'; conditional H'/P0-Z';
 detached H0 Z'/P0; paired (H'-H0 Z')/P0.
At actual fixed gamma>0 derivatives scaled by same actual neutral
full source denominator. No arbitrary initial outer gamma.
Exact same posterior redraw given q is SAME final answer law, not
a distinct recurrence advantage.

Harmonic prefix/suffix tables per actual cut-compressed endpoint
marginal yield all-use derivative expectation from actual hit IDs
in O(N per frame + all event hit incidences), every valid miss kept.
All witnessed key×four-role all-rate U: target-specific product of
max(1,R_hi) across every tied use (relaxes independent local theta),
matched detached global factor max; outer all gamma concave tangent
and per-frame free gamma oracle, full physical fee separate.
Exact finite same one-row point helper, no arbitrary rate grid or
claim derivative proves gain. Joint multi-role requires full span
transfer, not independent endpoint marginals. No data loader/test.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_left
from collections import defaultdict
from math import floor,ceil
from relative_pointer_packet import Budget,Refusal,nat
from predictive_state_operations import ticks

ZERO=(F(0),F(0));ONE=(F(1),F(1))
ROLES=("start_prefix","start_suffix","end_prefix","end_suffix")
def box(x):
    if type(x)is int or isinstance(x,F):x=(x,x)
    a,b=map(F,x)
    if not 0<=a<=b:raise ValueError("actual directed nonnegative source mass")
    return a,b
def plus(a,b):return a[0]+b[0],a[1]+b[1]
def sub(a,b):return a[0]-b[1],a[1]-b[0]
def times(a,b):
    Q=tuple(x*y for x in a for y in b);return min(Q),max(Q)
def scale(a,x):return(a[0]*x,a[1]*x)if x>=0 else(a[1]*x,a[0]*x)
def over(a,b):
    if b[0]<=0:raise Refusal("actual positive source denominator unresolved")
    return times(a,(1/b[1],1/b[0]))
def total(V):
    z=ZERO
    for x in V:z=plus(z,x)
    return z
def check(B,*V):
    B.check(*(z for a in V for x in a for z in(F(x).numerator,F(x).denominator)))
def overlap(a,b):return max(a[0],b[0])<=min(a[1],b[1])
def role_ok(r):return type(r)is int and 0<=r<4
def key_ok(k):return k is None or type(k)is bytes

@dataclass(frozen=True)
class Query:
    key:object # actual previous observed raw fragment or FIRST sentinel None
    old:tuple # actual accepted QFC BODY target probability, term cancels
    ids:tuple # all distinct actual matching nonempty fragment indices
    def __post_init__(self):
        q=box(self.old)
        if not key_ok(self.key)or not 0<q[0]<=q[1]<=1 or type(self.ids)is not tuple or any(not nat(i)for i in self.ids)or self.ids!=tuple(sorted(set(self.ids))):raise ValueError("actual causal query row and exact uniform prior literal-hit incidence")
        object.__setattr__(self,"old",q)

@dataclass(frozen=True)
class Frame:
    length:int
    positions:tuple # sorted actual physical nonempty fragment starts
    events:tuple # actual Query or (previous key,Qold,matching IDs)
    hits:tuple # sorted (raw start,end,actual prior span probability box)
    target:tuple # H0 full context prior target mass
    answer:tuple # actual strongest baseline full raw answer probability P0
    start:tuple # actual prior start marginal boxes (raw or cut-compressed)
    end:tuple
    compressed:bool=False
    def __post_init__(self):
        n=self.length;P=self.positions
        if not nat(n)or type(P)is not tuple or any(not nat(k)or k>=n for k in P)or P!=tuple(sorted(set(P)))or type(self.events)is not tuple or type(self.hits)is not tuple or type(self.compressed)is not bool or type(self.start)is not tuple or type(self.end)is not tuple:raise ValueError("actual complete causal prior interval source")
        Q=tuple(x if isinstance(x,Query)else Query(*x)for x in self.events);N=len(P)
        if any(i>=N for x in Q for i in x.ids):raise ValueError("actual complete physical fragment matches")
        H=box(self.target);A=box(self.answer)
        if H[0]>1 or not 0<A[0]<=A[1]<=1:raise ValueError("actual prior target and strict baseline answer masses")
        X=tuple((s,e,box(w))for s,e,w in self.hits)
        if tuple((s,e)for s,e,w in X)!=tuple(sorted({(s,e)for s,e,w in X}))or any(not nat(s)or not nat(e)or not s<=e<=n or w[0]>1 for s,e,w in X)or len({e-s for s,e,w in X})>1:raise ValueError("actual complete distinct raw target hits")
        H=(H[0],min(H[1],F(1)))
        if not overlap(H,total(w for s,e,w in X)):raise ValueError("actual raw prior target hit mass parity")
        A0=tuple(box(w)for w in self.start);A1=tuple(box(w)for w in self.end)
        k=N+1 if self.compressed else n+1
        if len(A0)!=k or len(A1)!=k or any(not total(V)[0]<=1<=total(V)[1]for V in(A0,A1)):raise ValueError("actual complete normalized prior endpoint marginals")
        object.__setattr__(self,"events",Q);object.__setattr__(self,"hits",X);object.__setattr__(self,"target",H);object.__setattr__(self,"answer",A);object.__setattr__(self,"start",A0);object.__setattr__(self,"end",A1)
    @classmethod
    def packet(cls,D,start,end,*,compressed=False,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual phase source/cut marginals owner")
        return cls(D["length"],tuple(D["positions"]),tuple((k,q,tuple(ids))for k,q,ids in D["events"]),tuple((s,e,w)for s,e,w in D["hits"]),D["target_prior"],D["P0"]if "P0"in D else D["old_answer"],tuple(start),tuple(end),compressed)

def compress(Fm,B):
    """Actual full prior/target endpoint marginal cut quotient.
    For every raw boundary k, cut L=bisect_left(positions,k).
    This is sufficient for ALL declared prefix/suffix role factors."""
    P=Fm.positions;N=len(P)
    if Fm.compressed:A0,A1=Fm.start,Fm.end
    else:
        X=[ZERO]*(N+1);Y=[ZERO]*(N+1);l=0
        for k,(a,b)in enumerate(zip(Fm.start,Fm.end)):
            while l<N and P[l]<k:l+=1
            B.charge();X[l]=plus(X[l],a);Y[l]=plus(Y[l],b)
        A0,A1=tuple(X),tuple(Y)
    X=[ZERO]*(N+1);Y=[ZERO]*(N+1)
    for s,e,w in Fm.hits:
        B.charge();i=bisect_left(P,s);j=bisect_left(P,e);X[i]=plus(X[i],w);Y[j]=plus(Y[j],w)
    return A0,A1,tuple(X),tuple(Y)

class Harmonic:
    def __init__(self,V,B):
        N=len(V)-1;self.N=N;U=[ZERO]*(N+2);W=[ZERO]*(N+1)
        for j in range(N,0,-1):
            B.charge();U[j]=plus(U[j+1],scale(V[j],F(1,j)));check(B,U[j])
        z=ZERO
        for j in range(N):
            B.charge();z=plus(z,scale(V[j],F(1,N-j)));check(B,z);W[j]=z
        self.p=tuple(U);self.s=tuple(W);self.mp=total(V[1:]);self.ms=total(V[:-1])
    def expectation(self,Q,beta,prefix,B):
        N=self.N
        if not N:return ZERO
        B.charge(1+len(Q.ids));M=self.mp if prefix else self.ms
        X=total(self.p[i+1]if prefix else self.s[i]for i in Q.ids)
        R=times(sub(scale(X,N),scale(M,len(Q.ids))),beta);check(B,R);return R

def beta(Q,N,g):
    return over((g/N,g/N),Q.old)if N else ZERO

def relative(Q,L,N,g,prefix):
    """Actual full local QFC ratio at one endpoint cut. Empty subset
    exact old fallback. Ratio includes all valid misses through -H."""
    g=F(g)
    if not nat(L)or not nat(N)or L>N or not 0<=g<1 or any(i>=N for i in Q.ids):raise ValueError("actual physical query donor cut")
    K=L if prefix else N-L
    if not K:return ONE
    h=bisect_left(Q.ids,L);h=h if prefix else len(Q.ids)-h
    d=scale(beta(Q,N,g),F(N*h,K)-len(Q.ids));return max(F(0),1+d[0]),max(F(0),1+d[1])

def max_relative(Q,N,g,prefix):
    """All cut classes maximum upper, independent endpoint supports:
    prefix hit rate max at immediately after a hit; suffix at hit.
    Empty fallback1 included. No arbitrary cut grid."""
    if not Q.ids:return F(1)
    h=len(Q.ids)
    q=max(F(i+1,k+1)if prefix else F(h-i,N-k)for i,k in enumerate(Q.ids))
    return max(F(1),1+scale(beta(Q,N,g),N*q-h)[1])

@dataclass(frozen=True)
class Local:
    key:object
    role:int
    uses:int
    joint:tuple # H' absolute prior target derivative
    query:tuple # Z' actual complete prior query marginal derivative
    detached:tuple # H0*Z'
    paired:tuple # H'-H0*Z'
    Hmax:F # all theta true joint expert target U
    Dmax:F # all theta matched detached expert target U

def locals(Fm,g,B,*,owner_certified=False):
    if owner_certified is not True or not isinstance(Fm,Frame):raise ValueError("actual full neutral prior and observed query source")
    g=F(g)
    if not 0<=g<1:raise ValueError("actual inherited QFC strict old reserve")
    N=len(Fm.positions);scratch=32*(N+2)+32*len(Fm.events);B.take(scratch)
    try:
        P0,P1,T0,T1=compress(Fm,B);C=(P0,P1,T0,T1)
        H=tuple(Harmonic(V,B)for V in C);D={}
        for Q in Fm.events:
            B.charge();D.setdefault(Q.key,[]).append(Q)
        O=[]
        for key,Q in D.items():
            for r in range(4):
                side=r//2;pre=not(r&1);P=H[side];T=H[2+side];A=Z=ZERO
                for E in Q:
                    b=beta(E,N,g);A=plus(A,T.expectation(E,b,pre,B));Z=plus(Z,P.expectation(E,b,pre,B))
                U=F(0)
                # Actual target endpoint support sparse, product bound
                # retains every tied use including negative/miss factors.
                B.charge(len(C[2+side]))
                for L,w in enumerate(C[2+side]):
                    if not w[1]:continue
                    u=F(1)
                    for E in Q:
                        B.charge();u*=max(F(1),relative(E,L,N,g,pre)[1]);check(B,(u,u))
                    U+=w[1]*u
                v=F(1)
                for E in Q:B.charge();v*=max_relative(E,N,g,pre);check(B,(v,v))
                J=times(Fm.target,Z);K=sub(A,J);U=max(Fm.target[1],U);V=Fm.target[1]*v
                check(B,A,Z,J,K,(U,V))
                O.append(Local(key,r,len(Q),A,Z,J,K,U,V))
        return tuple(O)
    finally:B.release(scratch)

@dataclass(frozen=True)
class Offer:
    key:object
    role:int
    uses:int
    frames:int
    derivative:tuple # full joint at actual gamma, or mixed gamma0
    query:tuple
    conditional:tuple
    detached:tuple
    paired:tuple
    joint_raw_upper:int # all shared theta,gamma one row
    detached_raw_upper:int
    paid_upper:int
    detached_paid_upper:int

class Atlas:
    """Complete actual witnessed causal previous-key/role menu.
    Neutral source all-use derivative and robust whole paid screening."""
    def __init__(self,B,bits,expected,g,source_token,old_token,*,gamma=None,owner_certified=False):
        if owner_certified is not True or not isinstance(B,Budget)or not nat(bits)or not nat(expected)or source_token is None or old_token is None or not 0<=F(g)<1 or gamma is not None and not 0<F(gamma)<1:raise ValueError("actual neutral source/physical QFC/outer rate binding")
        self.B=B;self.bits=bits;self.S=1<<bits;self.expected=expected;self.g=F(g);self.gamma=None if gamma is None else F(gamma);self.source=source_token;self.old=old_token;self.n=0;self.D={};self.cells=0;self.base=(0,0);self.oracle=0;self.no_read=[0,0];self.valid=True
    def close(self):
        self.D.clear();self.B.release(self.cells);self.cells=0;self.valid=False
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def _q(self,a):
        x,y=floor(self.S*a[0]),ceil(self.S*a[1]);self.B.check(x,y);return x,y
    def _oracle(self,x):
        self.B.charge();return ticks(max(F(1),x),self.bits)[1]
    def add(self,Fm,*,owner_certified=False):
        if owner_certified is not True or not self.valid or self.n>=self.expected or not isinstance(Fm,Frame):raise ValueError("actual complete same prequery prior/source event")
        B=self.B;R=over(Fm.target,Fm.answer);d=self._q(sub(R,ONE));o=self._oracle(R[1])
        try:
            self.base=plus(self.base,d);self.oracle+=o
            if self.gamma is None:den=Fm.answer;factor=F(1)
            else:
                den=plus(scale(Fm.answer,1-self.gamma),scale(Fm.target,self.gamma));factor=self.gamma
                p=over(den,Fm.answer)
                if p[0]<=0:raise Refusal("actual positive no-read outer mixture")
                self.no_read[0]+=ticks(p[0],self.bits)[0];self.no_read[1]+=ticks(p[1],self.bits)[1]
            for x in locals(Fm,self.g,B,owner_certified=True):
                q=scale(x.query,factor);a=scale(over(x.joint,den),factor);c=sub(a,q);d=scale(over(x.detached,den),factor);p=scale(over(x.paired,den),factor)
                V=tuple(self._q(y)for y in(a,q,c,d,p))
                # Same rounded BASE endpoint replaced by a larger
                # target U, no independent interval subtraction.
                du=ceil(self.S*max(F(0),(x.Hmax-Fm.target[1])/Fm.answer[0]));vu=max(0,self._oracle(x.Hmax/Fm.answer[0])-o)
                dd=ceil(self.S*max(F(0),(x.Dmax-Fm.target[1])/Fm.answer[0]));vd=max(0,self._oracle(x.Dmax/Fm.answer[0])-o)
                k=x.key,x.role;A=self.D.get(k)
                if A is None:
                    m=17+(len(x.key)if x.key is not None else 0);B.take(m);self.cells+=m;A=[0,0]+[(0,0)]*5+[0]*4;self.D[k]=A
                A[0]+=x.uses;A[1]+=1
                for j,y in enumerate(V):A[2+j]=plus(A[2+j],y)
                for j,y in enumerate((du,vu,dd,vd)):A[7+j]+=y
            self.n+=1
        except BaseException:self.valid=False;raise
    def ready(self):
        if not self.valid or self.n!=self.expected:raise ValueError("actual complete prequery source only")
    def offers(self,min_fee,detached_fee=None):
        """Actual full active physical fee lower for each row/role,
        includes new outer operator and query parameter as required.
        Complete witnessed finite structural roster, all theta/gamma U."""
        self.ready();D=[]
        if detached_fee is None:detached_fee=min_fee
        for (k,r),x in self.D.items():
            self.B.charge();f=min_fee(k,r);h=detached_fee(k,r)
            if type(f)is not int or f<0 or type(h)is not int or h<0:raise ValueError("actual full active query-role physical fee floor")
            U=min(ceil(F(3,2)*max(0,self.base[1]+x[7])),self.oracle+x[8]);V=min(ceil(F(3,2)*max(0,self.base[1]+x[9])),self.oracle+x[10])
            D.append(Offer(k,r,x[0],x[1],*x[2:7],U,V,U-f*self.S,V-h*self.S))
        return tuple(sorted(D,key=lambda x:(-x.paid_upper,-x.paired[0],-x.derivative[0],repr(x.key),x.role)))
    def baseline(self):
        self.ready()
        return dict(outer_derivative=self.base,all_outer_raw_upper=min(ceil(F(3,2)*max(0,self.base[1])),self.oracle),actual_gamma=self.gamma,no_read_raw=tuple(self.no_read)if self.gamma is not None else None,grid=self.S,frames=self.n,derivative_scope="mixed at gamma0"if self.gamma is None else"actual supplied neutral no-read outer rate")

def selected(Fm,key,role,theta,g,B,*,owner_certified=False):
    """Exact full query/joint/conditional expert point of ONE shared
    key/role at actual rational theta. Calls no raw loader. For multiple
    keys with both endpoint roles use complete prior interval scan,
    not product of independent endpoint marginals."""
    t,g=F(theta),F(g)
    if owner_certified is not True or not isinstance(Fm,Frame)or not key_ok(key)or not role_ok(role)or not 0<=t<=1 or not 0<=g<1:raise ValueError("actual selected proper QFC operation")
    N=len(Fm.positions);C=compress(Fm,B);Q=tuple(x for x in Fm.events if x.key==key);side=role//2;pre=not(role&1);H=Z=ZERO
    for L,(p,w)in enumerate(zip(C[side],C[side+2])):
        if not p[1]and not w[1]:continue
        a=ONE
        for x in Q:
            B.charge();r=relative(x,L,N,g,pre);a=times(a,plus((1-t,1-t),scale(r,t)));check(B,a)
        H=plus(H,times(w,a));Z=plus(Z,times(p,a))
    if not t or not Q:H=Fm.target;Z=ONE
    D=times(Fm.target,Z)
    return dict(target=Fm.target,joint=H,query=Z,detached=D,conditional=over(H,Z)if Z[0]>0 else None)

def full_ratio(P0,result,gamma,mode="linked"):
    """Actual same old raw query/answer model outer mixture ratios,
    not posterior redraw claim. gamma before query. Conditional
    response ratio = joint/query, query old factors cancel."""
    a=box(P0);g=F(gamma)
    if a[0]<=0 or not 0<=g<1 or mode not in("linked","detached","no_read"):raise ValueError("actual strict old outer reserve")
    H=result["joint"]if mode=="linked"else result["detached"]if mode=="detached"else result["target"]
    Z=result["query"]if mode!="no_read"else ONE
    Q=plus((1-g,1-g),scale(over(H,a),g));P=plus((1-g,1-g),scale(Z,g))
    return dict(joint=Q,query=P,conditional=over(Q,P))

