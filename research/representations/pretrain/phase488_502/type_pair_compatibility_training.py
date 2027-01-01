"""All-use source learning of proper query TYPE -> span TYPE-PAIR experts.

Actual strongest raw donor target D0 (incl all fields); context-only
prior endpoint type-pair masses Z_b,H_b from complete all-span/inverse
target transfer. Existing full target P0 includes fixed other reserve
and raw donor physical weight λ. Expert b conditions SAME raw prior
context law on actual span type pair (start_type,end_type), target
H_b/Z_b if supported, exact D0 fallback if absent. Query type α
presence is causal before answer; wildcard None ignores query.
Shared gate theta:
 P/P0 = 1+theta*d, d=λ(H_b/Z_b-D0)/P0
 when α present and pair supported, else d=0.
All active MISS frames retained. Positive target witness generation
is complete for improving boosts (no target hit anywhere => column
<=old pointwise). Complete source derivative, all shared theta U by
concavity and local oracle, actual code separate. Exact selected rate.

Joint proper convex mixture over actual conditioned experts incl old
column. Sparse all-column gradient and global simplex tangent upper,
no arbitrary masks/rate sweep. Each physical expert descriptor and
integer ticket paid; actual finite point/codec replay external.

Exact post-map type coarsening merges complete prior/target cells
and query type counts, NO raw replay iff actual endpoint labels are
formed before simple type map and detector unchanged. Arbitrary
raw extractor/finite transition changes require actual replay.

Free all-query-dependent class weight oracle: convex mixture of
conditional type-pair laws cannot exceed max_b H_b/Z_b per frame
(incl old fallback). Within a fixed deterministic class, reweighting
does not change raw donor odds of two strings in that same class.
No data loader, raw identity request or held-out; root actual source.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from math import floor,ceil,gcd
from functools import reduce
from relative_pointer_packet import Budget,Refusal,nat
from predictive_state_operations import ticks

ZERO=(F(0),F(0));ONE=(F(1),F(1))
def box(x):
    if type(x)is int or isinstance(x,F):x=(x,x)
    a,b=map(F,x)
    if not 0<=a<=b:raise ValueError("actual directed nonnegative source mass")
    return a,b
def plus(a,b):return a[0]+b[0],a[1]+b[1]
def sub(a,b):return a[0]-b[1],a[1]-b[0]
def mul(a,b):
    q=tuple(x*y for x in a for y in b);return min(q),max(q)
def scale(a,x):return(a[0]*x,a[1]*x)if x>=0 else(a[1]*x,a[0]*x)
def over(a,b):
    if b[0]<=0:raise Refusal("actual positive source denominator unresolved")
    return mul(a,(1/b[1],1/b[0]))
def total(V):
    z=ZERO
    for x in V:z=plus(z,x)
    return z

@dataclass(frozen=True)
class Cell:
    pair:tuple # actual (start type,end type), sentinel types physical
    Z:tuple
    H:tuple
    support:bool=False # optional actual structural positive prior support certificate
    def __post_init__(self):
        z=box(self.Z);h=box(self.H)
        if type(self.pair)is not tuple or len(self.pair)!=2 or type(self.support)is not bool or h[0]>z[1]or h[0]>1 or z[0]>1:raise ValueError("actual complete type-pair prior/target subset")
        hash(self.pair)
        object.__setattr__(self,"Z",(z[0],min(z[1],F(1))));object.__setattr__(self,"H",(h[0],min(h[1],z[1],F(1))))
        if self.support and not z[1]:raise ValueError("actual positive type pair support")
    @classmethod
    def grid(cls,u,v,zl,zh,hl,hh,S,*,support=False):
        if not nat(S)or not S or any(not nat(x)for x in(zl,zh,hl,hh)):raise ValueError("actual positive directed mass grid")
        return cls((u,v),(F(zl,S),F(zh,S)),(F(hl,S),F(hh,S)),support)
    @property
    def active(self):return self.support or self.Z[0]>0 or self.H[0]>0
    def target(self):
        if not self.Z[1]:return None
        if not self.H[1]:return ZERO
        a=F(self.H[0],self.Z[1]);b=min(F(1),self.H[1]/self.Z[0])if self.Z[0]>0 else F(1)
        if a>b:raise ValueError("actual normalized same type-pair target")
        return a,b

@dataclass(frozen=True)
class Frame:
    query:tuple # ((actual type,positive actual query count),...)
    pairs:tuple # complete sparse Cell roster, all prior support
    base:tuple # full strongest RAW donor target D0
    old:tuple # actual full strongest raw+other response target P0
    weight:F # actual raw donor physical mixture probability lambda
    reserve:F=F(0) # actual lower full OTHER branch relative reserve
    def __post_init__(self):
        b=box(self.base);p=box(self.old);w=F(self.weight);r=F(self.reserve)
        Q=self.query;C=self.pairs
        if type(Q)is not tuple or any(k is None or not nat(n)or not n for k,n in Q)or len({k for k,n in Q})!=len(Q)or type(C)is not tuple or any(not isinstance(x,Cell)for x in C)or len({x.pair for x in C})!=len(C)or not 0<=b[0]<=b[1]<=1 or not 0<p[0]<=p[1]<=1 or not 0<=w<=1 or w*b[0]>p[1]or not 0<=r<=1:raise ValueError("actual complete observed query/prior raw type mass/old mix")
        if total(x.Z for x in C)[0]>1 or total(x.H for x in C)[0]>b[1]:raise ValueError("actual context prior subprob and raw target subset")
        r=max(r,max(F(0),p[0]-w*b[1])/p[1])
        object.__setattr__(self,"base",b);object.__setattr__(self,"old",p);object.__setattr__(self,"weight",w);object.__setattr__(self,"reserve",r)
    def coarsen(self,mapping,*,owner_certified=False):
        """Actual simple type assignment merge after same unchanged
        endpoint detector. Reaggregate complete Z/H and query counts.
        Missing mapping key means same physical fine type. Not valid
        for changed token-dependent detector transitions."""
        if owner_certified is not True or not hasattr(mapping,"get"):raise ValueError("actual exact post-map type merge")
        Q={};D={}
        for k,n in self.query:
            v=mapping.get(k,k)
            if v is None:raise ValueError("actual non-wildcard type")
            Q[v]=Q.get(v,0)+n
        for x in self.pairs:
            k=tuple(mapping.get(v,v)for v in x.pair);a,b,c=D.get(k,(ZERO,ZERO,False));D[k]=(plus(a,x.Z),plus(b,x.H),c or x.active)
        return Frame(tuple(Q.items()),tuple(Cell(k,a,b,c)for k,(a,b,c)in D.items()),self.base,self.old,self.weight,self.reserve)
    def contrast(self,x):
        """Actual old-relative affine expert boost contrast. If
        structural support unresolved, union exact fallback0 and
        positive conditional law box; never silently treat as active."""
        if not isinstance(x,Cell):raise ValueError("actual source pair cell")
        y=x.target()
        if y is None or not self.weight:return ZERO
        a,b=scale(over(sub(y,self.base),self.old),self.weight)
        if not x.active:a=min(a,F(0));b=max(b,F(0))
        a=max(a,self.reserve-1)
        if a>b:raise ValueError("actual strict unchanged other branch likelihood reserve")
        return a,b

@dataclass(frozen=True)
class Offer:
    alpha:object # query activation type or None wildcard
    beta:tuple
    uses:int
    hits:int
    derivative:tuple # integer grid natural derivative at theta0
    raw_upper:int # log2 ticks
    paid_upper:int
    @property
    def key(self):return self.alpha,self.beta

class Atlas:
    """Complete witnessed type-pair boost roster, source sparse
    inverted postings. All prior-supported MISS intersections included.
    Unwitnessed candidate columns cannot improve raw likelihood anywhere.
    """
    def __init__(self,B,bits,expected,source,old,*,owner_certified=False):
        if owner_certified is not True or not isinstance(B,Budget)or not nat(bits)or not nat(expected)or source is None or old is None:raise ValueError("actual complete type source/strongest old binding")
        self.B=B;self.bits=bits;self.S=1<<bits;self.expected=expected;self.source=source;self.old=old;self.Q={};self.P={};self.W=set();self.n=0;self.cells=0;self.free=0;self.valid=True
    def hold(self,n):self.B.take(n);self.cells+=n
    def close(self):
        self.Q.clear();self.P.clear();self.W.clear();self.B.release(self.cells);self.cells=0;self.valid=False
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def _q(self,d):
        a,b=max(-self.S,floor(self.S*d[0])),ceil(self.S*d[1]);self.B.check(a,b);return a,b
    def _log(self,d):return ticks(F(self.S+max(0,d),self.S),self.bits)[1]
    def add(self,Fm,*,owner_certified=False):
        if owner_certified is not True or not self.valid or self.n>=self.expected or not isinstance(Fm,Frame):raise ValueError("actual complete source frame")
        B=self.B;i=self.n;R=tuple(k for k,n in Fm.query);best=0
        try:
            for k in R:
                B.charge()
                if k not in self.Q:self.hold(2);self.Q[k]=set()
                self.hold(1);self.Q[k].add(i)
            for C in Fm.pairs:
                B.charge()
                if not C.Z[1]:continue
                k=C.pair;d=self._q(Fm.contrast(C));best=max(best,d[1]);hit=bool(C.H[1])
                if k not in self.P:self.hold(3);self.P[k]={}
                self.hold(5);self.P[k][i]=(d[0],d[1],hit,self._log(d[1])if d[1]>0 else 0)
                if hit:
                    for a in (None,*R):
                        B.charge();z=a,k
                        if z not in self.W:self.hold(3);self.W.add(z)
            self.free+=self._log(best);self.n+=1
        except BaseException:self.valid=False;raise
    def ready(self):
        if not self.valid or self.n!=self.expected:raise ValueError("actual complete source only")
    def _active(self,key):
        a,b=key;P=self.P.get(b,{})
        if a is None:
            for i,v in P.items():self.B.charge();yield i,v
        else:
            Q=self.Q.get(a,set())
            if len(Q)<=len(P):
                for i in Q:
                    self.B.charge()
                    if i in P:yield i,P[i]
            else:
                for i,v in P.items():
                    self.B.charge()
                    if i in Q:yield i,v
    def offers(self,min_fee,*,wildcard=None):
        """Complete all shared theta boost menu, full active physical
        fee lower callback (alpha,beta). wildcard True direct-only,
        False query-linked-only, None both. No-witness columns <=old."""
        self.ready();O=[]
        for k in self.W:
            a,b=k
            if wildcard is not None and(a is None)!=wildcard:continue
            l=h=n=m=u=0
            for i,(x,y,z,o)in self._active(k):l+=x;h+=y;n+=1;m+=z;u+=o
            U=min(u,ceil(F(3,2)*max(h,0)));f=min_fee(a,b)
            if type(f)is not int or f<0:raise ValueError("actual active physical expert fee lower")
            self.B.check(l,h,U);O.append(Offer(a,b,n,m,(l,h),U,U-f*self.S))
        return tuple(sorted(O,key=lambda x:(-x.paid_upper,-x.derivative[0],repr(x.alpha),repr(x.beta))))
    def contrasts(self,key):
        self.ready()
        if key not in self.W:raise ValueError("actual witnessed expert column")
        a,b=key;n=len(self.P.get(b,{}));n=min(n,len(self.Q.get(a,set())))if a is not None else n;self.B.take(4*n)
        try:
            D=dict(self._active(key));S=self.S
            for i in range(self.n):
                self.B.charge();a,b,z,o=D.get(i,(0,0,False,0));yield F(a,S),F(b,S)
        finally:self.B.release(4*n)
    def fit(self,key,caps,fee,min_fee,*,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual full physical expert source fit")
        from relative_pointer_training import RatePanel
        with RatePanel(self.B,self.bits,self.contrasts(key),self.n,self.source,self.old,owner_certified=True)as P:return P.fit(caps,fee,min_fee,owner_certified=True)
    def free_upper(self):
        self.ready();return dict(raw_upper=self.free,grid=self.S,scope="all per-frame arbitrary query-dependent convex type-pair expert weights, fixed complete representation/provider")
    def mixture(self,row,old_ticket,fee=0,*,menu=None,gradient=True,owner_certified=False):
        """Actual proper shared integer-ticket mixture over witnessed
        experts and old. Sparse full source score and complete
        declared simplex tangent over ALL menu columns. Positive
        old_ticket keeps full support. Finite physical CP fee only
        for this point; continuous U not global paid optimum."""
        self.ready()
        if owner_certified is not True or type(row)is not tuple or any(k not in self.W or not nat(w)or not w for k,w in row)or len({k for k,w in row})!=len(row)or not nat(old_ticket)or not old_ticket or type(fee)is not int:raise ValueError("actual proper decoded finite expert ticket mixture")
        K=self.W if menu is None else set(menu)
        if not K<=self.W or any(k not in K for k,w in row):raise ValueError("actual complete declared shared simplex menu")
        T=old_ticket+sum(w for k,w in row);S=self.S;B=self.B;cells=4*self.n+4*len(K);B.take(cells)
        try:
            # Integer weighted directed ratio numerators / (T*S).
            L=[T*S]*self.n;H=L.copy()
            for k,w in row:
                for i,(a,b,z,o)in self._active(k):L[i]+=w*a;H[i]+=w*b;B.check(L[i],H[i])
            A=C=0
            for a,b in zip(L,H):
                B.charge()
                if not 0<a<=b:raise Refusal("actual strict old mixture reserve")
                A+=ticks(F(a,T*S),self.bits)[0];C+=ticks(F(b,T*S),self.bits)[1]
            G={};U=None
            if gradient:
                for k in K:
                    a=b=0
                    for i,(x,y,z,o)in self._active(k):
                        # d_i / R_i; signed endpoint denominators.
                        l=F(T*x,L[i]if x<0 else H[i]);h=F(T*y,H[i]if y<0 else L[i]);a+=floor(S*l);b+=ceil(S*h)
                    B.check(a,b);G[k]=(a,b)
                top=max([0]+[v[1]for v in G.values()])
                at=sum((F(w,T)*G[k][0]for k,w in row),F(0))
                U=C+ceil(F(3,2)*max(F(0),top-at))
            return dict(raw=(A,C),paid=(A-fee*S,C-fee*S),gradient=tuple(sorted(G.items(),key=lambda x:(-x[1][0],repr(x[0])))),raw_upper=U,frames=self.n,columns=len(K),grid=S,scope="same actual finite witnessed proper expert menu, convex simplex full source tangent")
        finally:B.release(cells)

