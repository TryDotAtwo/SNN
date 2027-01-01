"""Exact semantics and directed source fold of persistent local graph forks.

One physical latent branch drawn per public owner lifetime, learned
shared ticket row fixed across histories. Actual branch-dependent graph
states evolve deterministically from the observed raw history or are
provided by an exact shadow executor. Each read uses ONE such block;
birth/read/retire schedule is actual public causal, not latent/target
conditioned. Cross-block stochastic effects require joint instrument,
not this factorization. No raw IO, no graph executor.

Old B is a proper full next-byte+STOP law. Actual full branch ticket
row has nonnegative w_s(y), total W_s; public pretarget D>=all W_s.
Q_s(y)=(1-alpha W_s/D) B_y+alpha w_s(y)/D, 0<=alpha<1.
This is per-symbol normalization only. Unbounded stopped strings
require actual uniform old STOP hazard times reserve, Lyapunov, or
another owner stopping certificate; no a.s. STOP from reserve alone.
Source fold only needs actual target hit/count W/B pair from verified
owner, preserving strict positive reserve. Positive dyadic products
use common gauges; intervals are certificates, not an exact posterior.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from bayesian_marked_forest import Refused,guard,pair,pbytes,add,mul,div,ONE,ZERO,u
from predictive_state_operations import ticks

def _f(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual exact rational")
def _floor(x):return x.numerator//x.denominator
def _ceil(x):return -((-x.numerator)//x.denominator)
def _log_floor(x):
    if x<=0:raise ValueError("positive gauge")
    n=x.numerator;d=x.denominator;e=n.bit_length()-d.bit_length()
    if e>=0:
        if n<d<<e:e-=1
    elif n<<(-e)<d:e-=1
    return e
def _shift(x,e):
    # e from bounded exact operand bit lengths, not accumulated time
    # exponent. Actual integer limbs guarded by caller.
    return x*(1<<e)if e>=0 else x/(1<<(-e))
def _round_div(n,d,shift,up):
    if not n:return 0
    if shift<0:raise ValueError("actual common maximum gauge")
    # Never materialize giant denominator shift for negligible branch.
    if shift>=n.bit_length():return int(up)
    a,b=divmod(n,d<<shift);return a+int(up and b>0)

@dataclass(frozen=True)
class Scaled:
    lo:int;hi:int;exp:int # [lo,hi]*2**exp
    def __post_init__(self):
        if type(self.lo)is not int or type(self.hi)is not int or type(self.exp)is not int or not 0<=self.lo<=self.hi:raise ValueError("actual nonnegative directed dyadic pair")
    @classmethod
    def pack(cls,a,b,bits,L):
        a,b=pair((a,b),L)
        if type(bits)is not int or bits<1 or L.bits is not None and bits>L.bits:raise Refused("actual scaled precision/resource")
        if not b:return cls(0,0,0)
        e=_log_floor(b)-(bits-1);x=_shift(a,-e);y=_shift(b,-e)
        L.charge();guard(L,x,y);return cls(_floor(x),_ceil(y),e)
    @classmethod
    def one(cls,bits,L):return cls.pack(F(1),F(1),bits,L)
    def multiply(self,p,bits,L):
        a,b=pair(p,L);u=self.lo*a;v=self.hi*b;guard(L,u,v)
        z=self.pack(u,v,bits,L)
        return Scaled(z.lo,z.hi,z.exp+self.exp)if z.hi else z
    def log(self,bits):
        z=self.exp*(1<<bits)
        return (None if not self.lo else ticks(F(self.lo),bits)[0]+z,
                None if not self.hi else ticks(F(self.hi),bits)[1]+z)

def common(A,L):
    """Outward mantissas at COMMON exact integer exponent. A tiny
    branch lower may become zero; do not claim exact state weights."""
    A=tuple(A)
    if not A or not any(a.hi for a in A):raise Refused("actual positive total mixture unresolved")
    e=max(a.exp for a in A if a.hi);R=[]
    for a in A:
        L.charge()
        if not a.hi:R.append(ZERO);continue
        d=e-a.exp;l=_round_div(a.lo,1,d,False);h=_round_div(a.hi,1,d,True)
        R.append((F(l),F(h)))
    return e,tuple(R)

def weighted(A,w,bits,L):
    w=tuple(_f(x)for x in w)
    if len(A)!=len(w)or not w or min(w)<0 or sum(w)!=1:raise ValueError("actual learned positive ticket simplex")
    B=tuple(a.multiply((p,p),bits,L)for a,p in zip(A,w));e,R=common(B,L)
    x=sum(p[0]for p in R);y=sum(p[1]for p in R);z=Scaled.pack(x,y,bits,L)
    return Scaled(z.lo,z.hi,z.exp+e)

def relative(D,alpha,old,rows,L,*,owner_certified=False):
    """Actual target ticket histograms. Full row total W and strict
    pretarget public D verified by actual complete witness provider."""
    alpha=_f(alpha);a,b=pair(old,L)
    if not owner_certified or not 0<=alpha<1 or not 0<a<=b<=1 or type(D)is not int or D<0 or not rows:raise ValueError("actual positive old mass, proper public graph-ticket denominator")
    Q=[]
    for h,w in rows:
        if type(h)is not int or type(w)is not int or not 0<=h<=w<=D:raise ValueError("actual complete branch ticket count")
        if not D:q=ONE
        else:
            c=1-alpha*F(w,D);v=alpha*F(h,D)
            q=c+v/b,c+v/a;guard(L,*q)
            if q[0]<1-alpha:raise ArithmeticError("actual graph old reserve")
        Q.append(q)
    return tuple(Q)

def difference(D,alpha,old,x,z,L,*,owner_certified=False):
    """Exact directed signed difference using SAME actual old B,
    not subtraction of unrelated interval copies."""
    relative(D,alpha,old,(x,z),L,owner_certified=owner_certified)
    if not D:return F(0),F(0)
    h,w=x;k,v=z;alpha=_f(alpha);a,b=pair(old,L);d=F(h-k,D)*alpha;c=F(w-v,D)*alpha
    p,q=d/b-c,d/a-c;guard(L,p,q);return min(p,q),max(p,q)

@dataclass(frozen=True)
class Birth:
    owner:int # actual fresh public lifetime ID, not learned label
    row:int   # shared physical branch-ticket row
    branches:int
@dataclass(frozen=True)
class Read:
    owner:object # None explicit old fallback
    denominator:int
    alpha:F
    old:tuple
    counts:tuple # one (target hit,total tickets) per actual branch
@dataclass(frozen=True)
class Retire:
    owner:int # actual causal overwrite/reset, no future access to old lifetime
@dataclass(frozen=True)
class Lifetime:
    row:int
    products:tuple # Scaled per physical branch
    reads:int
    affected:int # certified nonidentical target factors (any pair)
    pair_twice:bool # same physical branch pair differs on >=2 reads

class _Live:
    def __init__(self,row,k,L,bits):
        self.row=row;self.A=(Scaled.one(bits,L),)*k;self.reads=0;self.affected=0;self.pairs=set();self.twice=False
        self.held=4+sum(3+(a.lo.bit_length()+a.hi.bit_length()+a.exp.bit_length()+7)//8 for a in self.A);L.take(self.held)
        self.L=L
    def close(self):self.L.release(self.held);self.held=0
    def update(self,e,bits):
        L=self.L
        Q=relative(e.denominator,e.alpha,e.old,e.counts,L,owner_certified=True)
        if len(Q)!=len(self.A):raise ValueError("actual same retained branch count")
        A=tuple(a.multiply(p,bits,L)for a,p in zip(self.A,Q));P=set();non=False
        # Certify actual repeated pair effects, not an arbitrary
        # binary subset selected from observed outcomes.
        for i,x in enumerate(e.counts):
            for j,z in enumerate(e.counts[:i]):
                L.charge()
                if x==z:continue
                l,h=difference(e.denominator,e.alpha,e.old,x,z,L,owner_certified=True)
                if l>0 or h<0:
                    P.add((j,i));non=True
        self.twice|=bool(P&self.pairs)
        K=P-self.pairs
        h=4+sum(3+(a.lo.bit_length()+a.hi.bit_length()+a.exp.bit_length()+7)//8 for a in A)+2*(len(self.pairs)+len(K))
        d=h-self.held
        if d>0:L.take(d)
        try:self.pairs.update(K);self.A=A;self.reads+=1;self.affected+=int(non)
        except BaseException:
            if d>0:L.release(d)
            raise
        if d<0:L.release(-d)
        self.held=h
        return Q

class Fold:
    """One admitted source-only factor tape. Actual causal provider
    supplies lifetime events and target/total ticket counts. Retains
    completed lifetime factors for shared physical ticket optimization;
    optional detached event factors same branch shadow trajectories.
    """
    def __init__(self,L,row_sizes,precision,model_token,source_token,old_token,*,owner_certified=False,stopping_certified=False,keep_detached=True):
        R=tuple(row_sizes)
        if not owner_certified or not stopping_certified or not R or any(type(k)is not int or k<1 for k in R)or type(precision)is not int or precision<1 or type(model_token)is not bytes or len(model_token)!=32 or source_token is None or old_token is None:raise ValueError("actual complete fork lifetime/old law/provider and whole-string stopping contract")
        self.L=L;self.R=R;self.bits=precision;self.model=model_token;self.source=source_token;self.old=old_token
        self.live={};self.seen=set();self.done=[];self.detached=[];self.keep=keep_detached;self.held=0;self.events=0;self.reads=0;self.neutral=0;self.peak_live=0;self.closed=False;self.valid=True;self.sealed=False
    def close(self):
        if not self.closed:
            for b in self.live.values():b.close()
            self.L.release(self.held);self.held=0;self.live.clear();self.seen.clear();self.done.clear();self.detached.clear();self.closed=True
    def _take(self,n):self.L.take(n);self.held+=n
    def add(self,e):
        if self.closed or self.sealed or not self.valid:raise ValueError("actual active complete fork tape")
        try:
            self.L.charge();self._add(e);self.events+=1
        except BaseException:self.valid=False;raise
    def _add(self,e):
        L=self.L
        if isinstance(e,Birth):
            if type(e.owner)is not int or e.owner<0 or e.owner in self.seen or type(e.row)is not int or not 0<=e.row<len(self.R)or e.branches!=self.R[e.row]:raise ValueError("actual fresh semantic lifetime and physical branch row")
            self._take(4);self.seen.add(e.owner);b=_Live(e.row,e.branches,L,self.bits)
            try:self.live[e.owner]=b
            except BaseException:b.close();raise
            self.peak_live=max(self.peak_live,len(self.live));return
        if isinstance(e,Retire):
            b=self.live.get(e.owner)
            if b is None:raise ValueError("actual live causal lifetime retirement")
            x=Lifetime(b.row,b.A,b.reads,b.affected,b.twice)
            n=5+sum(3+(a.lo.bit_length()+a.hi.bit_length()+a.exp.bit_length()+7)//8 for a in b.A)
            self._take(n);self.done.append(x);del self.live[e.owner];b.close();return
        if not isinstance(e,Read):raise ValueError("actual read/birth/retire event")
        self.reads+=1
        if e.owner is None:
            if e.counts or e.denominator:raise ValueError("actual explicit neutral old-only read")
            a,b=pair(e.old,L)
            if not 0<a<=b<=1:raise ValueError("actual old target mass")
            self.neutral+=1;return
        b=self.live.get(e.owner)
        if b is None:raise ValueError("actual selected live physical block, no hidden alias")
        Q=b.update(e,self.bits)
        if self.keep:
            n=3+sum(pbytes(x)for x in Q);self._take(n);self.detached.append((b.row,Q))
    def seal(self,expected_reads,*,owner_reset_certified=False):
        if self.closed or not self.valid or self.sealed or not owner_reset_certified or self.reads!=expected_reads or self.live:raise ValueError("actual complete chronological source reads and semantic end retirements")
        self.sealed=True;return self
    def bind(self,model,source,old):
        if self.closed or not self.sealed or model!=self.model or source is not self.source or old is not self.old:raise ValueError("actual same complete fork factor tape")
    def factors(self):
        """Opaque per-row directed common-scale vectors for exact
        all-static shared ticket concave optimizer; exponent adds
        same constant to every row option. No hidden graph replay."""
        if self.closed or not self.sealed:raise ValueError("actual complete source fold")
        return tuple((x.row,*common(x.products,self.L))for x in self.done)
    def score(self,rows,bits):
        """Actual fixed learned ticket bank persistent and same-shadow
        detached full relative source scores; all old-only reads=1.
        """
        if self.closed or not self.sealed:raise ValueError("actual complete source fold")
        rows=tuple(tuple(map(_f,p))for p in rows)
        if len(rows)!=len(self.R)or any(len(a)!=k or min(a)<0 or sum(a)!=1 for a,k in zip(rows,self.R)):raise ValueError("actual decoded branch simplex")
        def plus(a,b):return (None if a[0]is None or b[0]is None else a[0]+b[0],None if a[1]is None or b[1]is None else a[1]+b[1])
        P=(0,0);D=(0,0);L=self.L
        for x in self.done:P=plus(P,weighted(x.products,rows[x.row],self.bits,L).log(bits))
        if self.keep:
            for r,Q in self.detached:
                a=sum(p*v[0]for p,v in zip(rows[r],Q));b=sum(p*v[1]for p,v in zip(rows[r],Q));guard(L,a,b)
                D=plus(D,Scaled.pack(a,b,self.bits,L).log(bits))
        else:D=None
        G=None if D is None or None in P+D else(P[0]-D[1],P[1]-D[0])
        return dict(persistent=P,detached=D,excess=G,scale_bits=bits)
    def geometry(self):
        return dict(complete=self.sealed,events=self.events,reads=self.reads,neutral_reads=self.neutral,retired=len(self.done),peak_live=self.peak_live,
                    live=len(self.live),affected_lifetimes=sum(x.affected>0 for x in self.done),
                    same_pair_repeated_lifetimes=sum(x.pair_twice for x in self.done),
                    max_reads=max((x.reads for x in self.done),default=0),named=self.L.receipt())

@dataclass(frozen=True)
class ExactTrial:
    owner:object;epoch:int;mass:F;posterior:tuple

class ExactFilter:
    """Exact local one-lifetime posterior for runtime when old law
    exact rational; same branch identity on each actual later read.
    Directed source Fold is not used as if it were this exact state.
    """
    def __init__(self,owner,prior,L):
        p=tuple(map(_f,prior))
        if type(owner)is not int or owner<0 or not p or min(p)<0 or sum(p)!=1:raise ValueError("actual physical owner and learned prior tickets")
        self.owner=owner;self.p=p;self.L=L;self.epoch=0
    def stage(self,e):
        if not isinstance(e,Read)or e.owner!=self.owner:raise ValueError("actual same live physical fork lifetime")
        Q=relative(e.denominator,e.alpha,e.old,e.counts,self.L,owner_certified=True)
        if len(Q)!=len(self.p)or any(a!=b for a,b in Q):raise Refused("exact branch likelihood needed for exact posterior")
        a=tuple(p*q[0]for p,q in zip(self.p,Q));z=sum(a);guard(self.L,*a,z)
        if z<=0:raise ArithmeticError("positive reserve")
        q=tuple(v/z for v in a);guard(self.L,*q)
        return ExactTrial(self,self.epoch,z,q)
    def commit(self,T):
        if T.owner is not self or T.epoch!=self.epoch or T.mass<=0 or sum(T.posterior)!=1 or min(T.posterior)<0:raise ValueError("actual observed same branch lifetime stage")
        self.p=T.posterior;self.epoch+=1
