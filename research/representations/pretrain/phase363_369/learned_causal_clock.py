"""Learnable additive causal position operator over actual prior intervals.

A decoded completed event type e advances a shared integer clock by
c[e]>=0 AFTER observing it. A donor born at event j stores the clock
immediately BEFORE its own increment; at current event i the relative
position is sum_{j<=k<i} c[e_k]. Default c=1 is exact ordinary age.
No absolute raw position/record ID in the physical score dispatch.

Every positive piecewise score is an actual reserve plus paid guards.
This implementation uses arbitrary many Eq/<=/>= guards (integer
bonuses); a fixed existing LDP1 guard/rate is exactly equivalent.
Clock operation edits are source-born from actual interval type-count
vectors. One shared integer increment t changes relative distance
by old_distance+(t-old_increment)*count_e. Every guard membership
changes at exact integer breakpoints (not a fixed proposal grid).

All prior donor occurrence masses/hits, exact current normalization,
accepted complete old target interval -> signed natural-log residual.
Sweep all actual changed-use interval endpoints, actual physical CP
price. Residual is proposal priority, NOT a finite gain or global
optimum. Exact full source score for selected clock(s) remains law.
An all-additive-clock arbitrary positive score upper is available:
equal actual interval count vectors imply equal distance and weight,
so normalized target mass <= max actual per-class H/N. No bound on
order-sensitive/nonadditive clocks or richer donor representations.
No raw loader, private source execution or runtime quality claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from math import floor,ceil,gcd
from functools import reduce
from causal_native_package import Reader,u,blob,finish
from latent_rule_provenance import Arena
from predictive_state_operations import ticks
from joint_latent_parse import Refused


def integer(x):
    if type(x)is not int or x<0:raise ValueError('actual nonnegative finite causal clock field')
    return x

@dataclass(frozen=True)
class Clock:
    default:int=1
    overrides:tuple=()
    def __post_init__(self):
        integer(self.default);V=tuple(self.overrides)
        if any(type(e)is not int or e<0 or type(c)is not int or c<0 for e,c in V)or len({e for e,c in V})!=len(V):raise ValueError('actual unique physical completed-event clock operations')
        object.__setattr__(self,'overrides',tuple(sorted((e,c)for e,c in V if c!=self.default)))
    @property
    def neutral(self):return self.default==1 and not self.overrides
    def get(self,e):
        integer(e)
        for j,c in self.overrides:
            if e==j:return c
        return self.default
    def replace(self,edits):
        D=dict(self.overrides);D.update(edits);return Clock(self.default,tuple(D.items()))
    def distance(self,counts):
        return sum(self.get(e)*n for e,n in counts)
    def saturated(self,cap):
        """Exact guard-output quotient when cap is strictly beyond
        every used threshold (or zero for constant score). A future
        reader of exact numeric distance is NOT covered."""
        integer(cap);return Clock(min(self.default,cap),tuple((e,min(c,cap))for e,c in self.overrides))
    def wire(self):return u(self.default)+u(len(self.overrides))+b''.join(u(e)+u(c)for e,c in self.overrides)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint())))

@dataclass(frozen=True,order=True)
class Guard:
    op:int
    threshold:int
    def __post_init__(self):
        integer(self.threshold)
        if type(self.op)is not int or self.op not in(0,1,2):raise ValueError('actual relative position guard comparison')
    def __call__(self,d):return d==self.threshold if self.op==0 else d<=self.threshold if self.op==1 else d>=self.threshold
    def wire(self):return bytes((self.op,))+u(self.threshold)
    @classmethod
    def read(cls,R):return cls(R.raw(1)[0],R.uint())
    def truth(self,d,c,n):
        """All nonnegative integer t where guard(d+(t-c)n) true.
        n>0. Return one closed interval (lo,hi or None), or empty.
        """
        if type(n)is not int or n<=0:raise ValueError('actual positive interval operation count')
        v=self.threshold-d
        if self.op==0:
            if v%n:return None
            t=c+v//n;return (t,t)if t>=0 else None
        if self.op==1:
            t=c+v//n;return (0,t)if t>=0 else None
        t=max(0,c-((-v)//n));return t,None

@dataclass(frozen=True)
class Score:
    reserve:int
    guards:tuple # (actual Guard,positive integer bonus)
    def __post_init__(self):
        if type(self.reserve)is not int or self.reserve<1 or type(self.guards)is not tuple or any(not isinstance(g,Guard)or type(v)is not int or v<=0 for g,v in self.guards):raise ValueError('actual strict positive integer position score')
        D=defaultdict(int)
        for g,v in self.guards:D[g]+=v
        z=reduce(gcd,D.values(),self.reserve);object.__setattr__(self,'reserve',self.reserve//z);object.__setattr__(self,'guards',tuple(sorted((g,v//z)for g,v in D.items())))
    @property
    def cap(self):return max((g.threshold+1 for g,v in self.guards),default=0)
    @property
    def tail_weight(self):return self.reserve+sum(v for g,v in self.guards if g.op==2)
    def weight(self,d):return self.reserve+sum(v for g,v in self.guards if g(d))
    def wire(self):return u(self.reserve)+u(len(self.guards))+b''.join(g.wire()+u(v)for g,v in self.guards)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple((Guard.read(R),R.uint())for _ in range(R.uint())))
    @classmethod
    def from_LDP(cls,M):
        a=M.rate;return cls(a.denominator-a.numerator,((Guard(M.guard.op,M.guard.age),a.numerator),))

@dataclass(frozen=True)
class Model:
    """Actual LDP positional-score parent, new clock semantics only.
    Neutral collapses exactly. Outer owner must implement actual raw
    event-type dispatch and timestamp memory with same before-birth
    convention, full trained snapshot price and reader replay.
    """
    old:bytes
    clock:Clock
    def __post_init__(self):
        from positional_donor_model import Model as LDP
        if not isinstance(self.clock,Clock):raise ValueError('actual learned causal clock')
        base=LDP.read(self.old);object.__setattr__(self,'clock',self.clock.saturated(base.guard.age+1))
    def wire(self):return self.old if self.clock.neutral else b'LDC1'+blob(self.old)+self.clock.wire()
    @classmethod
    def read(cls,w):
        if w[:4]==b'LDP1':return cls(w,Clock())
        R=Reader(w)
        if R.raw(4)!=b'LDC1':raise ValueError('actual complete clock position CP')
        M=cls(R.blob(),Clock.read(R));finish(R,M.wire());return M


@dataclass(frozen=True)
class Stamp:
    epoch:int
    counts:tuple

class Prefix:
    """Source-only causal interval chart; no retained raw words.
    Store stamp BEFORE birth event's observed increment, call tick
    only after complete actual event. Reset invalidates older stamps.
    Deployed fixed clock needs only scalar timestamps, not counts.
    """
    def __init__(self):self.epoch=0;self.counts={};self.events=0
    def stamp(self):return Stamp(self.epoch,tuple(sorted(self.counts.items())))
    def tick(self,event_type):
        e=integer(event_type);self.counts[e]=self.counts.get(e,0)+1;self.events+=1
    def reset(self):self.epoch+=1;self.counts.clear();self.events=0
    def interval(self,start,current=None):
        end=self.stamp()if current is None else current
        if not isinstance(start,Stamp)or not isinstance(end,Stamp)or start.epoch!=self.epoch or end.epoch!=self.epoch:raise ValueError('actual prior interval within one reset segment')
        D=dict(end.counts)
        for e,n in start.counts:
            v=D.get(e,0)-n
            if v<0:raise ValueError('actual causal birth before current boundary')
            if v:D[e]=v
            else:D.pop(e,None)
        return tuple(sorted(D.items()))

@dataclass(frozen=True)
class Donor:
    counts:tuple # sorted ((actual completed event type,positive count),...)
    mass:object  # all prior renderer weight for this actual occurrence
    hit:object   # matching observed stopped-target weight
    def __post_init__(self):
        C=tuple(self.counts)
        if any(type(e)is not int or e<0 or type(n)is not int or n<=0 for e,n in C)or C!=tuple(sorted(set(C)))or len({e for e,n in C})!=len(C):raise ValueError('actual canonical prior interval event-type count vector')
        if any(type(x)is not int and not isinstance(x,F)for x in(self.mass,self.hit)):raise ValueError('actual exact prior renderer occurrence mass')
        n,h=F(self.mass),F(self.hit)
        if not 0<=h<=n:raise ValueError('actual same prior donor hit subset')
        object.__setattr__(self,'counts',C);object.__setattr__(self,'mass',n);object.__setattr__(self,'hit',h)

@dataclass(frozen=True)
class Offer:
    event_type:int
    increment:int
    extent:tuple # all integer t in same actual changed-use plateau
    derivative:tuple # signed directed natural-log derivative ticks
    changed:int # changed scored guard-use multiplicity (hit-bearing recipes)


def complements(I):
    if I is None:return ((0,None),)
    a,b=I;R=[]
    if a:R.append((0,a-1))
    if b is not None:R.append((b+1,None))
    return tuple(R)


def edit_intervals(g,d,c,n):
    """Exactly where guard truth differs from current clock; sign
    +1 new selected, -1 no longer selected. At current t=c none.
    """
    I=g.truth(d,c,n)
    if g(d):return tuple((a,b,-1)for a,b in complements(I))
    return ()if I is None else((I[0],I[1],1),)


def weighted(clock,score,rows,L,*,retain=True):
    """Actual row counts under decoded positive score, no old-space
    approximation. Distinct physical occurrences retain multiplicity.
    """
    n=h=F(0);V=[]
    for r in rows:
        if not isinstance(r,Donor):raise ValueError('actual complete prior occurrence row')
        L.charge(1+len(r.counts)+len(score.guards),kind='actual decoded donor position weight');d=0
        for e,k in r.counts:d=L.add(d,L.mul(clock.get(e),k))
        w=L.ck(score.weight(d));n=L.qadd(n,L.qmul(w,r.mass));h=L.qadd(h,L.qmul(w,r.hit))
        if retain:V.append((r,d,w))
    return n,h,tuple(V)


def ratios(B,rows,weights,score,old_clock,new_clock,L):
    """Exact complete accepted old-relative target law for a new
    deterministic position clock. Same old B endpoint correlation.
    If desired, old/new weighted counts are degree1 Bernstein terms
    for a physically separate score-mixture operator (not automatic).
    """
    B=L.pair(B);d=F(0);base=F(0);T=[];weights=tuple(map(F,weights))
    if not weights or min(weights)<0 or not sum(weights)<1 or len(rows)!=len(weights):raise ValueError('actual complete recipe score bank')
    for p,R in zip(weights,rows):
        n,h,_=weighted(old_clock,score,R,L,retain=False);u,v,_=weighted(new_clock,score,R,L,retain=False)
        if bool(n)!=bool(u):raise ArithmeticError('actual positive reserve keeps prior recipe activity')
        T.append(((h,v),(n,u)))
        if n:
            q=L.qdiv(h,n);base=L.qadd(base,L.qmul(p,q));d=L.qadd(d,L.qmul(p,L.qsub(L.qdiv(v,u),q)))
    if base>=B[1]:raise ValueError('actual accepted complete position law inconsistent with old weighted donor baseline')
    l,h=B;a=L.qadd(1,L.qdiv(d,l if d<0 else h));b=L.qadd(1,L.qdiv(d,h if d<0 else l))
    if b<=0:raise ArithmeticError('actual positive complete query/span law')
    return (a,b),tuple(T)


class Catalog:
    """Actual complete event rows; only per-type signed breakpoint
    sums and aggregate all-clock U retained, no raw spelling table.
    One pass computes every observed clock increment plateau proposal.
    
    weights = actual FIXED accepted recipe mixture coefficients, not
    renormalized (strict positive old outside reserve). B already
    includes the current position score, not earlier old raw law.
    """
    def __init__(self,clock,score,weights,graph_limits,arithmetic_limits,W,bits,*,source_token,old_token,owner_certified=False):
        if not isinstance(clock,Clock)or not isinstance(score,Score)or owner_certified is not True or source_token is None or old_token is None or type(bits)is not int or bits<1 or arithmetic_limits.log_bits!=bits:raise ValueError('actual complete positional source receipt')
        p=tuple(map(F,weights))
        if not p or min(p)<0 or not sum(p)<1:raise ValueError('actual strict old raw reserve and fixed recipe weights')
        self.clock=clock;self.score=score;self.weights=p;self.G=graph_limits;self.L=arithmetic_limits;self.W=W;self.A=Arena(graph_limits);self.bits=bits;self.S=1<<bits;self.source_token=source_token;self.old_token=old_token;self.D={};self.valid=True;self.sealed=False;self.events=self.occurrences=self.terms=self.active=self.hit=0;self.raw_upper=0
    def close(self):self.valid=False;self.sealed=False;self.D.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def _diff(self,e,t,l,h,n):
        D=self.D.get(e)
        if D is None:self.A.add(2);D={};self.D[e]=D
        if t not in D:self.A.add(4);D[t]=[0,0,0]
        a=D[t];a[0]+=l;a[1]+=h;a[2]+=n
    def add(self,B,rows):
        if not self.valid or self.sealed or len(rows)!=len(self.weights):raise ValueError('actual live complete source positional row')
        L=self.L;B=L.pair(B);delta=F(0);base=F(0);H0=Arena(self.G)
        try:
            for alpha,R in zip(self.weights,rows):
                if type(R)is not tuple:raise ValueError('actual immutable complete prior occurrence row tuple')
                H0.add(4*len(R));N,H,V=weighted(self.clock,self.score,R,L);self.occurrences+=len(R);self.active+=bool(N);self.hit+=bool(H);self.W.charge(1+sum(1+len(r.counts)for r in R),kind='actual prior interval operation geometry')
                if not N or not alpha:continue
                # All additive clocks and an arbitrary positive score
                # factor through the same actual occurrence count
                # vector. Per-class exact hit fraction convex hull.
                C={}
                for r,d,w in V:
                    if not r.mass:continue
                    if r.counts not in C:H0.add(3+len(r.counts));C[r.counts]=(F(0),F(0))
                    n,h=C[r.counts];C[r.counts]=(L.qadd(n,r.mass),L.qadd(h,r.hit))
                U=max(L.qdiv(h,n)for n,h in C.values());p=L.qdiv(H,N);base=L.qadd(base,L.qmul(alpha,p));delta=L.qadd(delta,L.qmul(alpha,L.qsub(U,p)))
                if not H:continue # no target hit under ANY positive score on same support
                q=L.qdiv(alpha,L.qmul(N,N))
                for r,d,w in V:
                    if not r.mass:continue
                    z=L.qmul(q,L.qsub(L.qmul(r.hit,N),L.qmul(H,r.mass)))
                    l=L.qdiv(z,B[0]if z<0 else B[1]);h=L.qdiv(z,B[1]if z<0 else B[0])
                    for e,n in r.counts:
                        c=self.clock.get(e)
                        for g,v in self.score.guards:
                            self.W.charge(1,kind='actual shared clock guard integer breakpoints');self.G.charge()
                            for a,b,k in edit_intervals(g,d,c,n):
                                x,y=(L.qmul(v,l),L.qmul(v,h))if k>0 else(L.qmul(-v,h),L.qmul(-v,l));i,j=floor(L.qmul(x,self.S)),ceil(L.qmul(y,self.S));self._diff(e,a,i,j,1)
                                if b is not None:self._diff(e,b+1,-i,-j,-1)
                                self.terms+=1
            if base>=B[1]:raise ValueError('actual accepted complete position law inconsistent with weighted donor baseline')
            if delta<0:raise ArithmeticError('actual current additive score within count-vector relaxation')
            self.raw_upper+=L.log(L.qadd(1,L.qdiv(delta,B[0])))[1];self.events+=1
        except BaseException:self.close();raise
        finally:H0.close()
    def seal(self,expected,*,owner_certified=False):
        if not self.valid or self.sealed or owner_certified is not True or type(expected)is not int or expected!=self.events:raise ValueError('actual complete source interval tape extent')
        self.sealed=True
    def offers(self):
        if not self.valid or not self.sealed:raise ValueError('actual complete shared clock source proposal panel')
        for e,D in self.D.items():
            K=tuple(sorted(set(D)|{0}));self.W.charge(len(K)*max(1,len(K).bit_length()),kind='actual clock integer interval sweep');l=h=n=0;c=self.clock.get(e)
            for i,a in enumerate(K):
                x,y,z=D.get(a,(0,0,0));l+=x;h+=y;n+=z;b=K[i+1]-1 if i+1<len(K)else None
                if n<0 or l>h:raise ArithmeticError('actual exact same-side interval endpoint sweep')
                if not n:continue
                # Smallest active integer in plateau minimizes its
                # own ULEB extent; default may remove an override.
                t=a+int(a==c);V={t}
                if self.clock.default!=c and a<=self.clock.default and (b is None or self.clock.default<=b):V.add(self.clock.default)
                for t in sorted(V):
                    if t!=c and (b is None or t<=b):yield Offer(e,t,(a,b),(l,h),n)
    def shortlist(self,price):
        """Full actual CP price for every observed plateau proposal.
        Greatest robust lower derivative per fee, then lower-score
        Pareto frontier. No finite paid dominance from first order.
        Returned actual proposals caller-owned.
        """
        if not callable(price):raise ValueError('actual full clock checkpoint price')
        D={};H=Arena(self.G);n=0
        try:
            for o in self.offers():
                M=self.clock.replace(((o.event_type,o.increment),));cp=price(M)
                if type(cp)is not bytes:raise ValueError('actual full priced clock CP bytes')
                p=len(cp);n+=1;self.W.charge(p,kind='actual complete clock CP price')
                q=D.get(p)
                if q is None or o.derivative[0]>q[0].derivative[0]:
                    if q is None:H.add(3+len(cp))
                    D[p]=(o,M,cp)
            R=[];b=None
            for _,q in sorted(D.items()):
                if b is None or q[0].derivative[0]>b:R.append(q);b=q[0].derivative[0]
            return dict(offers=n,frontier=tuple(R),best=max(R,key=lambda q:(q[0].derivative[0],-len(q[2])),default=None),all_clock_raw_upper=self.raw_upper,proposal_only=True)
        finally:H.close()
    def geometry(self):
        if not self.valid or not self.sealed:raise ValueError('actual complete positional source extent')
        return dict(events=self.events,occurrences=self.occurrences,active=self.active,hit=self.hit,interval_terms=self.terms,physical_types=len(self.D),breakpoints=sum(len(D)for D in self.D.values()),all_additive_clock_raw_upper=self.raw_upper,source_token=self.source_token,old_token=self.old_token)
