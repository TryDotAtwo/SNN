"""Exact finite-score causal relative-position quotient.

Actual fixed decoded nonnegative additive clock and positive finite guard
score. Only relative score observations (including weighted rooted and
detached donor counts) are part of the owner interface. This is NOT an
archive of exact numeric ages or occurrence identities; changed future
clock/guard semantics require the owner's original exact replay route.

Canonical state: positive pair multiplicities per distinct live birth
stamp on a cyclic clock, then one positive tail count per pair. Zero
ticks coalesce births, jumps expire only actual cohorts. No absolute
clock, no occurrence archive. For fixed score the final effective cut
is absorbing. Exact aggregate query or constant-extra direct fallback.
No source IO, runtime/benchmark, or physical memory claim.
"""
from dataclasses import dataclass
from collections import Counter,deque
from math import gcd
from bisect import bisect_right
from predictive_state_operations import Refused

def nb(x):return max(1,(abs(x).bit_length()+7)//8)

@dataclass(frozen=True)
class Profile:
    increments:tuple # ALL actual possible decoded ticks incl default
    divisor:int       # gcd of every tick (0 iff every tick is zero)
    cuts:tuple        # effective score changes on scaled nonnegative age
    weights:tuple     # strictly positive integer weight on each interval
    def __post_init__(self):
        if (type(self.increments)is not tuple or not self.increments or
            any(type(x)is not int or x<0 for x in self.increments)or
            self.increments!=tuple(sorted(set(self.increments)))or
            type(self.divisor)is not int or self.divisor!=gcd(*self.increments)or
            type(self.cuts)is not tuple or self.cuts!=tuple(sorted(set(self.cuts)))or
            any(type(x)is not int or x<=0 for x in self.cuts)or
            type(self.weights)is not tuple or len(self.weights)!=len(self.cuts)+1 or
            any(type(x)is not int or x<=0 for x in self.weights)or
            any(a==b for a,b in zip(self.weights,self.weights[1:]))or
            not self.divisor and self.cuts):
            raise ValueError("actual finite positive relative score profile")
    @classmethod
    def compile(cls,clock,score,integer=lambda x:x,charge=lambda n:None):
        # Actual learned_causal_clock.Score/Clock, not observed-only
        # event statistics. Compiled immutable profile may be shared.
        from learned_causal_clock import Clock,Score
        if not isinstance(clock,Clock)or not isinstance(score,Score):
            raise ValueError("actual decoded additive clock and score")
        D=tuple(sorted({clock.default,*[v for _,v in clock.overrides]}))
        charge(len(D)+len(clock.overrides)+len(score.guards))
        g=0
        for x in D:g=gcd(g,integer(x))
        if not g:return cls(D,0,(),(integer(score.weight(0)),))
        z=integer(score.reserve);E={}
        def change(c,v):
            # First reachable grid age >= raw cut. Combining coincident
            # cuts BEFORE removing zeros preserves exact cancellations.
            c=integer(c);q=(c-1)//g+1
            E[q]=integer(E.get(q,0)+v)
        for G,v in score.guards:
            t=integer(G.threshold);v=integer(v);charge(1)
            if G.op==0:
                if not t:z=integer(z+v)
                else:change(t,v)
                change(integer(t+1),-v)
            elif G.op==1:
                z=integer(z+v);change(integer(t+1),-v)
            elif G.op==2:
                if not t:z=integer(z+v)
                else:change(t,v)
            else:raise ValueError("actual decoded finite score guard")
        Q=[];W=[z];charge(len(E)*max(1,len(E).bit_length()))
        for c,v in sorted(E.items()):
            if not v:continue
            z=integer(z+v)
            if z<=0:raise ArithmeticError("actual positive score on all reachable ages")
            Q.append(c);W.append(z)
        return cls(D,g,tuple(Q),tuple(W))
    @property
    def cap(self):return self.cuts[-1]if self.cuts else 0
    @property
    def ids(self):return tuple(sorted(set(self.weights)))
    @property
    def named(self):
        return 32+nb(self.divisor)+sum(8+nb(x)for V in (self.increments,self.cuts,self.weights)for x in V)
    def step(self,d):
        if type(d)is not int or d<0:raise ValueError("actual nonnegative tick")
        j=bisect_right(self.increments,d)
        if not j or self.increments[j-1]!=d:raise ValueError("actual decoded tick alphabet")
        return 0 if not self.cap else min(self.cap,d//self.divisor)
    def at(self,a):
        if type(a)is not int or not 0<=a<=self.cap:raise ValueError("actual clipped relative age")
        return self.weights[bisect_right(self.cuts,a)]

class Quotient:
    """Positive multiplicities of actual typed donor pairs at each
    distinct recent birth stamp and at the absorbing tail.

    Fixed score-only consumer is an explicit irreversible admission
    contract. Before this route is chosen, the caller must instead
    retain its ordinary full-history/direct replay for occurrence or
    exact-age observers, or future edits of clock/cut semantics.

    check(work,prospective_named,stage) charges this object's logical
    payload and actual caller resident/other scratch; integer is its
    exact signed integer limb guard. Physical heap/AS is separate.
    Resource refusal in optional query aggregation falls back to
    streaming one actual target at a time, same quotient. A failed
    canonical commit poisons state, never publishes a guessed count.
    """
    def __init__(self,P,check,integer,*,owner_certified=False,scratch_bytes=None):
        if (not isinstance(P,Profile)or owner_certified is not True or
            scratch_bytes is not None and(type(scratch_bytes)is not int or scratch_bytes<0)):
            raise ValueError("actual fixed score-only age quotient admission")
        self.P=P;self.check=check;self.integer=integer;self.scratch_cap=scratch_bytes
        self.valid=True;self.reading=False;self.stats=Counter();self.peak=0;self.events=0;self.scratch=0
        self._reset();self._quote(0)
    def _reset(self):
        self.q=0;self.last=None;self.ids={};self.keys=[];self.targets=set()
        self.order=deque();self.buckets={};self.tail={};self.active_bins=0
        self.links=0;self.base=self.P.named+16+nb(max(0,self.P.cap-1))
    @property
    def named(self):return self.base
    def _quote(self,n,extra=0,kind="actual clipped relative position work"):
        self.check(n,self.base+self.scratch+extra,kind)
        self.peak=max(self.peak,self.base+self.scratch+extra)
    def _base(self,n):
        if n>0:self._quote(0,n,"actual canonical clipped age payload")
        self.base+=n
    def _scratch(self,n):
        if n<0:raise AssertionError("actual nonnegative query scratch growth")
        if self.scratch_cap is not None and self.scratch+n>self.scratch_cap:
            raise Refused("actual optional clipped-age aggregate bytes")
        self._quote(0,n,"actual optional clipped-age aggregate");self.scratch+=n
    @staticmethod
    def _paircost(k,n):return 24+sum(nb(i)for i in k)+nb(n)
    @staticmethod
    def _bucketcost(t):return 32+nb(t)
    def _key(self,k):
        if (type(k)is not tuple or len(k)!=2 or type(k[0])is not tuple or
            type(k[1])is not tuple or len(k[0])!=len(k[1])or not k[0]or
            any(type(t)is not int or t<0 for t in k[0])or any(type(w)is not bytes for w in k[1])):
            raise ValueError("actual typed raw donor key")
        self._quote(1+len(k[0]))
        if k not in self.ids:
            j=len(self.keys)
            self._base(16+nb(j)+sum(8+nb(t)+len(w)for t,w in zip(*k)))
            self.ids[k]=j;self.keys.append(k)
        return self.ids[k]
    def _add(self,D,k,n):
        self._quote(1);old=D.get(k,0);z=self.integer(old+n)
        if z<=0:raise ArithmeticError("actual positive pair multiplicity")
        if not old:self._base(self._paircost(k,z))
        else:self._base(nb(z)-nb(old))
        D[k]=z;return not old
    def _birth(self,s,t):
        if t not in self.targets:self._base(8+nb(t));self.targets.add(t)
        if not self.P.cap:self._add(self.tail,(s,t),1)
        else:
            # q is already actual before-birth phase. A birth at q
            # can share the latest cohort iff elapsed ticks were zero.
            D=self.buckets.get(self.q)
            if D is None:
                self._base(self._bucketcost(self.q));D={}
                self.buckets[self.q]=D;self.order.append(self.q)
            elif not self.order or self.order[-1]!=self.q:
                raise ArithmeticError("actual cyclic live-stamp injection")
            self.active_bins+=int(self._add(D,(s,t),1))
        n=self.integer(self.links+1);self._base(nb(n)-nb(self.links));self.links=n
        self.stats["births"]+=1
    def _age(self,stamp):
        if not self.P.cap:raise AssertionError("actual nonconstant age quotient")
        return (self.q-stamp)%self.P.cap
    def _advance(self,d):
        C=self.P.cap
        if not C or not d:return
        if not 0<d<=C:raise ValueError("actual clipped tick")
        # Chronological cohort order gives nonincreasing actual age.
        # Expire only the genuine crossed cohorts; no loop over missing
        # timestamp coordinates or intermediate tick values.
        while self.order:
            self._quote(1);s=self.order[0]
            if C-self._age(s)>d:break
            D=self.buckets[s]
            while D:
                self._quote(1);k,n=D.popitem()
                self._base(-self._paircost(k,n));self.active_bins-=1
                self._add(self.tail,k,n);self.stats["expired_pair_bins"]+=1
            self.order.popleft();del self.buckets[s];self._base(-self._bucketcost(s))
            self.stats["expired_cohorts"]+=1
        self.q=(self.q+d)%C
        if not self.order:
            # Gauge choice is irrelevant when every prior donor is tail.
            self.q=0
    def commit(self,key,increment,reset=False):
        if not self.valid or self.reading or self.scratch or type(reset)is not bool:
            raise ValueError("actual exclusive causal clipped-age commit")
        self._quote(1+len(self.P.increments).bit_length())
        d=self.P.step(self.integer(increment))
        try:
            self.events+=1
            if reset:
                # No future read observes the final pair write/tick.
                self.stats["resets"]+=1;self._reset();return
            if key is not None:
                t=self._key(key)
                if self.last is not None:self._birth(self.last,t)
                self.last=t
            self._advance(d)
            self.stats["max_active_cohorts"]=max(self.stats["max_active_cohorts"],len(self.order))
            self.stats["max_active_pair_bins"]=max(self.stats["max_active_pair_bins"],self.active_bins)
            self.stats["max_tail_pairs"]=max(self.stats["max_tail_pairs"],len(self.tail))
            self.stats["max_links"]=max(self.stats["max_links"],self.links)
        except BaseException:self.valid=False;raise
    def _classes(self,T):
        # Default is the ACTUAL fixed score. An alternative diagnostic
        # must depend only on that same emitted score class; it cannot
        # distinguish two ages the canonical profile already merged.
        if T is None:return None
        V=dict(T);self._quote(len(V))
        if set(V)!=set(self.P.ids)or any(type(n)is not int or n<0 for n in V.values())or not any(V.values()):
            raise ValueError("actual nonnegative same score-class diagnostic")
        for v in V.values():self.integer(v)
        return V
    def _rows(self,T):
        h=self.P.weights[-1];h=h if T is None else T[h]
        for k,n in self.tail.items():
            self._quote(1)
            if h:yield k,self.integer(h*n)
        for s in self.order:
            self._quote(1+len(self.P.cuts).bit_length())
            h=self.P.at(self._age(s));h=h if T is None else T[h]
            for k,n in self.buckets[s].items():
                self._quote(1)
                if h:yield k,self.integer(h*n)
    @staticmethod
    def _cost(t,a,b):return 24+nb(t)+nb(a)+nb(b)
    def _aggregate(self,T):
        D={};R=self._rows(T)
        try:
            for (s,t),n in R:
                m,z=D.get(t,(0,0));a=self.integer(m+n)if s==self.last else m;b=self.integer(z+n)
                d=self._cost(t,a,b)-(self._cost(t,m,z)if t in D else 0)
                if d>0:self._scratch(d)
                D[t]=(a,b)
            return D
        except BaseException:
            D.clear();self.scratch=0;raise
        finally:R.close()
    def _constant(self,T):
        # Exact no-histogram fallback: one target, one pair of positive
        # accumulator limbs, complete canonical rows. Distinct targets
        # own stable typed IDs until reset. No raw replay/archive needed.
        for t in self.targets:
            a=b=0;R=self._rows(T)
            try:
                for (s,u),n in R:
                    if u!=t:continue
                    m=self.integer(a+n)if s==self.last else a;z=self.integer(b+n)
                    self._quote(0,nb(m)+nb(z),"actual streaming target count accumulators")
                    a,b=m,z
                if b:yield self.keys[t],a,b
            finally:R.close()
    def weights(self,tickets=None,*,force=None):
        if not self.valid or self.reading or self.scratch or force not in(None,"aggregate","constant","direct"):
            raise ValueError("actual exclusive clipped-age weight read")
        T=self._classes(tickets);self.reading=True
        try:
            # No extra planning scan. Actual aggregate route visits each
            # live pair bin/tail pair once; if optional scratch refuses
            # before any output, complete target-wise fallback.
            if force in("constant","direct"):
                # Independent target-wise direct parity route.
                self.stats["constant_reads"]+=1;yield from self._constant(T);return
            try:D=self._aggregate(T)
            except Refused:
                if force=="aggregate":raise
                self.stats["aggregate_refused"]+=1;self.stats["constant_reads"]+=1
                yield from self._constant(T);return
            try:
                self.stats["aggregate_reads"]+=1
                for t,(a,b)in D.items():
                    if not 0<=a<=b:raise ArithmeticError("actual rooted submeasure")
                    yield self.keys[t],a,b
            finally:D.clear();self.scratch=0
        finally:self.reading=False
    def reset_cut(self):return self.last is None and not self.keys and not self.order and not self.tail
    def receipt(self):
        return dict(valid=self.valid,events=self.events,represented_occurrences=self.links,
                    active_time_buckets=len(self.order),active_pair_bins=self.active_bins,
                    tail_pairs=len(self.tail),targets=len(self.targets),keys=len(self.keys),
                    effective_score_cuts=len(self.P.cuts),effective_cap=self.P.cap,
                    tick_gcd=self.P.divisor,age_coordinate_bits=max(0,self.P.cap-1).bit_length(),
                    named=self.named,peak_named=self.peak,**dict(self.stats))

