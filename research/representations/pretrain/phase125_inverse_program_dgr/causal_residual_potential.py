"""Causal residual potentials for actual discrete learned operations.

Given a fixed positive deterministic old observer and the actual raw
suffix, compare two counterfactual states under OLD semantics. Local
operation effect quality is immediate log target ratio plus exact old
suffix difference. Candidate all-use sum telescopes only along the
ACTUAL candidate trajectory; old-trace aggregate is a proposal unless
fixed trajectory/nonoverlap is independently certified. No target is
fed as causal program input before its permitted stage.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from predictive_state_operations import ticks,Refused

@dataclass(frozen=True)
class Probability:
    """Actual positive directed target probability enclosure, NOT a
    guessed float. Identity token (if supplied) certifies exactly the
    same actual law atom, e.g. shared frozen DGR prefix target; equal
    interval endpoints alone do not prove equal non-point probabilities.
    """
    lo:F;hi:F;identity:object=None
    def __post_init__(self):
        if isinstance(self.lo,float)or isinstance(self.hi,float):raise ValueError('actual exact directed endpoints')
        a,b=F(self.lo),F(self.hi)
        if not 0<a<=b<=1:raise ValueError('positive directed target enclosure; refine if lower is zero')
        object.__setattr__(self,'lo',a);object.__setattr__(self,'hi',b)
        if self.identity is not None:hash(self.identity)

def probability(x):
    if isinstance(x,Probability):return x
    # Explicit interval ABI, never ordinary approximate float.
    if type(x)is tuple and len(x)==2:return Probability(*x)
    if isinstance(x,float):raise ValueError('directed interval or exact rational probability required')
    p=F(x);return Probability(p,p)

def same_probability(a,b):
    if a.identity is not None and a.identity==b.identity:
        if max(a.lo,b.lo)>min(a.hi,b.hi):raise ValueError('inconsistent directed enclosures of same actual atom')
        return True
    return a.lo==a.hi==b.lo==b.hi

def ratio_ticks(a,b,bits):
    a=probability(a);b=probability(b)
    if same_probability(a,b):return 0,0
    return ticks(a.lo/b.hi,bits)[0],ticks(a.hi/b.lo,bits)[1]

def mixture(base,heads,b=1):
    """Actual proper positive reserve and nonnegative directed native
    targets. heads=(integer ticket, target interval) for AVAILABLE
    arms only; native point target zero allowed. No hidden independence.
    """
    p=probability(base);l=b*p.lo;h=b*p.hi;z=b;unchanged=True
    if type(b)is not int or b<=0:raise ValueError('actual positive reserve ticket')
    for a,q in heads:
        if type(a)is not int or a<0:raise ValueError('actual nonnegative native ticket')
        if not a:continue
        if isinstance(q,Probability):x,y=q.lo,q.hi;eq=same_probability(p,q)
        elif type(q)is tuple and len(q)==2:
            if any(isinstance(v,float)for v in q):raise ValueError('actual directed native endpoints')
            x,y=map(F,q);eq=x==y==p.lo==p.hi
        else:
            if isinstance(q,float):raise ValueError('directed native score required')
            x=y=F(q);eq=x==p.lo==p.hi
        if not 0<=x<=y<=1:raise ValueError('actual proper native target interval')
        l+=a*x;h+=a*y;z+=a;unchanged=unchanged and eq
    return p if unchanged else Probability(l/z,h/z)

@dataclass(frozen=True)
class FixedUse:
    """Actual immutable observation-driven base prefix packet. Causal
    public input (pre/post permitted stage) and target score separate.
    The underlying frozen DGR/PST/native observer isn't cloned.
    """
    public:object
    observed:object
    base:Probability
    atom:object=None # stable actual frozen CP+source prefix identity (lazy view)
    def __post_init__(self):
        p=probability(self.base)
        if self.atom is not None:p=Probability(p.lo,p.hi,self.atom)
        elif p.identity is None and p.lo!=p.hi:p=Probability(p.lo,p.hi,object())
        object.__setattr__(self,'base',p)

class FixedBase:
    """Old fallback step on arbitrary PRIVATE overlay state, shared
    actual fixed-prefix base target interval. Default old transition
    caller supplies exact private state update (possibly identity).
    All baseline suffix probabilities are same-law atoms within event;
    only private state coalescence needs work, no base-state clone.
    """
    def __init__(self,transition=None):self.transition=transition
    def __call__(self,s,use):return (s if self.transition is None else self.transition(s,use.public,use.observed)),use.base

@dataclass(frozen=True)
class Difference:
    lo:int;hi:int;end:int;steps:int
    def reverse(self):return Difference(-self.hi,-self.lo,self.end,self.steps)

@dataclass(frozen=True)
class Residual:
    doc:int;start:int;end:int;lower:int;upper:int
    immediate:tuple;future:tuple
    exact_unchanged:bool=False

class Oracle:
    """Pure immutable OLD kernel (state,use)->(next_state,positive
    exact observed-target probability). Old kernel must be defined on
    all queried states (neutral projection/lift can supply it); full
    state equality/canonicalization must preserve future old law.
    Lazy synchronous counterfactual pair suffix comparison stops on
    true coalescence, with optional exact suffix memo. No arbitrary
    horizon truncation; direct streaming fallback when cache fills.
    Optional baseline lookup is a trusted actual same-source trace.
    Named cache records not physical state payload / integer limbs.
    """
    def __init__(self,docs,old_step,canonical,bits,work,cache_records=0,step_records=0,baseline=None,external_records=0):
        self.docs=tuple(docs)
        if any(iter(D)is D or not hasattr(D,'__len__')or not hasattr(D,'__getitem__')for D in self.docs):raise ValueError('immutable reusable random-access actual source views')
        if min(cache_records,step_records,external_records)<0 or type(bits)is not int or bits<2:raise ValueError('declared residual source resources')
        self.old=old_step;self.canon=canonical;self.bits=bits;self.W=work;self.cap=cache_records;self.step_cap=step_records;self.base=baseline;self.external=external_records
        self.C={};self.S={};self.hits=0;self.steps=0;self.queries=0;self.coalesced=0
    def named(self):return self.external+len(self.C)+len(self.S)
    def state(self,s):q=self.canon(s);hash(q);return q
    def step(self,d,i,s,extra=0):
        k=(d,i,s);self.W.charge(1,self.named()+extra,'residual_old_step_lookup')
        if k in self.S:return self.S[k]
        if self.base is not None:
            a,b,p=self.base(d,i)
            if s==a:
                return self.state(b),probability(p)
        z,p=self.old(s,self.docs[d][i]);z=self.state(z);p=probability(p);self.steps+=1
        if len(self.S)<self.step_cap and self.named()+extra+1<=self.W.rc:
            self.W.charge(0,self.named()+extra+1,'residual_step_cache');self.S[k]=(z,p)
        return z,p
    def lookup(self,k):
        q=self.C.get(k)
        if q is not None:return q
        d,i,a,b=k;q=self.C.get((d,i,b,a));return None if q is None else q.reverse()
    def compare(self,d,i,a,b,extra=0):
        """Directed log2 P_old(suffix|a)/P_old(suffix|b); exact
        chronological end of divergence (or actual document extent).
        Different old states yielding same probability on one byte
        are NOT coalesced until full canonical state equality.
        """
        if not 0<=d<len(self.docs)or not 0<=i<=len(self.docs[d]):raise ValueError('actual suffix extent')
        a=self.state(a);b=self.state(b);start=i;self.queries+=1;N=len(self.docs[d]);lo=hi=0;steps=0;path=[]
        if type(self.old)is FixedBase and self.old.transition is None:
            # Same actual observation-driven base law, immutable private
            # fallback state: no future likelihood difference; unequal
            # private states cannot coalesce before external reset.
            return Difference(0,0,i if a==b else N,0)
        while i<N and a!=b:
            k=(d,i,a,b);self.W.charge(1,self.named()+extra+len(path),'residual_pair_lookup');q=self.lookup(k)
            if q is not None:
                self.hits+=1;tail=q;break
            a1,p=self.step(d,i,a,extra+len(path));b1,q=self.step(d,i,b,extra+len(path));l,h=ratio_ticks(p,q,self.bits)
            lo+=l;hi+=h;steps+=1;i+=1
            if len(self.C)+len(path)<self.cap and self.named()+extra+len(path)+1<=self.W.rc:path.append((k,l,h))
            a,b=a1,b1
        else:
            tail=Difference(0,0,i,0)
            if a==b:self.coalesced+=1
        out=Difference(lo+tail.lo,hi+tail.hi,tail.end,steps+tail.steps)
        # Store exact suffixes only for the retained consecutive path
        # prefix. If suffix path overflowed, subtracting prefix from
        # total directed tick sums is exact on the INTEGER intervals
        # accumulated here (not interval subtraction of unknown logs).
        # Every skipped step is already part of out.
        l=out.lo;h=out.hi;n=out.steps
        for k,x,y in path:
            if k not in self.C and len(self.C)<self.cap:
                self.W.charge(1,self.named()+extra+len(path),'residual_pair_cache');self.C[k]=Difference(l,h,out.end,n)
            l-=x;h-=y;n-=1
        return out
    def local(self,d,i,state,new_p,new_state,old=None,extra=0):
        """One changed local semantics at actual use, then OLD suffix.
        Exact total one-use gain; useful residual demand for future
        memory effects, not just immediate target prediction."""
        s=self.state(state);z=self.state(new_state);q=probability(new_p)
        if not 0<=d<len(self.docs)or not 0<=i<len(self.docs[d]):raise ValueError('actual local candidate extent')
        t,p=self.step(d,i,s,extra)if old is None else old;t=self.state(t);p=probability(p)
        if z==t and same_probability(q,p):return Residual(d,i,i+1,0,0,(0,0),(0,0),True)
        l,h=ratio_ticks(q,p,self.bits);r=self.compare(d,i+1,z,t,extra)
        return Residual(d,i,r.end,l+r.lo,h+r.hi,(l,h),(r.lo,r.hi))
    def block(self,d,i,state,control,fragment_step,extra=0):
        """Actual causal multi-step JOINT writer/read/program fragment,
        not a supplied target length. fragment_step(control,state,use)
        returns (new_control,new_state,proper_target,done) after actual
        byte. Old reference advances on same bytes; after actual done
        or external document end, ordinary old fallback to coalescence.
        For base-only old law independent private state, future gain
        comes from predictive operations INSIDE the new fragment, not
        a spurious suffix credit for a silent new write."""
        if not 0<=d<len(self.docs)or not 0<=i<len(self.docs[d]):raise ValueError('actual fragment onset')
        a=b=self.state(state);start=i;l=h=0;N=len(self.docs[d]);same=True
        while i<N:
            t,p=self.step(d,i,a,extra);control,z,q,done=fragment_step(control,b,self.docs[d][i]);z=self.state(z);q=probability(q)
            if type(done)is not bool:raise ValueError('actual causal stop flag')
            x,y=ratio_ticks(q,p,self.bits);l+=x;h+=y;i+=1;same=bool(same and z==t and same_probability(q,p));a,b=t,z
            if done:break
        r=self.compare(d,i,b,a,extra)
        return Residual(d,start,r.end,l+r.lo,h+r.hi,(l,h),(r.lo,r.hi),same and i==start+1)
    def report(self):return dict(queries=self.queries,old_step_calls=self.steps,pair_hits=self.hits,coalesced_queries=self.coalesced,pair_cache=len(self.C),step_cache=len(self.S),named=self.named())

@dataclass(frozen=True)
class Site:
    doc:int;index:int;context:object;state:object;old:tuple

class Panel:
    """Actual causal contexts extracted from old source visits, finite
    offered local *semantic outcomes*. The installed apply_outcome
    callback executes the actual candidate local step on this site
    (can jointly replace several suboperations/normalizer/effects).
    `context(state, public(use))` receives only the allowed causal
    stage input; raw target/future never enter reusable program args.
    Stage contract is trusted by the caller, not automatic from data.
    Source reward is explicitly old-trajectory proposal for dynamics.
    """
    def __init__(self,O,initial,public,context,apply_outcome,admit=None,outcome_records=0):
        self.O=O;self.initial=initial;self.public=public;self.context=context;self.apply=apply_outcome;self.admit=admit;self.cap=outcome_records;self.C={}
        if outcome_records<0:raise ValueError('optional outcome cache')
    def sites(self):
        for d,D in enumerate(self.O.docs):
            s=self.O.state(self.initial(d))
            for i,use in enumerate(D):
                old=self.O.step(d,i,s,len(self.C));x=self.context(s,self.public(use));hash(x)
                k=Site(d,i,x,s,old)
                if self.admit is None or self.admit(k):yield k
                s=old[0]
    def reward(self,site,outcome):
        """Same exact outcome can be queried from sparse inverse joins.
        Outcome IDs semantics actual installed local program, not gold
        target label. Unknown/unsupported outcome raises explicit
        refusal or invalid-program (never silently reward zero)."""
        key=(site.doc,site.index,outcome);hash(key);q=self.C.get(key)
        if q is not None:return q
        z,p=self.apply(site.state,self.O.docs[site.doc][site.index],outcome)
        q=self.O.local(site.doc,site.index,site.state,p,z,site.old,len(self.C))
        if len(self.C)<self.cap and self.O.named()+len(self.C)+1<=self.O.W.rc:
            self.O.W.charge(0,self.O.named()+len(self.C)+1,'residual_outcome_cache');self.C[key]=q
        return q
    def demand(self,site,outcomes):
        return tuple((v,self.reward(site,v))for v in dict.fromkeys(outcomes))


class BlockPanel(Panel):
    """Same causal source site ABI; apply_outcome(state, causal_context,
    outcome) returns (initial_control, actual proper fragment_step), or
    None for actual no-op. Outcome may be a shared multi-root program.
    Fragment consumes its own causal events, no observed target span
    supplied to deployment; full per-outcome source execution charged.
    """
    def reward(self,site,outcome):
        key=(site.doc,site.index,outcome);hash(key);q=self.C.get(key)
        if q is not None:return q
        X=self.apply(site.state,site.context,outcome)
        if X is None:q=Residual(site.doc,site.index,site.index+1,0,0,(0,0),(0,0),True)
        else:
            c,step=X;q=self.O.block(site.doc,site.index,site.state,c,step,len(self.C))
        if len(self.C)<self.cap and self.O.named()+len(self.C)+1<=self.O.W.rc:
            self.O.W.charge(0,self.O.named()+len(self.C)+1,'residual_fragment_outcome_cache');self.C[key]=q
        return q


def disjoint_residuals(rows):
    """Exact additive gain certificate IF independently known actual
    candidate differs from old only at these local use sites, AND its
    same local outcomes occur there. Coalescence end from exact old
    pair replay. No independence from old-trace score alone; if
    simultaneous changes overlap, this shortcut is NOT valid."""
    A=tuple(sorted(rows,key=lambda r:(r.doc,r.start)));last=None;l=h=0
    for r in A:
        if r.end<=r.start:raise ValueError('actual changed-use interval')
        if last is not None and r.doc==last.doc and r.start<last.end:return None
        l+=r.lower;h+=r.upper;last=r
    return l,h


def telescoped(O,old_initial,new_initial,new_step):
    """Exact full ACTUAL candidate-trajectory residual enclosure.
    Different reset states add actual old suffix ratio; terminal
    suffix potential zero. Unchanged semantic action on a candidate
    state gives exactly zero residual. Does not claim cheaper than
    ordinary all-use score on arbitrary states; use for proof/proposal
    or where shared suffix caches actually amortize."""
    lo=hi=changed=0
    for d,D in enumerate(O.docs):
        s=O.state(new_initial(d));t=O.state(old_initial(d));R=O.compare(d,0,s,t);lo+=R.lo;hi+=R.hi
        for i,use in enumerate(D):
            z,p=new_step(s,use);r=O.local(d,i,s,p,z);lo+=r.lower;hi+=r.upper;changed+=not r.exact_unchanged;s=O.state(z)
    return lo,hi,changed
