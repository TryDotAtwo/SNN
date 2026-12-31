"""Relational state patch certificates for exact causal all-use edits.

For arbitrary sparse typed state maps, full state equality is stronger
than needed. A pure step(event,StateAccess,ParamAccess)->exact weight
reads/writes explicit state keys and tied parameters; every shape,
absence, dispatch, search and iteration dependency MUST be tracked.
snapshot() tracks whole state. Different dormant fields may survive
unchanged. A certificate stores incoming read-before-write guards,
parameter guards, final last-write patch, ordered exact score.

Composition substitutes first-stage writes into second-stage state
guards; checks overwritten values, removes their incoming constraints,
unions remaining guards, last writes win. Whole-state observations are
tracked by exact equality modulo overwritten keys, arbitrary state
domain allowed. No unsound projection from observed sparsity.
"""
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict
from dynamic_edit_compiler import ABSENT,Menu,choose_route
from causal_transition_delta import Access,Kernel,Monoid,Score
from causal_segment_compiler import Grammar
from reward_transducer_search import Meter,Refuse

class State:
    """Reference immutable hashable map; ABSENT means deleted/unbound.
    Actual runtime may replace with exact persistent structural map.
    Typed values, aliases and metadata must all be represented if used.
    """
    __slots__=('D','items','H')
    def __init__(self,D=()):
        t={k:v for k,v in dict(D).items()if v is not ABSENT};object.__setattr__(self,'items',frozenset(t.items()));object.__setattr__(self,'D',MappingProxyType(t));object.__setattr__(self,'H',hash(self.items))
    def __setattr__(self,k,v):raise TypeError('immutable source state')
    def get(self,k):return self.D.get(k,ABSENT)
    def apply(self,P,meter):
        if not P:return self
        # Reference copy/patch cost explicitly named (actual byte/limb
        # costs separate). Persistent maps can change this implementation.
        meter.charge(len(self.D)+len(P));D=dict(self.D)
        for k,v in P:
            if v is ABSENT:D.pop(k,None)
            else:D[k]=v
        return State(D)
    def masked_equal(self,other,ignore,meter):
        if self is other:return True
        meter.charge(len(self.D)+len(other.D))
        # Includes arbitrary extra keys / ABSENT outside ignored set.
        return all(k in ignore or other.get(k)==v for k,v in self.items)and all(k in ignore or self.get(k)==v for k,v in other.items)
    def __hash__(self):return self.H
    def __eq__(self,other):return isinstance(other,State)and self.items==other.items
    def __len__(self):return len(self.D)

@dataclass(frozen=True)
class Whole:
    expected:object
    ignore:frozenset=frozenset()
class StateAccess:
    def __init__(self,s,meter,capture=True,cap=None):
        self._s=s;self.meter=meter;self._p={};self._r={}if capture else None;self._whole=[];self.cap=cap
    def _limit(self):
        if self._r is not None and self.cap is not None and len(self._r)+len(self._p)+len(self._whole)>self.cap:
            self._r=None;self._whole=[] # no partial certificate
    def __call__(self,k):
        self.meter.charge()
        if k in self._p:return self._p[k]
        v=self._s.get(k)
        if self._r is not None:self._r[k]=v;self._limit()
        return v
    def set(self,k,v):
        self.meter.charge();hash(k);hash(v);self._p[k]=v;self._limit()
    def delete(self,k):self.set(k,ABSENT)
    def snapshot(self):
        """Any arbitrary state/shape/iteration operation can use this
        exact whole-state read, with state after current local writes.
        Previous local writes are known, so prior incoming fields they
        overwrite need not be constrained.
        """
        self.meter.charge()
        if self._r is not None:self._whole.append(Whole(self._s,frozenset(self._p)));self._limit()
        return self._s.apply(tuple(self._p.items()),self.meter)
    def finish(self):return self._s.apply(tuple(self._p.items()),self.meter)
    def charge(self,n):self.meter.charge(n)

@dataclass(frozen=True)
class Certificate:
    state_reads:frozenset
    whole:tuple
    params:frozenset
    writes:frozenset
    weight:object
    @property
    def records(self):
        return 1+len(self.state_reads)+len(self.params)+len(self.writes)+sum(1+len(g.ignore)for g in self.whole)
    def holds_state(self,s,meter):
        for k,v in self.state_reads:
            meter.charge()
            if s.get(k)!=v:return False
        return all(s.masked_equal(g.expected,g.ignore,meter)for g in self.whole)
    def holds_params(self,get,meter):
        for k,v in self.params:
            meter.charge()
            if get(k)!=v:return False
        return True
    def apply(self,s,meter):return s.apply(self.writes,meter)

class Incompatible(ValueError):pass

def merge(A,B,meter):
    X=dict(A);meter.charge(len(A)+len(B))
    for k,v in B:
        if k in X and X[k]!=v:raise Incompatible('conflicting exact guards')
        X[k]=v
    return frozenset(X.items())

def compose(A,B,M,meter):
    """Exact transfer composition whenever actual joint guard feasible.
    Some inconsistent whole-guard intersections may remain represented
    (empty domain, harmless); do not assert nonemptiness from this codec.
    """
    P=dict(A.writes);meter.charge(len(P));R=[]
    for k,v in B.state_reads:
        meter.charge()
        if k not in P:R.append((k,v))
        elif P[k]!=v:raise Incompatible('overwritten state guard')
    S=merge(A.state_reads,R,meter);Q=list(A.whole)
    for g in B.whole:
        # Previous output x⊕P must equal g.expected outside g.ignore.
        for k,v in P.items():
            meter.charge()
            if k not in g.ignore and g.expected.get(k)!=v:raise Incompatible('overwritten whole-state guard')
        Q.append(Whole(g.expected,g.ignore|frozenset(P)))
    U=merge(A.params,B.params,meter)
    meter.charge(len(B.writes));P.update(B.writes)
    w=M.mul(A.weight,B.weight,meter)
    return Certificate(S,tuple(dict.fromkeys(Q)),U,frozenset(P.items()),w)

@dataclass(frozen=True)
class Effect:
    end:object
    weight:object
    certificate:Certificate|None
    work:int # actual representative direct named work (state copy charged)

class PatchKernel:
    """All state dependencies through StateAccess, all tied parameter
    dependencies through ParamAccess. User step may choose dynamic
    typed key/address, shape, arbitrary operation implementation; whole
    state snapshot is general fallback, not approximate state equivalence.
    """
    def __init__(self,step,monoid=Monoid(),state_factory=State,source_token=None):
        self.step=step;self.M=monoid;self.factory=state_factory;self.source_token=source_token
    def initial(self,s):
        z=s if hasattr(s,'masked_equal')and hasattr(s,'apply')else self.factory(s);hash(z);return z
    def run(self,s,event,get,meter,capture=True,cap=None):
        start=meter.work;meter.charge();P=Access(get,meter,capture,cap);A=StateAccess(s,meter,capture,cap)
        w=self.step(event,A,P);hash(w)
        if not self.M.check(w):raise ValueError('actual nonnegative law factor')
        z=A.finish();hash(z);C=None
        if A._r is not None and P.reads is not None:
            q=Certificate(frozenset(A._r.items()),tuple(dict.fromkeys(A._whole)),frozenset(P.reads.items()),frozenset(A._p.items()),w)
            if cap is None or q.records<=cap:C=q
        return Effect(z,w,C,meter.work-start+1)
    def as_kernel(self):
        """Same actual model for full-state coalescent/segment/direct ABI."""
        def run(s,e,p):
            A=StateAccess(s,p.meter,False);w=self.step(e,A,p);return A.finish(),w
        return Kernel(run,self.M,self.initial,self.source_token)

class Bank:
    """Optional source SLP cache by PARTIAL semantic state guards, not
    exact input state. Cached certificate applies patch to actual state,
    preserving arbitrary dormant fields. Exact local full-state memo and
    direct reference fallback. No arbitrary guard-count speed promise.
    """
    def __init__(self,G,K,cache_records):
        if cache_records<0:raise ValueError('named optional cache')
        self.G=G;self.K=K;self.cap=cache_records;self.C=defaultdict(dict);self.records=0
    def room(self,n,R):return self.records+n<=self.cap and R.named()+n<=R.meter.records
    def add(self,node,C,direct_work,R):
        if C is None:return
        D=self.C.get(node,{});R.meter.charge()
        if C in D:return
        n=C.records+int(not D)
        if not self.room(n,R):return
        R.meter.charge(0,R.named()+n);self.C[node][C]=direct_work;self.records+=n
    def clear(self):self.C.clear();self.records=0

class Run:
    def __init__(self,B,menu,initial,meter,external_records=0):
        self.B=B;self.K=B.K;self.G=B.G;self.M=menu;self.initial=tuple(self.K.initial(s)for s in initial);self.meter=meter;self.ext=external_records
        if len(self.initial)!=len(self.G.roots):raise ValueError('actual document resets')
        self.local={};self.pmask={};self.stat=defaultdict(int);meter.charge(0,self.named())
    def named(self):return self.ext+self.G.records+self.B.records+self.M.records+len(self.local)+len(self.pmask)
    def _params(self,C,i):
        m=self.pmask.get(C.params)
        if m is not None:self.meter.charge();return bool(m&(1<<i))
        if self.named()+1<=self.meter.records:
            m=self.M.all
            for k,v in C.params:self.meter.charge();m&=self.M.equal_mask(k,v)
            self.pmask[C.params]=m;self.meter.charge(0,self.named());return bool(m&(1<<i))
        return C.holds_params(lambda k:self.M.get(i,k),self.meter)
    def direct(self,b,s,i):
        p=self.K.M.unit;w=0
        for e in self.G.events(b):
            q=self.K.run(s,e,lambda k:self.M.get(i,k),self.meter,False)
            p=self.K.M.mul(p,q.weight,self.meter);s=q.end;w+=q.work;self.stat['steps']+=1
        return Effect(s,p,None,w)
    def eval(self,b,s,i,guarded=True):
        self.meter.charge();key=(b,s);q=self.local.get(key)
        if q is not None:self.stat['skipped']+=self.G.length[b];self.stat['local_hits']+=1;return q
        if guarded:
            C=self.B.C.get(b,{})
            # Same named direct minimum lower; optional too-large bank
            # scan deferred, no candidate or semantic exclusion.
            for q,w in C.items() if len(C)<=2*self.G.length[b] else ():
                self.meter.charge();self.stat['patch_tests']+=1
                if self._params(q,i) and q.holds_state(s,self.meter):
                    start=self.meter.work;z=q.apply(s,self.meter);p=Effect(z,q.weight,q,w)
                    self.stat['skipped']+=self.G.length[b];self.stat['patch_hits']+=1;self.stat['patch_apply_work']+=self.meter.work-start
                    self.keep(key,p);return p
        x=self.G.nodes[b]
        from causal_segment_compiler import Leaf
        if isinstance(x,Leaf):
            cap=max(0,min(self.B.cap-self.B.records,self.meter.records-self.named()))
            q=self.K.run(s,x.event,lambda k:self.M.get(i,k),self.meter,guarded,cap);self.stat['steps']+=1
        else:
            a=self.eval(x.left,s,i,guarded);d=self.eval(x.right,a.end,i,guarded);C=None
            # Upper on actual composed record count: each whole guard
            # from second can gain all first written keys in ignored set.
            if guarded and a.certificate is not None and d.certificate is not None:
                A=a.certificate;B=d.certificate;upper=A.records+B.records+len(A.writes)*len(B.whole)
                if self.B.room(upper,self):
                    C=compose(A,B,self.K.M,self.meter)
            w=C.weight if C is not None else self.K.M.mul(a.weight,d.weight,self.meter)
            q=Effect(d.end,w,C,a.work+d.work)
        if guarded:self.B.add(b,q.certificate,q.work,self)
        self.keep(key,q);return q
    def keep(self,key,q):
        if self.named()+1<=self.meter.records:self.local[key]=q;self.meter.charge(0,self.named())
    def score(self,i,route='auto',quoted_costs=None,quoted_memory=None,route_memory_budget=None):
        if route=='auto':
            if quoted_costs is None:route='direct'
            else:
                if quoted_memory is None:raise ValueError('same actual route memory units')
                r=choose_route(quoted_costs[0],quoted_costs[1],quoted_memory[0],quoted_memory[1],self.meter.records if route_memory_budget is None else route_memory_budget)
                if r=='refuse':raise Refuse('actual route memory envelope')
                route='guarded'if r=='compiled'else'direct'
        if route not in ('guarded','local','direct')or not 0<=i<self.M.n:raise ValueError('actual route/candidate')
        self.local.clear();S=dict(self.stat);start=self.meter.work;p=self.K.M.unit;Z=[]
        try:
            for b,s in zip(self.G.roots,self.initial):
                q=Effect(s,self.K.M.unit,None,0)if b is None else self.direct(b,s,i)if route=='direct'else self.eval(b,s,i,route=='guarded')
                Z.append(q.end);p=self.K.M.mul(p,q.weight,self.meter)
        except RecursionError as e:raise Refuse('reference recursion; direct expansion available')from e
        A={k:v-S.get(k,0)for k,v in self.stat.items()};n=A.get('steps',0);m=A.get('skipped',0)
        if n+m!=self.G.n:raise AssertionError('actual source coverage')
        return Score(p,tuple(Z),n,m,0,route,self.meter.work-start,A)

