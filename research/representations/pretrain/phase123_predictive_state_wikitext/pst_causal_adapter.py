"""One exact source scoring adapter for actual PST1 physical models.

Uses predictive_state_operations.Model/Row/Tape/ticks unchanged.
No fitting, no new model/codec/normalizer. All public atoms from the
same immutable Tape; old state reference is actual incumbent source
trace, not semantic labels. Candidate CP decoded by actual Model.read;
full acceptance authority remains Tape.score on that decoded CP.

Strong incumbent trajectory certificate: if changed tied parameter cells
do not touch any actual old ACTION read (including absent prefix guards),
private trajectory identical. Score changed row laws by actual grouped
(old state, frozen leaf, observed byte) exposures, same integer ticks.
Optional effective-arc equality check is stronger but charged.

Divergent trajectory: existing TransferBank/Tape.score remain ordinary
fallback. Generic exact coalescence Ledger optional only if real quoted
full cost justifies it; no competing map optimizer. Scalar private PST
state has no dormant map fields, so sparse state patch route omitted.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from types import MappingProxyType
from dynamic_edit_compiler import ABSENT,choose_route
from causal_transition_delta import Kernel,Monoid,Ledger
from reward_transducer_search import uv,Refuse
from predictive_state_operations import Model,Row,Tape,Work,Refused,ticks,exposures,row_gain

MODE=('mode',)
DEFAULT=('default',)
def row_key(s):return ('row',s)
def dispatch_key(g):return ('dispatch',g)
def map_key(r,s):return ('map',r,s)

def action(leaf,c,s,access):
    """Actual longest-prefix dispatch and shared state-specific map
    cell. Missing longer prefixes are semantic dependencies."""
    mode=access(MODE)
    key=uv(leaf)+bytes([c])if mode==0 else bytes([c])+uv(leaf)
    r=ABSENT
    for n in range(len(key),0,-1):
        r=access(dispatch_key(key[:n]))
        if r is not ABSENT:break
    if r is ABSENT:r=access(DEFAULT)
    t=access(map_key(r,s))
    if t is ABSENT:raise ValueError('decoded proper PST state/action')
    return t

def cells(M,work=None,records=0):
    """Training parameter view; physical CP remains actual PST1 wire."""
    D={MODE:M.mode,DEFAULT:M.default}
    for s,r in enumerate(M.rows):
        if work is not None:work.charge(1,records+len(D)+1,'pst_delta_cell_view')
        D[row_key(s)]=r
    for g,r in M.dispatch.items():
        if work is not None:work.charge(1,records+len(D)+1,'pst_delta_cell_view')
        D[dispatch_key(g)]=r
    for r,f in enumerate(M.ops):
        for s,t in enumerate(f):
            if work is not None:work.charge(1,records+len(D)+1,'pst_delta_cell_view')
            D[map_key(r,s)]=t
    return D

def edits(old,new,work=None,records=0):
    """Exact sparse decoded structural field difference, even append,
    deletion, code relabeling, changed public key order or K. No actual
    source-dependent renumbering or semantic equivalence assumption."""
    if old.base!=new.base:raise ValueError('same immutable public base')
    E={}
    def offer(k,a,b):
        if work is not None:work.charge(1,records+len(E),'pst_delta_cell_compare')
        if a!=b:
            if work is not None:work.charge(0,records+len(E)+1,'pst_delta_edit_retention')
            E[k]=b
    offer(MODE,old.mode,new.mode);offer(DEFAULT,old.default,new.default)
    if old.rows!=new.rows:
        for s in range(max(old.K,new.K)):
            offer(row_key(s),old.rows[s]if s<old.K else ABSENT,new.rows[s]if s<new.K else ABSENT)
    if old.dispatch!=new.dispatch:
        for g in old.dispatch.keys()|new.dispatch.keys():offer(dispatch_key(g),old.dispatch.get(g,ABSENT),new.dispatch.get(g,ABSENT))
    if old.ops!=new.ops:
        for r in range(max(len(old.ops),len(new.ops))):
            a=old.ops[r]if r<len(old.ops)else();b=new.ops[r]if r<len(new.ops)else()
            if a==b:continue
            for s in range(max(len(a),len(b))):offer(map_key(r,s),a[s]if s<len(a)else ABSENT,b[s]if s<len(b)else ABSENT)
    return E

LOG=Monoid((0,0),lambda a,b:(a[0]+b[0],a[1]+b[1]),lambda a:type(a)is tuple and len(a)==2 and type(a[0])is int and type(a[1])is int and a[0]<=a[1])

class Bridge:
    """Same actual PST Work object; no reset of sunk work/deadline.
    records opportunity includes already retained external named input.
    Named not RSS/limb/physical allocation bound."""
    def __init__(self,W,external):
        self.W=W;self.external=external
        if external>W.rc:raise Refused('actual shared named retention')
        self.records=W.rc-external;self.cap=W.cap
    @property
    def work(self):return self.W.n
    @property
    def peak(self):return self.W.peak
    def charge(self,n=1,records=0):self.W.charge(n,self.external+records,'pst_generic_causal_delta')

@dataclass(frozen=True)
class Result:
    raw_lo:int
    raw_hi:int
    fee:int # actual integer log tick fee
    paid_lo:int
    paid_hi:int
    route:str
    work:int
    details:dict

class Adapter:
    """Immutable Tape+incumbent+tick precision binding. Optional trace
    is trusted internal Tape.trace(old) result for same exact source
    (not arbitrary supplied labels). prepare_groups can consume the
    already-needed old trace. prepare_delta optional extra source pass,
    charged honestly; do not default to it on specialized PST path.

    external_records includes other live source work, e.g. TransferBank;
    own tape base exposure records accounted below. Caller owns actual
    physical resource budget and same-unit cost quotes.
    """
    def __init__(self,tape,old,bits,work,old_cp=None,trace=None,external_records=0):
        if tape.base!=old.base or type(bits)is not int or bits<1 or external_records<0:raise ValueError('actual PST scorer binding')
        self.T=tape;self.old=old;self.bits=bits;self.W=work;self.ext=external_records+tape.N+len(tape.P);self.work0=work.n
        cp=old.wire(work)
        if old_cp is not None and bytes(old_cp)!=cp:raise ValueError('actual incumbent CP identity')
        self.cp=cp
        self.Q=trace
        if trace is not None:self._validate_trace(trace)
        self.H=None;self.guards=None;self.groups_records=0;self.delta=None;self.delta_external=0
        self.group_prep_work=0;self.delta_prep_work=0
    def _validate_trace(self,Q):
        if len(Q)!=len(self.T.docs)or any(len(S)!=len(D)or any(not 0<=s<self.old.K for s in S)for S,D in zip(Q,self.T.docs)):raise ValueError('actual incumbent trace extent')
    def trace(self):
        if self.Q is None:
            self.W.charge(0,self.resident()+self.T.N,'pst_adapter_trace_admission')
            self.Q=self.T.trace(self.old,self.W)
        return self.Q
    def resident(self):
        return self.ext+(self.T.N if self.Q is not None else 0)+self.groups_records+self.delta_external+(0 if self.delta is None else self.delta.records+self.delta.index_records)
    def prepare_groups(self,trace=None):
        """Exact old-state/source atom groups and actual action-read
        support. No corpus-derived semantic labels. Groups alone need
        no generic source replay or all-state transfer table."""
        if self.H is not None:return True
        start=self.W.n
        Q=self.trace()if trace is None else trace;self._validate_trace(Q)
        # State-indexed counters; actual distinct (s,l,c) records.
        H=[Counter()for _ in self.old.rows];gcount=len(H);G=set()
        ext=self.resident()+ (0 if Q is self.Q else self.T.N)
        if ext+gcount>self.W.rc:return False
        try:
            for D,S in zip(self.T.docs,Q):
                for atom,s in zip(D,S):
                    self.W.charge(1,ext+gcount,'pst_group_incumbent_exposures')
                    if atom not in H[s]:
                        gcount+=1
                        if ext+gcount>self.W.rc:return False
                    H[s][atom]+=1
            for s,A in enumerate(H):
                for l,c in A:
                    key=self.old.key(l,c);r=ABSENT
                    # Exact dispatch guard, including all consulted absent prefixes.
                    K=[MODE]
                    for n in range(len(key),0,-1):
                        g=key[:n];K.append(dispatch_key(g))
                        if g in self.old.dispatch:r=self.old.dispatch[g];break
                    if r is ABSENT:K.append(DEFAULT);r=self.old.default
                    K.append(map_key(r,s))
                    self.W.charge(1+len(K),ext+gcount+len(G),'pst_group_action_guards')
                    for k in K:
                        if k not in G:
                            if ext+gcount+len(G)+1>self.W.rc:return False
                            G.add(k)
        except MemoryError:
            self.W.stats['pst_group_optional_allocation_refusal']+=1;return False
        self.H=tuple(H);self.guards=frozenset(G);self.groups_records=gcount+len(G)
        self.group_prep_work=self.W.n-start;return True
    def drop_trace(self):
        """Only owned reference released; caller-held trace not freed."""
        self.Q=None
    def prepare_delta(self,cache_records=None,index=True,tick_cache_records=0):
        """Optional exact generic compiler on actual PST source. Requires
        real predicted reuse; fixed-public TransferBank usually stronger.
        Source prep, duplicated old score work and retained traces charged.
        """
        if self.delta is not None:return True
        if tick_cache_records<0:raise ValueError('actual named tick cache')
        start=self.W.n;Q=self.trace();ext=self.resident()
        # Actual source event triples plus effective incumbent cells;
        # reserve tick dictionary capacity before old replay.
        vcount=2+self.old.K+len(self.old.dispatch)+sum(map(len,self.old.ops))
        need=self.T.N+vcount+tick_cache_records
        if ext+need>self.W.rc:return False
        base=cells(self.old,self.W,ext);docs=[]
        for D,S in zip(self.T.docs,Q):
            A=[]
            for (l,c),s in zip(D,S):
                self.W.charge(1,ext+need,'pst_causal_public_reference_atoms');A.append((l,c,s))
            docs.append(tuple(A))
        docs=tuple(docs);cache={};T=self.T;old=self.old;bits=self.bits
        def step(s,event,p):
            l,c,s0=event;r=p(row_key(s))
            if r is ABSENT:raise ValueError('decoded actual state row')
            # Exact original PST probability and directed ticks on the
            # SAME raw byte, old reference state external to candidate.
            a=old.rows[s0];key=(r,a,l,c)
            p.charge()
            w=cache.get(key)
            if w is None:
                B=T.P[l,c];w=ticks(r.prob(B,c)/a.prob(B,c),bits)
                if len(cache)<tick_cache_records:cache[key]=w
            return action(l,c,s,p),w
        B=Bridge(self.W,ext+need);K=Kernel(step,LOG,source_token=(id(T),self.cp,self.bits))
        try:L=Ledger(K,docs,(0,)*len(docs),base,B,cache_records)
        except MemoryError:
            self.W.stats['pst_delta_optional_allocation_refusal']+=1;return False
        if L.old_score!=(0,0):raise AssertionError('incumbent exact score identity')
        if index and L.retaining:
            try:L.build_index(B,cache_records)
            except MemoryError:self.W.stats['pst_delta_index_optional_allocation_refusal']+=1
        if not L.retaining:return False
        self.delta=L;self.delta_external=need;self.delta_prep_work=self.W.n-start
        return True
    def _same_trajectory(self,N,E=None,effective=False):
        if self.H is None:return False
        if E is not None:
            self.W.charge(len(E),self.resident(),'pst_trajectory_guard_check')
            if self.guards.isdisjoint(E):return True
        if not effective:return False
        # Stronger exact (not optimistic) counterexample check at every
        # ACTUAL old visited state/atom. No future-state assumptions.
        for s,H in enumerate(self.H):
            for l,c in H:
                self.W.charge(1,self.resident(),'pst_effective_visited_arc_check')
                if s>=N.K or N.action(N.key(l,c))[s]!=self.old.action(self.old.key(l,c))[s]:return False
        return True
    def _group_score(self,N):
        lo=hi=groups=0
        for s,H in enumerate(self.H):
            if not H:continue
            if s>=N.K:raise ValueError('same actual trajectory')
            if N.rows[s]==self.old.rows[s]:continue
            self.W.charge(0,self.resident()+len(H),'pst_actual_row_exposure_temp')
            A=exposures(H,self.T.P,self.old.rows[s],self.W)
            a,b=row_gain(A,N.rows[s],bits=self.bits,work=self.W);lo+=a;hi+=b;groups+=len(H)
        return lo,hi,groups
    def score_model(self,N,route='auto',quoted_costs=None,quoted_memory=None,route_memory_budget=None):
        """Raw gain directed ticks only. 'auto': exact unchanged/cheap
        grouped route if certified; otherwise specialized Tape.score.
        'effective': charged stronger visited-arc proof then fallback.
        'delta': explicit generic coalescence on the very same PST law.
        Caller may quote real complete delta vs direct cost/memory
        intervals; no speculative speed claim or implicit new fitting.
        """
        if N.base!=self.T.base:raise ValueError('same frozen public base')
        if route not in ('auto','direct','groups','effective','delta'):raise ValueError('actual score route')
        E=None;start=self.W.n
        # Compare actual offered decoded cell count against the direct
        # named lower before optional general view diff. The caller may
        # force a route with real measured wall/cost justification.
        code_bound=2+max(self.old.K,N.K)+len(self.old.dispatch)+len(N.dispatch)+sum(map(len,self.old.ops))+sum(map(len,N.ops))
        if route=='auto'and quoted_costs is None and self.H is not None and 2*code_bound>self.T.N:
            a,b=self.T.score(self.old,N,self.bits,self.W);return a,b,'PST direct (optional code view too costly)',{}
        if route!='direct'and(self.H is not None or self.delta is not None and (route=='delta'or quoted_costs is not None)):
            E=edits(self.old,N,self.W,self.resident())
            if not E:return 0,0,'exact identical decoded fields',{}
        if route in ('auto','groups','effective')and self.H is not None:
            same=self._same_trajectory(N,E,route=='effective')
            if same:
                changed=sum(len(H)for s,H in enumerate(self.H)if H and N.rows[s]!=self.old.rows[s])
                # Existing grouped exposures+row_gain named one each.
                # Direct Tape.score spends at least N named replay steps.
                if route!='auto'or self.W.n-start+2*changed<=self.T.N:
                    a,b,g=self._group_score(N);return a,b,'certified identical private trajectory',{'changed_row_groups':g}
        use_delta=route=='delta'
        if route=='auto'and self.delta is not None and quoted_costs is not None:
            if quoted_memory is None:raise ValueError('actual complete route memory quotes')
            r=choose_route(quoted_costs[0],quoted_costs[1],quoted_memory[0],quoted_memory[1],self.W.rc if route_memory_budget is None else route_memory_budget)
            if r=='refuse':raise Refused('actual route resource envelope')
            use_delta=r=='compiled'
        if use_delta and self.delta is not None:
            if E is None:E=edits(self.old,N,self.W,self.resident())
            external=self.resident()-self.delta.records-self.delta.index_records+2*len(E)
            B=Bridge(self.W,external)
            # Explicit request allows exact coalescence even with no
            # named savings proof; measured quotes justify AUTO choice.
            z=self.delta.score(E,B,'indexed'if self.delta.index is not None else'scan')
            a,b=z.weight;return a,b,'generic exact causal '+z.route,dict(z.details,executed=z.steps,skipped=z.skipped,saved_old_named=z.saved_old_work)
        a,b=self.T.score(self.old,N,self.bits,self.W);return a,b,'PST specialized chronological authority',{}
    def score_cp(self,cp,route='auto',verify=False,**kwargs):
        """Actual decoded canonical portable PST1 code and paid interval.
        Optional verify is independent existing full replay (required by
        fitting owner for selected accepted CP, not every proposal)."""
        start=self.W.n;cp=bytes(cp);self.W.charge(0,self.resident()+len(cp),'pst_adapter_actual_decoded_code')
        N=Model.read(cp);a,b,r,D=self.score_model(N,route,**kwargs)
        if verify and r!='PST specialized chronological authority':
            x,y=self.T.score(self.old,N,self.bits,self.W)
            if (x,y)!=(a,b):raise AssertionError('identical actual per-event PST ticks required')
            D=dict(D,direct_verified=True)
        fee=8*(1<<self.bits)*(len(cp)-len(self.cp))
        return Result(a,b,fee,a-fee,b-fee,r,self.W.n-start,D)
    def stats(self):
        return dict(adapter_named_work=self.W.n-self.work0,group_records=self.groups_records,group_prep_work=self.group_prep_work,delta_prep_work=self.delta_prep_work,retained_named=self.resident(),delta=None if self.delta is None else self.delta.stats())

