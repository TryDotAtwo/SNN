"""Exact all-use batch dynamic-demand compiler for pure operation DAG edits.

A node is an instrumented deterministic generator: adaptive Read(cell)
and Call(immutable lower-rank node identity) requests; all semantic
parameter/code/negative dispatch dependencies must be observed through
these requests. Same local response transcript certifies identical next
request and output. Persistent local transcript trie across speculative
candidate menus; menu-specific exact partial value partitions as masks.
New routes demand new nodes lazily. No sampled stochastic trace claim:
a law node must compute the actual complete proper marginal incl zero
support guards, or call a certified law evaluator.

Optional retention cap -> exact direct candidate fallback. Named work
and record counts separate from actual Python/native limbs/wall. No
universal speed claim; pure full replay reference included.
"""
from dataclasses import dataclass,field
from fractions import Fraction as F
from collections import defaultdict
from heapq import heappush,heappop
from types import GeneratorType,MappingProxyType
from reward_transducer_search import Meter,Refuse

class _Absent:
    def __repr__(self):return 'ABSENT'
ABSENT=_Absent()
@dataclass(frozen=True)
class Read:
    cell:object
@dataclass(frozen=True)
class Call:
    node:object
@dataclass(frozen=True)
class Work:
    amount:int # optional actual named operation tariff, no semantic value

class Menu:
    """Explicit finite candidate IDs with sparse tied cell edits.
    Parameter partitions indexed only by actual override values."""
    def __init__(self,base,edits):
        self.base=MappingProxyType(dict(base));self.edits=tuple(MappingProxyType(dict(x))for x in edits);self.n=len(self.edits);self.all=(1<<self.n)-1
        if not self.n:raise ValueError('nonempty candidate menu')
        self.index=defaultdict(dict);self.used={}
        for k,v in self.base.items():hash(k);hash(v)
        for i,E in enumerate(self.edits):
            for k,v in E.items():
                hash(k);hash(v)
                if v==self.base.get(k,ABSENT):continue
                D=self.index[k];D[v]=D.get(v,0)|(1<<i);self.used[k]=self.used.get(k,0)|(1<<i)
        self.records=len(self.base)+len(self.edits)+sum(map(len,self.edits))+sum(len(D)+1 for D in self.index.values());self.mask_bytes=sum((m.bit_length()+7)//8 for D in self.index.values()for m in D.values())+sum((m.bit_length()+7)//8 for m in self.used.values())
    def get(self,i,k):return self.edits[i].get(k,self.base.get(k,ABSENT))
    def parts(self,k,mask):
        D={};m=mask&~self.used.get(k,0)
        if m:D[self.base.get(k,ABSENT)]=m
        for v,k0 in self.index.get(k,{}).items():
            m=mask&k0
            if m:D[v]=D.get(v,0)|m
        return D
    def equal_mask(self,k,v):
        if v==self.base.get(k,ABSENT):return self.all&~self.used.get(k,0)
        return self.index.get(k,{}).get(v,0)

def each(mask):
    while mask:
        q=mask&-mask;yield q.bit_length()-1;mask^=q
def put(D,v,m):
    if m:D[v]=D.get(v,0)|m
def union(D):
    x=0
    for m in D.values():
        if x&m:raise AssertionError('disjoint exact value partitions')
        x|=m
    return x

@dataclass
class Trie:
    kind:int=0 # unknown, request, terminal
    req:object=None
    value:object=None
    child:dict=field(default_factory=dict)

class Library:
    """Immutable source+body/rank authority; only transcript trie persists.
    Stable node identity must include immutable arguments/source binding.
    Exact value equality is a required semantic congruence for bodies
    (if types/identity are observable encode those in the value; Python
    numerical equality alone is not enough). No uninstrumented globals.
    Structural code edits are explicit version cells in instrumented body.
    """
    def __init__(self,body,rank,source_token=None):
        self.body=body;self.rank=rank;self.source_token=source_token;self.tries={};self.records=0
    def clear(self):self.tries.clear();self.records=0
    def root(self,node,run):
        q=self.tries.get(node)
        if q is not None:return q
        if not run.retainable(1):return None
        run.meter.charge(0,run.total_records()+1);q=Trie();self.tries[node]=q;self.records+=1;return q
    def insert(self,node,trace,value,run):
        # Precompute extra trie records, then actual insertion; no
        # semantic pollution if optional storage refuses.
        q=self.tries.get(node);extra=int(q is None)
        z=q
        for i,(req,v)in enumerate(trace):
            if z is None:extra+=len(trace)-i;break
            if z.kind==2 or z.kind==1 and z.req!=req:raise ValueError('impure/inconsistent local transcript')
            w=z.child.get(v)
            if w is None:extra+=len(trace)-i;break
            z=w
        else:
            if z is not None and(z.kind==1 or z.kind==2 and z.value!=value):raise ValueError('impure/inconsistent terminal')
        if not run.retainable(extra):return False
        run.meter.charge(0,run.total_records()+extra)
        if q is None:q=Trie();self.tries[node]=q;self.records+=1
        z=q
        for req,v in trace:
            if z.kind==0:z.kind=1;z.req=req
            if z.kind!=1 or z.req!=req:raise AssertionError('deterministic request identity')
            w=z.child.get(v)
            if w is None:w=Trie();z.child[v]=w;self.records+=1
            z=w
        if z.kind==0:z.kind=2;z.value=value
        if z.kind!=2 or z.value!=value:raise AssertionError('deterministic result identity')
        return True

class Run:
    def __init__(self,library,menu,meter):
        self.L=library;self.M=menu;self.meter=meter;self.memo={};self.covered={};self.memo_records=0;self.external_records=0;self.snapshot_bindings=set();self.stat=defaultdict(int);self.active=set()
    def total_records(self):return self.L.records+self.M.records+self.memo_records+self.external_records
    def retainable(self,n):return self.total_records()+n<=self.meter.records
    def charge(self,n=1,extra=0):self.meter.charge(n,self.total_records()+extra)
    def execute(self,node,i,child,record=True):
        self.charge();self.stat['body_executions']+=1;g=self.L.body(node);T=[]
        if not isinstance(g,GeneratorType):hash(g);return g,()
        try:req=next(g)
        except StopIteration as e:hash(e.value);return e.value,()
        while True:
            self.charge();self.stat['actual_requests']+=1
            if isinstance(req,Read):
                v=self.M.get(i,req.cell)
                if record:T.append((req,v))
            elif isinstance(req,Call):
                if self.L.rank(req.node)>=self.L.rank(node):raise ValueError('well-founded demanded DAG')
                v=child(req.node)
                if record:T.append((req,v))
            elif isinstance(req,Work):
                if type(req.amount)is not int or req.amount<0:raise ValueError('named work')
                self.charge(req.amount);self.stat['body_named_work']+=req.amount;v=None
            else:raise ValueError('instrument every semantic dependency')
            try:req=g.send(v)
            except StopIteration as e:hash(e.value);return e.value,tuple(T)
    def direct_single(self,node,i,D):
        if node in D:return D[node]
        v,_=self.execute(node,i,lambda child:self.direct_single(child,i,D),False);self.charge(0,len(D)+1);D[node]=v;return v
    def direct_mask(self,node,mask):
        R={}
        for i in each(mask):
            self.stat['fallback_candidates']+=1;v=self.direct_single(node,i,{});put(R,v,1<<i);self.charge(0,len(R))
        return R
    def representative(self,node,mask):
        i=(mask&-mask).bit_length()-1
        def child(d):
            Q=self.eval(d,1<<i)
            if len(Q)!=1 or union(Q)!=1<<i:raise AssertionError('exact single demand')
            return next(iter(Q))
        v,T=self.execute(node,i,child);ok=self.L.insert(node,T,v,self)
        return i,v,ok
    def traverse(self,node,root,mask):
        R={};Q=[(root,mask)]
        while Q:
            T,S=Q.pop();self.charge(1,len(Q)+len(R));self.stat['trie_mask_visits']+=1
            if T.kind==2:put(R,T.value,S);self.stat['trie_leaf_candidate_hits']+=S.bit_count();continue
            if T.kind==0:
                self.stat['trie_misses']+=1;i,v,ok=self.representative(node,S)
                if ok:
                    if T.kind==0:raise AssertionError('representative fills actual prefix')
                    Q.append((T,S))
                else:
                    put(R,v,1<<i)
                    for z,m in self.direct_mask(node,S^(1<<i)).items():put(R,z,m)
                continue
            req=T.req
            if isinstance(req,Read):A=self.M.parts(req.cell,S);self.stat['parameter_partitions']+=1
            elif isinstance(req,Call):
                if self.L.rank(req.node)>=self.L.rank(node):raise ValueError('well-founded demanded DAG')
                A=self.eval(req.node,S);self.stat['child_mask_demands']+=1
            else:raise AssertionError('semantic trie request')
            self.charge(len(A),len(Q)+len(R)+len(A))
            for v,S0 in A.items():
                z=T.child.get(v)
                if z is None:
                    self.stat['trie_misses']+=1;i,w,ok=self.representative(node,S0)
                    if ok:
                        z=T.child.get(v)
                        if z is None:raise AssertionError('representative fills actual branch')
                    else:
                        put(R,w,1<<i)
                        for a,b in self.direct_mask(node,S0^(1<<i)).items():put(R,a,b)
                        continue
                Q.append((z,S0))
        if union(R)!=mask:raise AssertionError('complete demanded mask')
        return R
    def eval(self,node,mask):
        mask=int(mask)
        if mask&~self.M.all or mask<0:raise ValueError('candidate mask')
        if not mask:return {}
        P=self.memo.get(node,{});done=self.covered.get(node,0);R={v:m&mask for v,m in P.items()if m&mask};todo=mask&~done
        if not todo:return R
        if node in self.active:raise ValueError('cyclic dynamic dependency')
        self.active.add(node)
        try:
            q=self.L.root(node,self);A=self.direct_mask(node,todo)if q is None else self.traverse(node,q,todo)
        finally:self.active.remove(node)
        if union(A)!=todo:raise AssertionError('exact partial memo coverage')
        for v,m in A.items():put(R,v,m)
        extra=int(node not in self.memo)+sum(v not in P for v in A)
        if self.retainable(extra):
            self.charge(0,extra);self.memo_records+=extra
            for v,m in A.items():put(P,v,m)
            self.memo[node]=P;self.covered[node]=done|todo
        self.charge(0,len(R))
        return R
    def prefill(self,nodes,total_domain=False):
        """Optional bottom-up full candidate materialization. Only when
        caller has proved these operations total on ALL offered assignments
        (not merely demanded ones). Lazy is general fallback for partial
        dynamic branches. No fixed architectural union assumption."""
        if not total_domain:raise ValueError('eager node total-domain contract')
        for n in sorted(set(nodes),key=self.L.rank):
            self.eval(n,self.M.all)
    def aggregate(self,roots,unit,combine,route='compiled'):
        """Exact all-candidate objective partition. Combine full factors,
        not sampled latent paths. Actual equality is the quotient."""
        roots=tuple(roots);M=self.M;R={}
        if route=='direct':
            for i in range(M.n):
                D={};v=unit
                for r in roots:v=combine(v,self.direct_single(r,i,D))
                put(R,v,1<<i);self.charge(0,len(R))
            return R
        if route!='compiled':raise ValueError('route')
        R={unit:M.all}
        for r in roots:
            Q=self.eval(r,M.all);D={}
            for a,x in R.items():
                for b,y in Q.items():
                    self.charge();m=x&y
                    if m:put(D,combine(a,b),m);self.charge(0,len(R)+len(Q)+len(D))
            R=D
        if union(R)!=M.all:raise AssertionError('all-use objective partition')
        return R
    def paid_ratio(self,roots,actual_fee_bits,route='compiled'):
        """Exact positive rational product divided by actual 2^fee bits.
        Real large products may need caller directed-log semiring instead.
        Fees can be signed physical deltas, never guessed penalty."""
        R=self.aggregate(roots,F(1),lambda a,b:a*F(b),route);D={};A={}
        if len(actual_fee_bits)!=self.M.n:raise ValueError('actual fee ledger')
        for i,f in enumerate(actual_fee_bits):
            if type(f)is not int:raise ValueError('physical integer bits')
            A[f]=A.get(f,0)|(1<<i)
        for v,m in R.items():
            for f,a in A.items():
                q=m&a
                if q:
                    self.charge();put(D,v/(1<<f)if f>=0 else v*(1<<-f),q)
        return D
    def stats(self):return dict(self.stat,work=self.meter.work,peak_named=self.meter.peak,trie_records=self.L.records,result_records=self.memo_records,menu_records=self.M.records,external_records=self.external_records,menu_mask_payload_bytes=self.M.mask_bytes,result_mask_payload_bytes=sum((m.bit_length()+7)//8 for P in self.memo.values()for m in P.values()))

@dataclass(frozen=True)
class Guard:
    cells:tuple
    cost:F
    lower:F
    complete:bool
    covered_bad:int

def minimal_guard(menu,target,good_mask,costs,meter):
    """Finite offered-menu semantic certificate. Need hit every assignment
    with different result by fixing at least one differing cell. Weighted
    hitting set NP-hard generally. Exact B&B if admitted, verified greedy
    feasible fallback. Never reuse domain-local guard on new menu.
    """
    if not good_mask&(1<<target)or good_mask&~menu.all:raise ValueError('target output class')
    B=menu.all&~good_mask
    if not B:return Guard((),F(0),F(0),True,0)
    D={}
    for k,c in costs.items():
        meter.charge();c=F(c)
        if c<0:raise ValueError('nonnegative actual guard cost')
        m=B&~menu.equal_mask(k,menu.get(target,k))
        if m and(m not in D or c<D[m][1]):D[m]=(k,c)
    A=tuple((m,k,c)for m,(k,c)in D.items());V=0
    for m,k,c in A:V|=m
    if V!=B:raise ValueError('no semantic guard in offered cells')
    C=0;S=[];cost=F(0)
    while C!=B:
        meter.charge(len(A));q=max((x for x in A if x[0]&~C),key=lambda x:(x[2]==0,F((x[0]&~C).bit_count(),1)/x[2]if x[2] else F((x[0]&~C).bit_count(),1)))
        C|=q[0];S.append(q[1]);cost+=q[2]
    best=cost;bestS=tuple(S);seen={0:F(0)};H=[];ser=0
    def lb(mask):
        # Each uncovered assignment requires some differing cell;
        # max of individual minimum costs is safe lower.
        z=F(0)
        for i in each(B&~mask):
            meter.charge(len(A));q=1<<i;z=max(z,min(c for m,k,c in A if m&q))
        return z
    lower=lb(0);heappush(H,(lower,ser,F(0),0,()))
    complete=True
    try:
        while H:
            u,_,cost,C,S=heappop(H);meter.charge()
            if u>=best:continue
            if C==B:best=cost;bestS=S;continue
            i=min(each(B&~C),key=lambda i:sum(bool(m&(1<<i))for m,k,c in A));q=1<<i
            for m,k,c in A:
                if not m&q:continue
                meter.charge();z=C|m;v=cost+c
                if v>=best or v>=seen.get(z,best):continue
                a=v+lb(z)
                if a>=best:continue
                seen[z]=v;ser+=1;meter.charge(0,len(seen)+len(H)+1);heappush(H,(a,ser,v,z,S+(k,)))
    except Refuse:complete=False
    mask=menu.all
    for k in bestS:mask&=menu.equal_mask(k,menu.get(target,k))
    if mask&~good_mask:raise AssertionError('finite semantic certificate replay')
    return Guard(bestS,best,best if complete else lower,complete,B.bit_count())

def choose_route(compiled_cost,direct_cost,compiled_memory,direct_memory,memory,resumable=False):
    """Robust interval route choice. Costs (lo,hi) include all preparation,
    execution, scoring and validation in same actual measured unit.
    Memory is actual admitted peak envelope. Unknown upper=None.
    'race' is a proved route recommendation only for caller-supplied
    resumable executions (not Python reference Run). No invented expected benefit; overlapping uncertainty may choose
    dovetail only when both resumable+combined resource admissible.
    """
    a,b=compiled_cost;c,d=direct_cost
    A=compiled_memory is not None and compiled_memory<=memory;D=direct_memory is not None and direct_memory<=memory
    if not A and not D:return 'refuse'
    if not A:return 'direct'
    if not D:return 'compiled'
    if b is not None and b<=c:return 'compiled'
    if d is not None and d<=a:return 'direct'
    if resumable and compiled_memory+direct_memory<=memory:return 'race'
    # Minimax only for actual known envelopes, else ordinary direct fallback.
    if b is not None and(d is None or b<d):return 'compiled'
    return 'direct'

@dataclass(frozen=True)
class Snapshot:
    """Actual incumbent local traces, shared dependency DAG (not flattened
    transitive read sets). Same trace proof can be reused across menus
    bound to the same immutable Library.
    """
    library:Library
    records:dict # node -> (actual output, local request/response tuple)
    roots:tuple
    def __post_init__(self):object.__setattr__(self,'records',MappingProxyType(dict(self.records)))
    @property
    def named(self):return len(self.records)+sum(len(T)for v,T in self.records.values())
    def masks(self,menu,meter):
        D={};n=0;base=self.named+menu.records+self.library.records
        for k in sorted(self.records,key=self.library.rank):
            v,T=self.records[k];m=menu.all
            for q,x in T:
                meter.charge()
                if isinstance(q,Read):m&=menu.equal_mask(q.cell,x)
                elif isinstance(q,Call):
                    if q.node not in D or self.records[q.node][0]!=x:raise ValueError('actual snapshot dependency identity')
                    m&=D[q.node]
                else:raise ValueError('semantic request')
            D[k]=m;n+=1;meter.charge(0,n+base)
        return D

def snapshot(library,menu,index,roots,meter):
    """Capture already-needed incumbent evaluation once. In actual caller
    make this during old source score, not duplicate a full pass."""
    R=Run(library,menu,meter);D={};roots=tuple(roots);ret=0
    def go(n):
        nonlocal ret
        if n not in D:
            v,T=R.execute(n,index,go);ret+=1+len(T);meter.charge(0,ret+menu.records+library.records);D[n]=(v,T);R.external_records=ret
        return D[n][0]
    for n in roots:go(n)
    return Snapshot(library,D,roots)

def seed_snapshot(run,S,insert_tries=True):
    """Sufficient trace-equality masks computed ONCE on incumbent shared
    dependency DAG: unobserved edit cells never invalidate a trace;
    newly routed branches still evaluated exactly on complementary mask.
    Optional seeding only where named retention fits.
    """
    if S.library is not run.L:raise ValueError('same immutable body/source binding')
    if id(S)not in run.snapshot_bindings:run.external_records+=S.named;run.snapshot_bindings.add(id(S))
    D=S.masks(run.M,run.meter)
    for n in sorted(S.records,key=run.L.rank):
        v,T=S.records[n];mask=D[n]
        if insert_tries:run.L.insert(n,T,v,run)
        if not mask:continue
        P=run.memo.get(n,{});done=run.covered.get(n,0);new=mask&~done
        # Existing source value partitions must agree where covered.
        if any(x!=v and q&mask for x,q in P.items()):raise AssertionError('incumbent semantic guard conflict')
        if not new:continue
        extra=int(n not in run.memo)+int(v not in P)
        if run.retainable(extra):
            run.charge(0,extra);run.memo_records+=extra;put(P,v,new);run.memo[n]=P;run.covered[n]=done|new;run.stat['snapshot_certified_candidate_nodes']+=new.bit_count()
    return D

def evaluate(library,menu,roots,unit,combine,meter,route='compiled',incumbent_snapshot=None,discard_on_refusal=False,eager_nodes=(),total_domain=False):
    """Full exact fallback contract. A failed compiled attempt's resource
    work/deadline stays charged; optional cache discarded only by caller
    explicit admission. No free restart or claim hard RSS from named cap."""
    roots=tuple(roots);R=Run(library,menu,meter)
    try:
        if route in('compiled','eager')and incumbent_snapshot is not None:seed_snapshot(R,incumbent_snapshot)
        if route=='eager':R.prefill(eager_nodes,total_domain)
        A=R.aggregate(roots,unit,combine,'compiled'if route=='eager'else route);return A,dict(R.stats(),route=route)
    except Refuse:
        if route not in('compiled','eager')or not discard_on_refusal:raise
        # Only optional artifacts owned by this Library/Run. Never mutate
        # parameters/incumbent or reset the actual consumed budget.
        spent=meter.work;R.memo.clear();R.covered.clear();R.memo_records=0;library.clear()
        Q=Run(library,menu,meter);Q.external_records=incumbent_snapshot.named if incumbent_snapshot is not None else 0;A=Q.aggregate(roots,unit,combine,'direct')
        return A,dict(Q.stats(),route='direct after compiled refusal',compiled_attempt_work=spent)
    except RecursionError as e:raise Refuse('reference recursion resource bound')from e


@dataclass(frozen=True)
class RaceResult:
    result:object
    route:int
    spent:tuple
    max_quantum:F

def race_steps(steps,charge=None):
    """Robust two-route dovetail for caller-supplied independent resumable
    evaluators. Each step() returns (actual positive same-unit cost,done,
    result) including setup. Choose lower cumulative cost. If both finite,
    total executed cost <=2 min(actual isolated costs)+max quantum,
    assuming no cross-route interference. Combined memory and actual
    preemption granularity must be admitted separately. The Python
    reference Run itself is not externally preemptible."""
    if len(steps)!=2:raise ValueError('two admitted resumable routes')
    W=[F(0),F(0)];q=F(0)
    while True:
        i=0 if W[0]<=W[1]else 1;c,d,v=steps[i]();c=F(c)
        if c<=0:raise ValueError('positive actual work quantum')
        W[i]+=c;q=max(q,c)
        if charge:charge(c)
        if d:return RaceResult(v,i,tuple(W),q)

