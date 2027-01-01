"""Actual RTA1 anonymous raw-answer program learning adapter.

Consumes the existing owner-produced typed Trace (hash-consed deterministic
terms and terminal AnswerStats), NOT a parser or gold internal trace. On one
fixed offered finite carrier K, all literal classifier choices and all actual
reachable tied effect cells can be learned. The exact MDD route is optional;
source demand and dirty incidence give a general finite direct fallback.

This module does not access source data. Root supplies immutable actual
Trace/scheme/answer dictionary/old binding and independent decoded replay.
Actual physical RTA1 codec is authority; source count-row fit is one actual
readout menu, not the unrestricted categorical optimum used as an upper.
Named work/records are not allocator, integer limb or wall guarantees.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from heapq import heappush,heappop
from fractions import Fraction as F
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved
from weak_answer_witness import Diagram,DiagramLimit,Frame,Replay,Priced,checked_interval,fit
from raw_typed_answer import AnswerStats,AnswerRow,Model,Bare,sig_wire,code_floor
from raw_typed_grammar import VALUE,OP,REL
from typed_confidence_bank import LiteralTypes,Bank,Interface


def zero(bits):return AnswerStats((),bits)
def minus(a,b):
    """Subtract the SAME actual count and old-score ledgers, not interval
    subtraction of two unrelated estimates. Directed endpoint sums exact."""
    D=Counter(dict(a.counts));D.subtract(dict(b.counts))
    if a.bits!=b.bits or any(v<0 for v in D.values()):raise ValueError('actual source row ledger subtraction')
    return AnswerStats(tuple(sorted((k,v)for k,v in D.items()if v)),a.bits,(a.old[0]-b.old[0],a.old[1]-b.old[1]))
def add(a,b):return b if a is None else a+b

@dataclass(frozen=True)
class Compiled:
    trace:object
    carrier:tuple
    public_fixed:object
    diagram:Diagram
    terms:tuple
    calls:tuple # actual readout identity roots in T.calls order
    complete:bool


def compile_terms(T,K,W,records,public_fixed=None):
    """Exact source-demanded all-program diagram on actual RTA term graph.
    No answer read in the compiler. Fixed public maps optional. Unseen table
    cells default to type0; full source completeness only if entire compile
    finished. On refusal use direct sparse `Epoch`, not a truncated proof.
    """
    if len(K)!=3 or any(type(k)is not int or k<1 for k in K):raise ValueError('actual finite typed carrier')
    D=Diagram({},W,records);A=[None]*T.N;R=[None]*len(T.calls)
    for i,x in enumerate(T.atoms):
        if not x.anonymous:
            if x.sort not in (VALUE,OP):raise ValueError('actual RTA public sort')
            if public_fixed is not None:
                p=public_fixed[i]
                if not 0<=p<K[x.sort]:raise ValueError('actual fixed literal type')
                A[i]=D.leaf(p)
            else:
                key=('public',i);D.declare(key,range(K[x.sort]));A[i]=D.read(key)
    try:
        for kind,i in T.events:
            X=(T.calls if not kind else T.effects)[i];args=tuple(A[j]for j in (X.op,*X.args))
            if any(r is None for r in args):raise ValueError('actual causal term production order')
            if kind:
                if len(X.outputs)!=1 or T.atoms[X.outputs[0]].sort!=REL or A[X.outputs[0]] is not None:raise ValueError('RTA single-produced anonymous term')
                def f(a):
                    k=('effect',(X.signature,a));D.declare(k,range(K[REL]));return D.read(k)
                A[X.outputs[0]]=D.lift(args,f)
            else:R[i]=D.lift(args,lambda a:D.leaf((X.signature,a)))
        D.freeze();return Compiled(T,tuple(K),None if public_fixed is None else tuple(sorted(public_fixed.items())),D,tuple(A),tuple(R),True)
    except (DiagramLimit,Refused,MemoryError,RecursionError):
        D.freeze();return Compiled(T,tuple(K),None if public_fixed is None else tuple(sorted(public_fixed.items())),D,tuple(A),tuple(R),False)

class ReadoutUpper:
    """Actual RTA1 FREE proper row upper before pricing. Equal anonymous
    terminal row identities under the box MUST share one complete stopped
    answer law; allow all other classes separate rows. Group entropy MLE
    saturates arbitrary readout distributions, stronger than gold success.
    """
    def __init__(self,T,C,bits,records):
        self.T=T;self.C=C;self.D=C.diagram;self.bits=bits;self.cap=records;self.order=()
        if C.trace is not T or len(C.calls)!=len(T.calls):raise ValueError('same immutable actual term trace')
        if any(x.moments.bits!=bits for x in T.calls):raise ValueError('actual score grid')
    def __call__(self,p):
        D=self.D;G={};memo={};A=[];n=0;V=Counter()
        try:
            for r in self.C.calls:A.append(None if r is None else D.restrict(r,p,memo))
        except (DiagramLimit,Refused,MemoryError,RecursionError):A=list(self.C.calls);memo.clear()
        for i,(x,r)in enumerate(zip(self.T.calls,A)):
            key=(0,i)if r is None else(1,r);old=G.get(key);q=add(old,x.moments)
            n+=q.records-(0 if old is None else old.records)
            if n+len(A)+len(memo)>self.cap:raise DiagramLimit('actual RTA free-row bound records')
            D.check(n+len(A)+len(memo),1,'same actual terminal row entropy');G[key]=q
            if r is not None and D.A[r]is not None:V[D.A[r].v]+=x.moments.N
        self.order=tuple(v for v,c in V.most_common())
        return sum(x.upper(None,self.bits)for x in G.values())

@dataclass(frozen=True)
class Edit:
    public:tuple=() # (actual public atom ID,new type)
    effects:tuple=() # ((actual signature,actual argument tuple),new type)
    def __post_init__(self):
        if len(dict(self.public))!=len(self.public)or len(dict(self.effects))!=len(self.effects):raise ValueError('unique linked edit cells')

@dataclass
class Trial:
    edit:Edit
    values:dict
    ekeys:dict
    ckeys:dict
    hist:dict
    rows:dict
    raw:tuple
    changed_calls:int
    dirty_effects:int

@dataclass(frozen=True)
class Verified:
    cp:bytes
    source_token:object
    old_token:object
    bits:int
    frames:int
    raw:tuple
    paid:tuple
    hits:int|None=None

class Epoch:
    """Actual source term DAG, current public types and tied table rows.
    Each effect term evaluated once even if many source frames reference it.
    Direct candidate = chronological changed-use closure plus exact histogram
    delta. Newly reached keys use the actual edited table; old postings are
    only seeds, never assumed exhaustive new routing. No mutable source.
    """
    def __init__(self,T,scheme,K,answers,bits,W,records,seed=None,row_factory=None):
        self.T=T;self.scheme=scheme;self.K=tuple(K);self.answers=tuple(answers);self.bits=bits;self.W=W;self.cap=records
        if T.records+T.N+len(T.effects)+len(T.calls)>records:raise Refused('minimum actual term incidence records')
        if len(K)!=3 or any(type(k)is not int or k<1 for k in K)or any(x.moments.bits!=bits for x in T.calls):raise ValueError('actual typed source grid/carrier')
        self.row_factory=row_factory or (lambda e,d:AnswerRow.counts(e,self.answers))
        self.total=zero(bits)
        for x in T.calls:self.total=self.total+x.moments
        if not self.total.N:raise ValueError('actual nonempty answer source')
        self.default=AnswerRow.counts(self.total,self.answers)
        self.values=[None]*T.N;self.public={};self.cells={};self.sigs=set();self.e_keys=[None]*len(T.effects);self.c_keys=[None]*len(T.calls);self.users=defaultdict(set);self.edep=defaultdict(set);self.cdep=defaultdict(set);self.hist={};self.row={};self.rank={};self.order=[];self.supports=None
        if seed is not None:
            seed=Model.read(seed if type(seed)is bytes else seed.wire())
            if seed.answers!=self.answers:raise ValueError('same actual answer dictionary')
            if isinstance(seed,Bare):seed=None
            else:
                if seed.scheme.wire()!=scheme.wire()or seed.effects.K!=self.K:raise ValueError('same actual RTA seed interface')
                for s,R in zip(seed.esigs,seed.effects.rows):
                    self.sigs.add(s)
                    for a,z in R:self.cells[s,a]=z[0]
        for i,a in enumerate(T.atoms):
            if not a.anonymous:
                if a.sort not in(VALUE,OP):raise ValueError('actual RTA public sort')
                v=0 if seed is None else(seed.value_types if a.sort==VALUE else seed.op_types).type(a.observable)
                self.public[i]=v;self.values[i]=v
        for kind,i in T.events:
            x=(T.effects if kind else T.calls)[i];args=(x.op,*x.args)
            if any(self.values[v]is None for v in args):raise ValueError('actual anonymous term before production')
            key=x.signature,tuple(self.values[v]for v in args)
            if kind:
                if len(x.outputs)!=1 or T.atoms[x.outputs[0]].sort!=REL or self.values[x.outputs[0]]is not None:raise ValueError('actual RTA single anonymous result')
                self.sigs.add(x.signature);z=self.cells.get(key,0);self.values[x.outputs[0]]=z;self.e_keys[i]=key;self.users[key].add(i)
                self.rank[i]=len(self.order);self.order.append(i)
                for v in set(args):self.edep[v].add(i)
            else:
                self.c_keys[i]=key;self.hist[key]=add(self.hist.get(key),x.moments)
                for v in set(args):self.cdep[v].add(i)
        if any(v is None for v in self.values+self.e_keys+self.c_keys):raise ValueError('actual complete term/row extent')
        self.base=T.records+sum(map(len,self.edep.values()))+sum(map(len,self.cdep.values()))+sum(map(len,self.users.values()))+len(self.values)+3*len(self.order)+len(self.c_keys)+len(self.public)+sum(2+len(a)for s,a in self.cells)+sum(q.records for q in self.hist.values())
        self.check(0,1,'actual RTA sparse incidence prepared');self.raw=(0,0);self.free=0
        for key,q in self.hist.items():
            r=self.row_factory(q,self.default);self.row[key]=r;a,b=q.score(r,self.answers);self.raw=(self.raw[0]+a,self.raw[1]+b);self.free+=q.upper(None,bits)
        self.base+=len(self.row);self.check(0)
    def check(self,n=0,w=1,k='actual RTA source delta'):
        if self.base+n>self.cap:raise Refused('actual RTA term/row logical records')
        self.W.charge(w,self.base+n,k)
    def typed_cell(self,k,v):
        s,a=k;sorts=(OP,*s[1]);return s in self.sigs and len(a)==len(sorts)and all(type(q)is int and 0<=q<self.K[t]for q,t in zip(a,sorts))and type(v)is int and 0<=v<self.K[REL]
    def validate(self,E):
        for i,v in E.public:
            if i not in self.public or type(v)is not int or not 0<=v<self.K[self.T.atoms[i].sort]:raise ValueError('actual public type edit')
        for k,v in E.effects:
            if not self.typed_cell(k,v):raise ValueError('actual shared effect edit')
    def compile_support(self):
        """Native Python integer bitsets indexed by ACTUAL terminal calls.
        Structural descendants overapproximate all possible changed outputs;
        exact single edit bound, not stale occurrence assumption. Optional
        size forecast from call width; direct DFS available if it cannot fit.
        Named word count only, actual AS separate."""
        if self.supports is not None:return True
        N=self.T.N;words=(len(self.T.calls)+63)//64
        if self.base+N*(words+1)>self.cap:return False
        self.check(N*(words+1),N*(words+1),'source descendant mask admission')
        A=[0]*N
        for i,x in enumerate(self.T.calls):
            for v in set((x.op,*x.args)):A[v]|=1<<i
        for i in reversed(self.order):
            x=self.T.effects[i];z=A[x.outputs[0]]
            for v in set((x.op,*x.args)):A[v]|=z
        self.supports=A;self.base+=N*(words+1);return True
    def support(self,E):
        self.validate(E);A={i for i,v in E.public if v!=self.public[i]}
        for k,v in E.effects:
            if v!=self.cells.get(k,0):A.update(self.T.effects[i].outputs[0]for i in self.users.get(k,()))
        if self.supports is not None:
            z=0
            for i in A:z|=self.supports[i]
            return z
        seen=set();Q=list(A);z=0
        while Q:
            i=Q.pop()
            if i in seen:continue
            seen.add(i);self.check(len(Q)+len(seen),1,'direct source descendant traversal')
            for j in self.cdep.get(i,()):z|=1<<j
            Q.extend(self.T.effects[j].outputs[0]for j in self.edep.get(i,()))
        return z
    def support_upper(self,mask):
        """Allow affected calls arbitrary independent proper rows; unaffected
        calls retain their SAME actual grouping but refit freely (accounts for
        touched old AND new rows). Exact raw upper over all edited outputs and
        all terminal row choices, not just actual count-row fit. Calls already
        aggregated share actual input and cannot split on hidden gold."""
        H={};U=self.free;nr=0
        while mask:
            b=mask&-mask;i=b.bit_length()-1;mask-=b;x=self.T.calls[i];k=self.c_keys[i]
            old=H.get(k,self.hist[k]);q=minus(old,x.moments);nr+=q.records-(H[k].records if k in H else 0);H[k]=q;U+=x.moments.upper(None,self.bits)
            self.check(nr,1,'actual affected answer group upper')
        for k,q in H.items():U+=q.upper(None,self.bits)-self.hist[k].upper(None,self.bits)
        return U
    def trial(self,E,score=True):
        self.validate(E);T=self.T;v=dict(E.public);r=dict(E.effects);Q=[];todo=set();D=set();ek={};ck={};h={};rr={};n=0
        def get(i):return v.get(i,self.values[i])
        def mark(j):
            if j not in todo:todo.add(j);heappush(Q,(self.rank[j],j))
        def affected(i):
            for j in self.edep.get(i,()):mark(j)
            D.update(self.cdep.get(i,()))
        for i,z in E.public:
            if z!=self.public[i]:affected(i)
        for k,z in E.effects:
            if z!=self.cells.get(k,0):
                for j in self.users.get(k,()):mark(j)
        while Q:
            _,j=heappop(Q);x=T.effects[j];key=x.signature,tuple(get(i)for i in (x.op,*x.args));z=r.get(key,self.cells.get(key,0));i=x.outputs[0];n+=1
            if key!=self.e_keys[j]:ek[j]=key
            if z!=self.values[i]:v[i]=z;affected(i)
            self.check(len(Q)+len(todo)+len(v)+len(D)+len(ek),1+len(x.args),'actual changed term closure')
        if not score:return Trial(E,v,ek,{}, {},{},None,0,n)
        for j in D:
            x=T.calls[j];k=x.signature,tuple(get(i)for i in (x.op,*x.args));old=self.c_keys[j]
            if k==old:continue
            ck[j]=k;h[old]=minus(h.get(old,self.hist[old]),x.moments);h[k]=add(h.get(k,self.hist.get(k)),x.moments)
            self.check(len(todo)+len(v)+len(ek)+len(D)+len(ck)+len(h),1+len(x.args),'actual changed terminal key')
        L,H=self.raw;nr=sum(z.records for z in h.values())
        for k,a in h.items():
            if k in self.hist:
                l,z=self.hist[k].score(self.row[k],self.answers);L-=l;H-=z
            if a.N:
                z=self.row_factory(a,self.default);rr[k]=z;l,u=a.score(z,self.answers);L+=l;H+=u
            self.check(len(todo)+len(v)+len(ek)+len(ck)+len(rr)+nr,1+len(a.counts),'actual tied row histogram delta')
        return Trial(E,v,ek,ck,h,rr,(L,H),len(ck),n)
    def wire(self,J=None,require_price_complete=False):
        """Actual canonical RTA1 price after one edit. Typed public labels
        and sparse touched effect cells, row library shared by actual codec.
        Re-select public default only from actual source map, hence new unseen
        behavior is explicit model choice, NOT all-history equivalence."""
        E=Edit()if J is None else J.edit;P=dict(self.public);P.update(dict(E.public));C=dict(self.cells);C.update(dict(E.effects));R=dict(self.row)
        if J is not None:
            for k in J.hist:
                if k in J.rows:R[k]=J.rows[k]
                else:R.pop(k,None)
        P0={s:tuple((self.T.atoms[i].observable,v)for i,v in P.items()if self.T.atoms[i].sort==s)for s in (VALUE,OP)}
        A=defaultdict(list);B=defaultdict(list)
        for (s,a),z in C.items():
            if z:A[s].append((a,(z,)))
        S=tuple(sorted(A,key=sig_wire));I=tuple(Interface(1,(OP,*s[1]),(REL,),0,(0,))for s in S)
        for (s,a),z in R.items():B[s].append((a,z))
        K=Bank(self.K,I,tuple(A[s]for s in S))
        # Owner exact compact default/fallback optimization; source row laws
        # preserved. Older source revision remains usable via actual codec.
        import raw_typed_answer as RTA
        if hasattr(RTA,'choose_source_model'):
            M,receipt=RTA.choose_source_model(self.scheme,self.K,P0,K,S,self.answers,self.default,tuple(B.items()),self.W)
            if require_price_complete and not receipt['complete']:raise Refused('actual optional physical default pricing unresolved')
        else:
            V=LiteralTypes.from_source(self.K[VALUE],P0[VALUE]);O=LiteralTypes.from_source(self.K[OP],P0[OP]);M=Model(self.scheme,V,O,K,S,self.answers,self.default,tuple(B.items()))
        return M.wire()
    def mandatory_bytes(self):
        # Either actual typed RTA1 or all-history constant RAB1 collapse.
        # Use owner proven same answer dictionary minimum across both.
        return min(code_floor(self.scheme,self.answers,False),code_floor(self.scheme,self.answers,True))
    def edits(self):
        """Complete actual ONE-CELL alternatives over currently reached
        literal/effect cells on offered carrier K. A dormant cell edit cannot
        change source term values alone, may change physical code; caller
        can offer deletion/compaction or arbitrary linked edits separately.
        Rank by actual descendant reach, never use answer as operation label."""
        for i,v in self.public.items():
            for j in range(self.K[self.T.atoms[i].sort]):
                if j!=v:yield Edit(((i,j),),())
        for k in self.users:
            v=self.cells.get(k,0)
            for j in range(self.K[REL]):
                if j!=v:yield Edit((),((k,j),))


def fit_epoch(E,old_bytes,source_token,old_token,required_paid,verify,*,offers=None,accept=None,physical=None):
    """Exact source score of each admitted one-cell/linked proposal, full
    canonical CP fee, independent decoder only for strict aggregate winners.
    A source cone entropy upper may exclude a whole actual edit direction.
    This is a finite proposal epoch, not a complete search over every table,
    all cardinalities, or jointly all readout tickets. No raw replay per bad
    candidate. Caller can restart from actual accepted CP if worthwhile.
    """
    S=1<<E.bits;fee0=8*(E.mandatory_bytes()-old_bytes)*S;N=E.total.N
    best=required_paid;winner=None;stats=Counter();H=None;complete=True
    try:
        # Optional exact support cache; if named cap/no useful time, direct.
        try:E.compile_support()
        except (Refused,MemoryError):pass
        for J in E.edits()if offers is None else offers:
            stats['offered']+=1
            mask=E.support(J);U=E.support_upper(mask)-fee0
            if U<=max(required_paid,best):
                stats['structural_excluded']+=1;H=U if H is None else max(H,U);continue
            T=E.trial(J);stats['dirty_effects']+=T.dirty_effects;stats['changed_calls']+=T.changed_calls
            if T.raw[1]-fee0<=max(required_paid,best):
                q=T.raw[1]-fee0;H=q if H is None else max(H,q);continue
            cp=E.wire(T);stats['physical_offers']+=1
            if physical is not None and len(cp)>physical:continue
            fee=8*(len(cp)-old_bytes)*S;l,h=T.raw[0]-fee,T.raw[1]-fee
            H=h if H is None else max(H,h)
            if l<=max(required_paid,best):continue
            R=verify(cp);stats['independent_replays']+=1
            if not isinstance(R,Replay)or not R.complete or R.cp!=cp or R.source_token!=source_token or R.old_token!=old_token or R.bits!=E.bits or R.frames!=N:raise Refused('actual independent source answer replay')
            a,b=checked_interval(R.raw)
            if a>T.raw[1]or b<T.raw[0]:raise ValueError('actual aggregate/deterministic replay disagreement')
            if a-fee<=required_paid:continue
            paid=max(l,a-fee),min(h,b-fee)
            if paid[0]>best:
                best=paid[0];winner=Verified(cp,source_token,old_token,E.bits,N,(max(a,T.raw[0]),min(b,T.raw[1])),paid)
                stats['verified_improvements']+=1
                if accept is not None:accept(winner,required_paid)
    except (Refused,DiagramLimit,MemoryError,RecursionError,Unresolved):complete=False
    if not complete:
        # All as-yet unvisited edits and all possible free rows: P(y)<=1.
        q=E.total.old[1]-fee0;H=q if H is None else max(H,q)
    return winner,dict(stats,upper=H,complete_offered_epoch=complete)


def fit_compiled(E,C,old_bytes,source_token,old_token,required_paid,verify,*,records,conflict_records,accept=None,physical=None):
    """Exact finite joint table assignment search if actual MDD fit complete.
    All source-demanded typed cells are genuine linked choices; every point is
    materialized with the SAME physical late row fitter as direct Epoch.
    Free-readout cofactor entropy is an upper for ALL row distributions; the
    returned finite optimum/enclosure is only this actual row fitter menu.
    If complete compilation refused, do NOT claim full family completion;
    direct sparse Epoch remains the general candidate/replay fallback.
    """
    if not C.complete:raise Refused('complete source-demanded typed diagram unavailable')
    if C.trace is not E.T or C.carrier!=E.K or len(C.calls)!=len(E.T.calls)or len(C.terms)!=E.T.N or C.public_fixed is not None and dict(C.public_fixed)!=E.public:raise ValueError('same actual compiled/physical RTA carrier and public map')
    D=C.diagram;U=ReadoutUpper(E.T,C,E.bits,records);S=1<<E.bits
    Fm=tuple(Frame(None,x.moments.upper(None,E.bits))for x in E.T.calls)
    # Frame evidence may already aggregate actual identical calls. The generic
    # score extent counts actual source frames for decoder receipt; set unit
    # frame objects per aggregated target observation if needed without copies
    # of raw bytes. Current owner Builder emits one actual Call per frame.
    if any(x.moments.N!=1 for x in E.T.calls):raise Refused('joint compiled driver requires owner one-frame Call extent; direct Epoch supports aggregates')
    default=[]
    for k,A in zip(D.keys,D.options):
        q,v=k;z=E.public[v]if q=='public'else E.cells.get(v,0);default.append(A.index(z))
    def build(M):
        P=[];R=[]
        for (kind,k),v in M.items():
            if kind=='public':
                if v!=E.public[k]:P.append((k,v))
            elif kind=='effect':
                if v!=E.cells.get(k,0):R.append((k,v))
            else:raise ValueError('actual RTA tied cell scope')
        J=E.trial(Edit(tuple(P),tuple(R)));return Priced(E.wire(J),J.raw)
    def price(p):return 8*(E.mandatory_bytes()-old_bytes)*S
    return fit(D,Fm,old_bytes,E.bits,source_token,old_token,build,verify,price,required_paid,
               records=records,conflict_records=conflict_records,default=default,price_cap=physical,
               accept=accept,pack=False,raw_upper=U,variable_order=lambda p:U.order)


def merge_edit(E,*,public=None,effect=None):
    P=dict(E.public);A=dict(E.effects)
    if public is not None:P[public[0]]=public[1]
    if effect is not None:A[effect[0]]=effect[1]
    return Edit(tuple(sorted(P.items())),tuple(sorted(A.items(),key=lambda x:(sig_wire(x[0][0]),x[0][1]))))

class ContrastProposals:
    """Source-induced *linked* edits from terminal row collisions on the
    same actual anonymous term DAG. Never assign a target label to an
    internal result. Ask only for a distinction between two actual terms,
    find an upstream differing typed input, then change the NEW reached
    shared operation row. Each proposed distinction is checked on ALL
    actual incidences (including upstream routes changed by the new row).

    A proposal set, not a complete inverse-program grammar. Same exact
    term identity/type width1 makes a distinction impossible in this
    carrier; omitted paths otherwise unresolved. Full paid score is Epoch.
    """
    def __init__(self,E,records):
        self.E=E;self.T=E.T;self.cap=records;self.writer={x.outputs[0]:i for i,x in enumerate(E.T.effects)}
        self.groups=defaultdict(list)
        for i,k in enumerate(E.c_keys):self.groups[k].append(i)
        self.fixed=len(self.writer)+len(self.E.c_keys)+len(self.groups);self.seen=set();self.counters=Counter()
        self.check(0)
    def check(self,n=0):
        if self.fixed+n+len(self.seen)>self.cap:raise Refused('actual linked contrast records')
        self.E.check(self.fixed+n+len(self.seen),1,'inverse actual term contrast')
    def value(self,J,i):return J.values.get(i,self.E.values[i])
    def key(self,J,i):return J.ekeys.get(i,self.E.e_keys[i])
    def separate(self,a,b):
        E=self.E;T=self.T;self.check()
        if a==b:return
        sort=T.atoms[a].sort
        if sort!=T.atoms[b].sort:raise ValueError('actual aligned argument types')
        if E.values[a]!=E.values[b]:yield Edit();return
        if E.K[sort]<2:return
        if a in E.public and b in E.public:
            for i,j in ((a,b),(b,a)):
                for z in range(E.K[sort]):
                    if z!=E.values[j]:yield Edit(((i,z),),())
            return
        if a not in self.writer or b not in self.writer:raise ValueError('actual anonymous RTA producer')
        i,j=self.writer[a],self.writer[b];X,Y=T.effects[i],T.effects[j]
        def extend(P):
            J=E.trial(P,False)
            av,bv=self.value(J,a),self.value(J,b)
            if av!=bv:yield P;return
            k,l=self.key(J,i),self.key(J,j)
            if k==l:return
            for cell,other in ((k,bv),(l,av)):
                for z in range(E.K[sort]):
                    if z==other:continue
                    Q=merge_edit(P,effect=(cell,z));self.counters['linked_semantic_trials']+=1
                    V=E.trial(Q,False)
                    if self.value(V,a)!=self.value(V,b):yield Q
        if E.e_keys[i]!=E.e_keys[j]:yield from extend(Edit());return
        # Same actual physical row but different symbolic input terms. A
        # signature equality implies aligned types/arity. Recurse down its
        # known acyclic argument DAG, then propose a genuinely new row.
        for u,v in zip((X.op,*X.args),(Y.op,*Y.args)):
            if u==v:continue
            for P in self.separate(u,v):yield from extend(P)
    def offers(self):
        E=self.E;S=E.bits
        # Exact independent-call ceiling minus current selected score is a
        # proposal priority. It is NOT a guaranteed gain or paid exclusion.
        rank=[]
        for k,A in self.groups.items():
            if len(A)<2 or len(E.hist[k].counts)<2:continue
            p=sum(self.T.calls[i].moments.upper(None,S)for i in A)-E.hist[k].score(E.row[k],E.answers)[0]
            rank.append((p,k,A));self.check(len(rank))
        rank.sort(key=lambda x:-x[0])
        for p,k,A in rank:
            # Pair alternatives are streamed, no guessed number/depth cap.
            for t,i in enumerate(A):
                X=self.T.calls[i];xi=dict(X.moments.counts);nx=X.moments.N
                for j in A[t+1:]:
                    Y=self.T.calls[j];yi=dict(Y.moments.counts);ny=Y.moments.N
                    self.check(1)
                    if all(xi.get(y,0)*ny==yi.get(y,0)*nx for y in xi.keys()|yi.keys()):continue
                    for a,b in zip((X.op,*X.args),(Y.op,*Y.args)):
                        if a==b:continue
                        for P in self.separate(a,b):
                            if not P.public and not P.effects:continue
                            h=(P.public,P.effects)
                            if h in self.seen:continue
                            self.check(1+len(P.public)+len(P.effects));self.seen.add(h)
                            self.counters['contrast_offers']+=1;yield P

