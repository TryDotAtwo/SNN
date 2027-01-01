"""All-use discrete learning of general typed positive causal kernels.

The executor/architecture owner supplies actual positive observed
trajectory circuits with ONE leaf per physical probability cell,
including true fresh operation draws and old/literal emission mixture
components. Shared leaf derivatives sum ALL occurrences, no independent
physical-cell copy or teacher labels. For same actual causal structure
and support, posterior expected counts give a Jensen finite edit lower
on the exact LOG observed likelihood. Structural/routing/support birth
requires real complete cover/compile or full replay.

This is a general EM/positive-circuit learner, not novelty of EM or
finite-state inference. Robust interval M-step maximizes a genuine
concave lower over each proper tied row. Physical code is built and
priced for every offered point; independent decoded full source replay
sole authority. No hidden input source, raw loader or runtime.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import ceil,floor,gcd
from functools import reduce
from collections import defaultdict
from types import MappingProxyType
from predictive_state_operations import ticks,Refused as WorkRefused
from joint_latent_parse import Refused
from latent_rule_provenance import Arena

REFUSALS=(Refused,WorkRefused,MemoryError,RecursionError)


def primitive(T):
    T=tuple(T)
    if not T or any(type(x)is not int or x<0 for x in T)or not any(T):raise ValueError('actual proper finite probability tickets')
    d=reduce(gcd,T);return tuple(x//d for x in T)


@dataclass(frozen=True)
class Row:
    key:tuple
    outcomes:tuple
    tickets:tuple
    reserve:object=None # required strictly positive outcome, e.g. -1 old
    def __post_init__(self):
        A=tuple(self.outcomes);T=primitive(self.tickets)
        if not A or len(A)!=len(T)or len(set(A))!=len(A)or any(x<=0 for x in T)or self.reserve is not None and self.reserve not in A:raise ValueError('actual fixed positive row support')
        object.__setattr__(self,'outcomes',A);object.__setattr__(self,'tickets',T)
    @property
    def probability(self):
        n=sum(self.tickets);return tuple(F(x,n)for x in self.tickets)
    def cells(self):return tuple(self.key+(a,)for a in self.outcomes)
    def law(self,tickets):
        T=primitive(tickets)
        if len(T)!=len(self.outcomes)or self.reserve is not None and not T[self.outcomes.index(self.reserve)]:raise ValueError('actual required positive reserve')
        n=sum(T);return tuple(F(x,n)for x in T)


def counts(x):
    q=tuple(tuple(map(F,z))for z in x)
    if any(len(z)!=2 or not 0<=z[0]<=z[1]for z in q):raise ValueError('actual directed nonnegative posterior expected counts')
    return q


def robust_point(p,C):
    """Exact continuous M-step for directed interval Jensen lower:
       f(q)=Σ [c_lo when q>=p else c_hi] ln(q/p).
    Each coordinate is concave; derivative decreases through kink at
    p. KKT multiplier lambda: q=c_lo/lambda above p, p inside
    [c_lo/p,c_hi/p], c_hi/lambda below p. Exact rational breakpoints.
    Coordinates with certified zero count may receive zero.
    """
    p=tuple(map(F,p));C=counts(C)
    if len(p)!=len(C)or not p or min(p)<=0 or sum(p)!=1:raise ValueError('actual proper positive M-step reference')
    if not any(a for a,b in C):return p
    lo=tuple(a/z for z,(a,b)in zip(p,C));hi=tuple(b/z for z,(a,b)in zip(p,C));B=tuple(sorted({x for x in lo+hi if x}));left=F(0)
    for right in B+(None,):
        r=(left+right)/2 if right is not None else left+1;A=F(0);D=F(0)
        for z,(a,b),l,h in zip(p,C,lo,hi):
            if r<l:A+=a
            elif r>h:A+=b
            else:D+=z
        if D==1 and not A:return p
        if D<1 and A:
            lam=A/(1-D)
            if lam>=left and (right is None or lam<=right):
                q=tuple(a/lam if lam<l else b/lam if lam>h else z for z,(a,b),l,h in zip(p,C,lo,hi))
                if min(q)<0 or sum(q)!=1:raise AssertionError('actual normalized robust M-step point')
                return q
        if right is None:break
        left=right
    raise AssertionError('actual robust concave simplex KKT root')


def jensen(row,C,tickets,bits):
    """Directed all-use finite log2 gain lower from actual posterior
    count boxes. For q_k=0 with possible old use, finite lower unknown.
    A zero with certified zero count has no surviving old source path
    contribution, so no log(0) term.
    """
    C=counts(C);p=row.probability;q=row.law(tickets)
    if len(C)!=len(p):raise ValueError('actual same complete physical row support')
    lo=hi=F(0)
    for a,b,(l,h)in zip(p,q,C):
        if not b:
            if h:return None
            continue
        x,y=ticks(b/a,bits);T=(l*x,l*y,h*x,h*y);lo+=min(T);hi+=max(T)
    return floor(lo),ceil(hi)


def tickets_for(p,D,*,positive=True,reserve=None):
    A=[ceil(D*x)for x in p]
    if positive:A=[max(1,x)for x in A]
    if reserve is not None:A[reserve]=max(1,A[reserve])
    return primitive(A)


def row_offers(row,C,bits):
    """Actual expected-count resolution, not arbitrary temperature.
    Ceil(D q*) ensures normalized q'_k>=D/(D+K) q*_k,
    so robust surrogate loss <=C_hi log2(1+K/D)
    <8 bits for D>3 C_hi K/16. ULEB plateaus offer cheaper
    encodings first; not global all-integer-row optimum.
    """
    C=counts(C);p=row.probability;q=robust_point(p,C);K=len(p);N=sum(b for a,b in C);D=1+floor(3*N*K/16);V=[D];z=127
    while z<D:V.append(z);z=128*(z+1)-1
    r=None if row.reserve is None else row.outcomes.index(row.reserve);A={row.tickets}
    for d in sorted(set(V)):
        A.add(tickets_for(q,d,reserve=r))
        if any(not z and not h for z,(l,h)in zip(q,C)):A.add(tickets_for(q,d,positive=False,reserve=r))
    # Midpoint expected M-step only a proposal under wider count boxes;
    # every actual candidate receives same exact Jensen/full score.
    m=tuple((a+b)/2 for a,b in C);s=sum(m)
    if s:
        for d in sorted(set(V)):A.add(tickets_for(tuple(x/s for x in m),d,reserve=r))
    return tuple(sorted(((T,jensen(row,C,T,bits))for T in A),key=lambda a:(a[1] is None,0 if a[1] is None else -a[1][0],sum(a[0]),a[0])))


@dataclass(frozen=True)
class Evaluation:
    cp:bytes
    raw:tuple # directed complete log2 relative score in declared ticks
    counts:object # physical cell key -> actual posterior interval
    bits:int
    source_token:object
    old_token:object
    events:int
    complete:bool=True


class Binding:
    """Actual LSP1 physical row identities, not equality-by-current
    value. Prior, head default/override reserve/literal, op default
    or explicit joint input row. Coordinate maps deterministic.
    Replacing a row with identical actual default may compact the
    encoded override, same semantic point retained at old circuit.
    """
    def __init__(self,M):
        self.M=M;A=[]
        def tk(key,t):A.append(Row(key,tuple(i for i,n in t.terms),tuple(n for i,n in t.terms)))
        def em(key,t):A.append(Row(key,(-1,)+tuple(i for i,n in t.extra),(t.reserve,)+tuple(n for i,n in t.extra),-1))
        tk(('prior',),M.prior)
        for i,h in enumerate(M.heads):
            em(('head',i,-1),h.default)
            for j,r in h.rows:em(('head',i,j),r)
        for i,o in enumerate(M.ops):
            if o.default is None:continue
            tk(('op',i,-1),o.default)
            for j,r in o.rows:tk(('op',i,j),r)
        self.rows=tuple(A);self.I={r.key:r for r in A};self.schema=tuple((r.key,r.outcomes)for r in A)
        if len(self.I)!=len(A):raise AssertionError('distinct actual physical parameter rows')
    def values(self,edits=()):
        A=dict(edits)
        if not set(A)<=set(self.I):raise ValueError('actual offered physical row identities')
        return {k:v for r in self.rows for k,v in zip(r.cells(),r.law(A.get(r.key,r.tickets)))}
    def count_rows(self,E):
        if E.cp!=self.M.wire()or not E.complete or set(E.counts)!=set(self.values()):raise ValueError('actual complete physical source adjoint at this decoded CP')
        return {r.key:counts(E.counts[k]for k in r.cells())for r in self.rows}
    def materialize(self,edits):
        from latent_stack_language import Model,Tickets,Emission,Head,Op
        D=dict(edits)
        if not set(D)<=set(self.I):raise ValueError('actual physical row edit')
        def tk(k,t):
            r=self.I[k];T=primitive(D.get(k,r.tickets));r.law(T)
            return Tickets(tuple((i,n)for i,n in zip(r.outcomes,T)if n))
        def em(k,t):
            r=self.I[k];T=primitive(D.get(k,r.tickets));r.law(T)
            return Emission(T[0],tuple((i,n)for i,n in zip(r.outcomes[1:],T[1:])if n))
        M=self.M;p=tk(('prior',),M.prior);H=[];O=[]
        for i,h in enumerate(M.heads):H.append(Head(em(('head',i,-1),h.default),tuple((j,em(('head',i,j),r))for j,r in h.rows)))
        for i,o in enumerate(M.ops):
            if o.default is None:O.append(o)
            else:O.append(Op(o.mode,o.inputs,o.output,tk(('op',i,-1),o.default),tuple((j,tk(('op',i,j),r))for j,r in o.rows)))
        Z=Model(M.old,M.bank,M.features,M.reset,M.segment_limit,M.types,M.initial,p,tuple(H),tuple(O),M.programs,M.rules,M.mode)
        from latent_model_wrappers import replace_inner
        return replace_inner(M,Z)
    def effective_values(self,candidate):
        """Old support circuit rebind after actual canonical default
        row merging. Any new positive output not in old support
        requires new source circuit; do not silently discard.
        Same structural/source dispatch must be explicitly proved.
        """
        M=self.M
        if candidate.structural()!=M.structural():raise Refused('actual changed typed operation topology requires new source circuit')
        for a,b in zip(M.heads,candidate.heads):
            if not {j for j,r in b.rows}<={j for j,r in a.rows}:raise Refused('actual new head override requires new circuit')
        for a,b in zip(M.ops,candidate.ops):
            if (a.default is None)!=(b.default is None):raise Refused('actual changed coordinate/table operation')
            if a.default is None:
                if a.coords!=b.coords:raise Refused('actual changed deterministic operation requires new circuit')
            elif not {j for j,r in b.rows}<={j for j,r in a.rows}:raise Refused('actual new operation override requires new circuit')
        A={}
        for r in self.rows:
            k=r.key
            if k[0]=='prior':x=candidate.prior;D=dict(x.terms)
            elif k[0]=='head':
                h=candidate.heads[k[1]];x=h.default if k[2]<0 else dict(h.rows).get(k[2],h.default);D={-1:x.reserve,**dict(x.extra)}
            else:
                o=candidate.ops[k[1]];x=o.default if k[2]<0 else dict(o.rows).get(k[2],o.default)
                if x is None:raise Refused('actual changed operation support/coordinate structure')
                D=dict(x.terms)
            if not set(D)<=set(r.outcomes):raise Refused('actual new positive parameter support requires new source circuit')
            n=sum(D.values())
            for a,c in zip(r.outcomes,r.cells()):A[c]=F(D.get(a,0),n)
        return A


def from_factor_result(binding,result,slot_by_key,L,*,cp,bits,source_token,old_token,events,owner_certified=False):
    """Optional actual reusable positive DAG executor adapter.
    Result gradient=∂Σcount ln Z/∂slot, same complete source/reset
    roots. Multiply physical value once for each actual tied cell.
    """
    from reusable_factor_graph import root_ticks,posterior_counts
    if owner_certified is not True or binding.M.mode!=0 or cp!=binding.M.wire():raise ValueError('actual complete attached source circuit/physical model receipt')
    V=binding.values()
    if L.log_bits!=bits:raise ValueError('actual same directed source log grid')
    if set(slot_by_key)!=set(V)or len(set(slot_by_key.values()))!=len(V):raise ValueError('actual unique physical parameter leaf binding')
    A=posterior_counts(result,{slot_by_key[k]:v for k,v in V.items()},L);C={k:A[j]for k,j in slot_by_key.items()}
    q=root_ticks(result,L)
    if q[0] is None or q[1] is None:raise Refused('actual positive complete source likelihood')
    return Evaluation(bytes(cp),q,MappingProxyType(C),bits,source_token,old_token,events,True)


@dataclass(frozen=True)
class Offer:
    model:object
    cp:bytes
    edits:tuple
    lower:object # Jensen finite raw delta lower, None unresolved
    paid_lower:object


class Learner:
    """Actual source operation-row fitting independent of executor.
    All old-support finite EM lower witnesses and actual code. No
    likelihood exclusion from a negative lower; full score/receipt
    required. Linked simultaneous map updates use one OLD posterior,
    so every tied use and every changed row included exactly.
    """
    def __init__(self,B,E,*,base,source_token,old_token,events,L,W):
        if not E.complete or E.cp!=B.M.wire()or E.source_token!=source_token or E.old_token!=old_token or E.events!=events or E.raw[0]>E.raw[1]:raise ValueError('actual complete fixed incumbent source receipt')
        self.B=B;self.E=E;self.base=bytes(base);self.source_token=source_token;self.old_token=old_token;self.events=events;self.L=L;self.W=W;self.C=B.count_rows(E);self.S=1<<E.bits;self.A=Arena(L);self.offers={}
    def close(self):self.offers.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def offer(self,edits,*,physical=None):
        D={k:primitive(t)for k,t in dict(edits).items()if tuple(t)!=self.B.I[k].tickets}
        if not D:return None
        m=self.B.materialize(D);cp=m.wire()
        if physical is not None and len(cp)>physical:return None
        old=self.offers.get(cp)
        if old is not None:return old
        J=0
        for k,t in D.items():
            q=jensen(self.B.I[k],self.C[k],t,self.E.bits)
            if q is None:J=None;break
            J+=q[0]
        a=None if J is None else self.E.raw[0]+J-8*self.S*(len(cp)-len(self.base));self.A.add(3+len(cp)+sum(1+len(t)for t in D.values()));x=Offer(m,cp,tuple(sorted(D.items())),J,a);self.offers[cp]=x;return x
    def acquire(self,*,physical=None):
        """Each exact actual physical row and one linked robust joint
        proposal (simultaneous OLD-posterior Jensen valid). Also
        source-neutral/default merging candidate for same supported
        outcome subset. Not all structural/rate combinations.
        """
        D={}
        for r in self.B.rows:
            Q=row_offers(r,self.C[r.key],self.E.bits);best=None
            for t,j in Q:
                self.W.charge(1,kind='actual full physical tied-row offer')
                q=self.offer({r.key:t},physical=physical)
                if q is not None and j is not None and j[0]>0 and (best is None or j[0]>best[0]):best=(j[0],t)
            if best is not None:D[r.key]=best[1]
            if r.key[0]in('head','op')and r.key[2]>=0:
                z=self.B.I[r.key[:2]+(-1,)];V=dict(zip(z.outcomes,z.tickets))
                if set(V)<=set(r.outcomes):
                    t=tuple(V.get(a,0)for a in r.outcomes);self.offer({r.key:t},physical=physical)
        if D:self.offer(D,physical=physical)
        return tuple(sorted(self.offers.values(),key=lambda q:(q.paid_lower is None,0 if q.paid_lower is None else -q.paid_lower,len(q.cp),q.cp)))
    def verify(self,offer,receipt,*,incumbent_upper=None):
        """Independent actual decoder/source execution; source
        proof alone not a claimed learned checkpoint. Strict robust
        paid improvement over incumbent U (or caller paired bound).
        """
        if not isinstance(offer,Offer)or self.offers.get(offer.cp)is not offer or not isinstance(receipt,Evaluation)or not receipt.complete or receipt.cp!=offer.cp or receipt.bits!=self.E.bits or receipt.source_token!=self.source_token or receipt.old_token!=self.old_token or receipt.events!=self.events or receipt.raw[0]>receipt.raw[1]:raise ValueError('actual independent complete decoded candidate receipt')
        fee=8*self.S*(len(offer.cp)-len(self.base));p=(receipt.raw[0]-fee,receipt.raw[1]-fee)
        U=self.E.raw[1]-8*self.S*(len(self.E.cp)-len(self.base))if incumbent_upper is None else incumbent_upper
        return dict(accept=p[0]>U,paid=p,incumbent_upper=U,raw=receipt.raw,cp=offer.cp)
