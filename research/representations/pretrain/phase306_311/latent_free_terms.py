"""Actual source free algebra of deterministic typed causal operations.

The SAME complete public LSP/LKP schedule (arbitrary arity push/
replace) creates a typed term DAG: prior root or physical Op applied
to ordered actual child term IDs. Every deterministic finite carrier
interpretation of these SAME physical operations factors through the
term DAG, independently of its state dimensions/representation.
Hence a free proper head per observed term gives a rigorous source
all-deterministic upper for this schedule. New public input/dispatch,
stochastic shared draw identity or non-deterministic prior require
their actual source graph; no false latent exclusion.

Actual raw predictive target moments attached to pre-event terms only.
No answer labels or future term in the causal provider. Later state
births can reuse all additive source moments and exact term replay.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from math import ceil
from array import array
from types import SimpleNamespace
from latent_rule_provenance import Arena
from latent_neutral_heads import RowStats,Hit,Bin
from pst_exposure_upper import Stats,mixture_upper
from predictive_state_operations import ticks
from joint_latent_parse import Refused


@dataclass(frozen=True)
class Term:
    type:int
    op:int # -1 initial deterministic root
    args:tuple


def merge_row(A,B,H):
    """Actual additive directed occupation/inverse moments from
    disjoint source term occurrences. Optional complete dyadic bins
    merge if both charts complete, otherwise global true fallback.
    """
    if A.S!=B.S:raise ValueError('same directed source grid')
    A.nl+=B.nl;A.nh+=B.nh
    for y,b in B.Y.items():
        a=A.Y.get(y)
        if a is None:H.add(7);a=Hit(A.bins);A.Y[y]=a
        a.nl+=b.nl;a.nh+=b.nh;a.jl+=b.jl;a.jh+=b.jh;a.vh+=b.vh;a.hm=max(a.hm,b.hm)
        if a.bins is None:continue
        if b.bins is None:H.drop(7*len(a.bins));a.bins=None;continue
        for k,q in b.bins.items():
            z=a.bins.get(k)
            if z is None:H.add(7);z=Bin();a.bins[k]=z
            z.nl+=q.nl;z.nh+=q.nh;z.jl+=q.jl;z.jh+=q.jh;z.a=q.a if z.a is None else min(z.a,q.a);z.b=max(z.b,q.b)


def free_upper(R,bits):
    """Actual deterministic term occupations are exactly one, so
    integer count n and directed inverse moments J match Stats.
    """
    S=R.S;D=Stats(S)
    for y,h in R.Y.items():
        if h.nl!=h.nh or h.nl%S:raise AssertionError('actual deterministic source term count')
        D.add(y,h.nl//S,h.jh)
    return mixture_upper(D,bits)[0]


class DAG:
    def __init__(self,M,bits,L,W,source_token,old_token,expected,*,bins=True,retain_event_ids=True):
        if source_token is None or old_token is None or type(expected)is not int or expected<1 or len(M.prior.terms)!=1 or any(h.default.extra or any(r.extra for i,r in h.rows)for h in M.heads)or M.mode!=0:raise ValueError('actual deterministic neutral typed source')
        self.M=M;self.bits=bits;self.S=1<<bits;self.L=L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.expected=expected;self.bins=bool(bins);self.A=Arena(L);self.terms=[];self.I={};self.R={};self.counts=Counter();self.n=0;self.sealed=False;self.valid=True;self.raw=0;self.events=array('I')if retain_event_ids and array('I').itemsize==4 else [] if retain_event_ids else None
        try:
            self.A.add(1);self.root=self._term(M.initial,-1,());self.stack=[self.root]
        except BaseException:self.close();raise
    def _term(self,t,o,args):
        z=Term(t,o,tuple(args));j=self.I.get(z)
        if j is None:self.A.add(4+len(args));j=len(self.terms);self.I[z]=j;self.terms.append(z)
        return j
    def close(self):self.valid=False;self.sealed=False;self.terms.clear();self.I.clear();self.R.clear();self.stack.clear();self.counts.clear();self.events=None;self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def add_schedule(self,y,b,operations,reset,*,owner_certified=False):
        if type(reset)is not bool:raise ValueError('actual observed source reset flag')
        if not self.valid:raise Refused('actual source term chart invalidated')
        return self.add(SimpleNamespace(type=self.terms[self.stack[-1]].type,depth=len(self.stack),y=y,old=b,operations=tuple(operations),reset=bool(reset)),owner_certified=owner_certified)
    def add(self,e,*,owner_certified=False):
        if not self.valid or self.sealed or self.n>=self.expected or owner_certified is not True:raise ValueError('actual complete causal operation schedule receipt')
        try:
            if e.depth!=len(self.stack)or e.type!=self.terms[self.stack[-1]].type or type(e.y)is not int or not 0<=e.y<=256:raise ValueError('actual same typed pre-event source stack')
            p=tuple(map(F,e.old))
            if not 0<p[0]<=p[1]<=1:raise ValueError('actual positive strongest old source target')
            self.W.charge(1,kind='actual pre-event free-term raw source moment');self.L.charge(1)
            j=self.stack[-1];H=self.R.get(j)
            if self.events is not None:
                self.A.add(1)
                if isinstance(self.events,array)and j>=1<<32:
                    self.A.add(len(self.events))
                    try:self.events=list(self.events)
                    finally:self.A.drop(len(self.events))
                self.events.append(j)
            if H is None:self.A.add(3);H=RowStats(self.S,self.bins);self.R[j]=H
            H.add(e.y,(F(1),F(1)),p,self.A);self.counts[j]+=1;self.raw+=ticks(1/p[0],self.bits)[1]
            for o in e.operations:
                if type(o)is not int or not 0<=o<len(self.M.ops):raise ValueError('actual physical operation ID')
                a=self.M.ops[o];k=len(a.inputs)
                if len(self.stack)<k or tuple(self.terms[j].type for j in self.stack[-k:])!=a.inputs:raise ValueError('actual typed operation effect')
                z=self._term(a.output,o,tuple(self.stack[-k:]));self.W.charge(1+k,kind='actual causal free-term operation')
                if a.mode:
                    self.A.add(1);self.stack.append(z)
                else:
                    if k>1:self.A.drop(k-1)
                    self.stack[-k:]=[z]
            if e.reset:
                if len(self.stack)>1:self.A.drop(len(self.stack)-1)
                self.stack=[self.root]
            self.n+=1
        except BaseException:self.close();raise
    def seal(self):
        if not self.valid or self.sealed or self.n!=self.expected or self.events is not None and len(self.events)!=self.expected:raise ValueError('actual complete source free-term extent')
        self.sealed=True;return self
    def profile(self,colors,arena=None):
        if not self.valid or not self.sealed or len(colors)!=len(self.terms):raise ValueError('actual complete deterministic term interpretation')
        H=Arena(self.L)if arena is None else arena;D={}
        try:
            for i,R in self.R.items():
                self.W.charge(1+len(R.Y)+sum(len(h.bins)for h in R.Y.values()if h.bins is not None),kind='actual pooled deterministic term moments')
                k=(self.terms[i].type,colors[i]);q=D.get(k)
                if q is None:H.add(3);q=RowStats(self.S,self.bins);D[k]=q
                merge_row(q,R,H)
            U=min(self.raw,sum(free_upper(r,self.bits)for r in D.values()))
            # caller owns returned profile record after this scope;
            # actual physical cap/rescore required before retention.
            return D,U
        finally:
            if arena is None:H.close()
    def summary(self):
        if not self.valid or not self.sealed:raise ValueError('actual complete source free-term table')
        self.W.charge(sum(1+len(R.Y)for R in self.R.values()),kind='actual free universal deterministic term bound');U=min(self.raw,sum(free_upper(R,self.bits)for R in self.R.values()));_,T=self.profile((0,)*len(self.terms));_,O=self.profile(tuple(t.op for t in self.terms))
        # Same fixed public shape/route/physical op count only: unit
        # empty axes, point prior, neutral heads and empty-coordinate
        # operation payloads are each minimal in this explicit codec.
        # No lower over arbitrary alternate dispatch/compaction.
        return dict(events=self.n,terms=len(self.terms),observed_terms=len(self.R),type_only_upper=T,constructor_upper=O,all_deterministic_upper=U,raw_ceiling=self.raw,largest_term=max(self.counts.values()),mandatory_same_schedule_bytes=len(Algebra.unit(self.M).materialize(self.M).wire()),scope='all deterministic finite typed operation interpretations of SAME public schedule and old-relative head, NOT stochastic latent')


@dataclass(frozen=True)
class Map:
    default:int
    rows:tuple=() # (actual ordered input state tuple, output state)
    def __post_init__(self):
        A=tuple(sorted((tuple(x),v)for x,v in self.rows if v!=self.default))
        if type(self.default)is not int or self.default<0 or len({x for x,v in A})!=len(A)or any(type(v)is not int or v<0 or any(type(j)is not int or j<0 for j in x)for x,v in A):raise ValueError('actual finite deterministic operation table')
        object.__setattr__(self,'rows',A)
    def apply(self,x):return dict(self.rows).get(tuple(x),self.default)
    def patch(self,x,y):
        D=dict(self.rows);D[tuple(x)]=y;return Map(self.default,tuple(D.items()))


@dataclass(frozen=True)
class Algebra:
    dims:tuple
    initial:int
    maps:tuple
    @classmethod
    def unit(cls,M):return cls((1,)*len(M.types),0,tuple(Map(0)for _ in M.ops))
    def check(self,M):
        if len(self.dims)!=len(M.types)or len(self.maps)!=len(M.ops)or any(type(k)is not int or k<1 for k in self.dims)or not 0<=self.initial<self.dims[M.initial]:raise ValueError('actual deterministic finite typed algebra')
        for o,r in zip(M.ops,self.maps):
            d=self.dims[o.output]
            if not 0<=r.default<d or any(len(x)!=len(o.inputs)or any(not 0<=j<self.dims[t]for t,j in zip(o.inputs,x))or not 0<=v<d for x,v in r.rows):raise ValueError('actual complete proper typed state map')
    def colors(self,D):
        self.check(D.M);A=[];H=Arena(D.L);C=None
        try:
            try:
                H.add(sum(1+sum(1+len(x)for x,v in r.rows)for r in self.maps));D.W.charge(sum(1+len(r.rows)for r in self.maps),kind='actual shared deterministic row chart')
                C=tuple(dict(r.rows)for r in self.maps)
            except Refused:H.close();C=None
            for t in D.terms:
                D.W.charge(1+len(t.args),kind='actual all-use term operation interpretation')
                if t.op<0:A.append(self.initial);continue
                r=self.maps[t.op];x=tuple(A[j]for j in t.args)
                if C is None:D.W.charge(1+len(r.rows),kind='actual direct finite row lookup');A.append(r.apply(x))
                else:A.append(C[t.op].get(x,r.default))
            return tuple(A)
        finally:H.close()
    def birth(self,M,t,parent,L,records):
        """One new state projecting to actual existing parent color.
        All old operation outputs preserved on projected inputs;
        new state initially unreachable until a linked row/initial
        edit. Expand actual sparse overrides only.
        """
        if not 0<=t<len(self.dims)or not 0<=parent<self.dims[t]:raise ValueError('actual neutral deterministic state birth')
        d=list(self.dims);k=d[t];d[t]+=1;A=[];n=0;H=Arena(L)
        from itertools import product
        try:
            for o,r in zip(M.ops,self.maps):
                R=[]
                for x,v in r.rows:
                    q=sum(j==t and u==parent for j,u in zip(o.inputs,x));z=1
                    for _ in range(q):
                        if z>records//2:raise Refused('actual neutral row lift extent')
                        z*=2
                    if z>records-n:raise Refused('actual lifted deterministic operation records')
                    for X in product(*((u,k)if j==t and u==parent else(u,)for j,u in zip(o.inputs,x))):
                        H.add(1+len(X));n+=1;R.append((X,v))
                A.append(Map(r.default,tuple(R)))
            return Algebra(tuple(d),self.initial,tuple(A)),k
        finally:H.close()
    def edit(self,op,row,out):
        A=list(self.maps);A[op]=Map(out)if row is None else A[op].patch(row,out);return Algebra(self.dims,self.initial,tuple(A))
    def materialize(self,M):
        from latent_stack_language import Model,Type,Tickets,Emission,Head,Op
        self.check(M);T=tuple(Type(())if k==1 else Type((k,))for k in self.dims);H=tuple(Head(Emission(1))for _ in T);O=[]
        from math import prod
        def flat(x,D):
            z=0
            for j,k in zip(x,D):z=z*k+j
            return z
        for o,r in zip(M.ops,self.maps):
            D=tuple(self.dims[t]for t in o.inputs);K=self.dims[o.output];A=[Op(o.mode,o.inputs,o.output,Tickets(((r.default,1),)),tuple((flat(x,D),Tickets(((v,1),)))for x,v in r.rows))]
            if K==1:A.append(Op(o.mode,o.inputs,o.output,None,(),()))
            elif not r.rows:A.append(Op(o.mode,o.inputs,o.output,None,(),(2*r.default+1,)))
            # Exact native coordinate-copy test without full finite
            # Cartesian table: count every default input violating the
            # proposed projection and require all covered by overrides.
            for j,k in enumerate(D):
                if k!=K or K==1:continue
                if all(v==x[j]for x,v in r.rows)and sum(x[j]!=r.default for x,v in r.rows)==(K-1)*prod(D[:j]+D[j+1:]):
                    pos=sum(k>1 for k in D[:j]);A.append(Op(o.mode,o.inputs,o.output,None,(),(2*pos,)))
            O.append(min(A,key=lambda a:(len(a.wire()),a.wire())))
        Z=Model(M.old,M.bank,M.features,M.reset,M.segment_limit,T,M.initial,Tickets(((self.initial,1),)),H,tuple(O),M.programs,M.rules,0)
        from latent_model_wrappers import replace_inner
        return replace_inner(M,Z)


def split_row(D,Q,o,args,parent,records):
    t=D.M.ops[o].output;A,k=Q.birth(D.M,t,parent,D.L,records);return A.edit(o,args,k)


def separate(D,Q,u,v,records):
    """Construct one linked source term distinction. Same physical
    op and identical current operand colors first requires actual
    child distinction; only necessary types enlarged. Recompute full
    actual term colors after each linked edit; if an all-use edit
    destroys the desired difference, admit no false witness.
    Finite proposal, not shortest/all-separation exclusion.
    """
    if not 0<=u<len(D.terms)or not 0<=v<len(D.terms)or D.terms[u].type!=D.terms[v].type or u==v:raise ValueError('actual distinct same typed source terms')
    C=Q.colors(D)
    if C[u]!=C[v]:return Q
    a,b=D.terms[u],D.terms[v]
    if a.op==b.op:
        if a.op<0:return None
        x=tuple(C[j]for j in a.args);y=tuple(C[j]for j in b.args)
        if x==y:
            for j,k in zip(a.args,b.args):
                if j==k:continue
                Z=separate(D,Q,j,k,records)
                if Z is None:continue
                R=Z.colors(D)
                if R[u]!=R[v]:return Z
                if tuple(R[j]for j in a.args)!=tuple(R[j]for j in b.args):
                    Q=Z;C=R;break
            else:return None
    # One actual output row birth; try either physical orientation if
    # the changed downstream source routing also alters the other term.
    for i in (u,v):
        t=D.terms[i]
        if t.op<0:continue
        Z=split_row(D,Q,t.op,tuple(C[j]for j in t.args),C[i],records);R=Z.colors(D)
        if R[u]!=R[v]:return Z
    return None


def demands(D,Q):
    """Source-born residual contrasts within a current same-type/
    same-state term group. Positive raw derivative for observed byte
    y in one term, certified negative in another. No O(T²) all-pair
    pass: retain strongest positive per actual y and find largest
    opposing exposed term. Proposal priority only.
    """
    C=Q.colors(D);G=defaultdict(list);P={}
    for i,R in D.R.items():
        k=D.terms[i].type,C[i];G[k].append(i)
        for y in R.Y:
            l,h=R.derivative(y)
            if l>0:
                z=k,y
                if z not in P or l>P[z][0]:P[z]=l,i
    for A in G.values():A.sort(key=lambda i:-D.counts[i])
    R=[]
    for (k,y),(l,i)in P.items():
        for j in G[k]:
            D.W.charge(1,kind='actual opposite source term residual')
            if j==i:continue
            a,b=D.R[j].derivative(y)
            if b<0:R.append((min(l,-b),i,j,y));break
    return tuple(sorted(R,reverse=True))


def head_model(M,rows):
    from latent_stack_language import Model,Head,Emission
    H=[]
    for t,d in enumerate(M.types):
        Q={i:r for (j,i),r in rows.items()if j==t};A={Emission(1),*Q.values()}if len(Q)==d.dim else {Emission(1)}
        H.append(min((Head(r,tuple(sorted(Q.items())))for r in A),key=lambda x:(len(x.wire()),x.wire())))
    Z=Model(M.old,M.bank,M.features,M.reset,M.segment_limit,M.types,M.initial,M.prior,tuple(H),M.ops,M.programs,M.rules,0)
    from latent_model_wrappers import replace_inner
    return replace_inner(M,Z)


def score_algebra(D,Q,*,physical=None):
    """Full actual deterministic source state partition, exact proper
    all-head Jensen upper and actual finite proper head CP lower.
    Independent decoded source replay remains required for acceptance.
    """
    H=Arena(D.L)
    try:return _score_algebra(D,Q,physical,H)
    finally:H.close()

def _score_algebra(D,Q,physical,H):
    M=Q.materialize(D.M);base=len(M.old);S=D.S;C=Q.colors(D);P,U=D.profile(C,H);fee=8*S*(len(M.wire())-base)
    R=dict(algebra=Q,upper=U,paid_upper=U-fee,states=Q.dims,neutral_bytes=len(M.wire()),best=None)
    if U<=fee or physical is not None and len(M.wire())>physical:return R
    # Every actual row proposal gets complete physical CP. Linked
    # best raw lower per state, plus each individually worthwhile
    # row. No global all-rate discrete optimum.
    best=None;allrows={}
    def offer(A,l):
        nonlocal best
        N=head_model(M,A);cp=N.wire()
        if physical is not None and len(cp)>physical:return
        paid=l-8*S*(len(cp)-base)
        if best is None or paid>best['paid_lower']:best=dict(model=N,cp=cp,lower=l,paid_lower=paid)
    for k,q in P.items():
        A=q.proposals(D.bits)
        for r,l in A:
            if r.extra and l>0:offer({k:r},l)
        r,l=A[0]
        if r.extra and l>0:allrows[k]=r,l
    if allrows:offer({k:r for k,(r,l)in allrows.items()},sum(l for r,l in allrows.values()))
    R['best']=best;return R


def constructor_offers(D,Q,records):
    """Actual source encountered physical constructor/row births,
    not all unobserved input tuples. First unit algebra also permits
    one full constructor constant state; actual linked deeper terms
    use separate/demands. Every proposal replays the full term DAG.
    """
    C=Q.colors(D);R={}
    for i,t in enumerate(D.terms):
        if t.op>=0:R.setdefault((t.op,tuple(C[j]for j in t.args),C[i]),0);R[(t.op,tuple(C[j]for j in t.args),C[i])]+=D.counts[i]
    seen=set()
    for (o,x,c),n in sorted(R.items(),key=lambda a:-a[1]):
        D.W.charge(1,kind='actual encountered deterministic operation row')
        A=split_row(D,Q,o,x,c,records)
        if A not in seen:seen.add(A);yield A
        if all(k==1 for k in Q.dims):
            B,k=Q.birth(D.M,D.M.ops[o].output,c,D.L,records);B=B.edit(o,None,k)
            if B not in seen:seen.add(B);yield B


def exact_score(D,Q,M,source,*,source_token,old_token,owner_certified=False):
    """Complete actual decoded deterministic row likelihood over the
    SAME immutable source term incidence and strongest old target
    stream. No repeated old provider or context graph extraction.
    The candidate's actual prior/operation/structural law must match
    Q's independently materialized deterministic interpretation.
    """
    if not D.valid or not D.sealed or D.events is None or owner_certified is not True or source_token!=D.source_token or old_token!=D.old_token:raise ValueError('actual complete same immutable term incidence and source target receipt')
    A=Q.materialize(D.M)
    if M.structural()!=A.structural()or M.ops!=A.ops or M.prior!=A.prior or M.old!=A.old or M.mode:raise ValueError('actual same deployed deterministic typed operation law')
    C=Q.colors(D);lo=hi=n=0
    for y,b in source:
        if n>=D.n or type(y)is not int or not 0<=y<=256:raise ValueError('actual complete chronological byte/STOP source')
        x,h=map(F,b)
        if not 0<x<=h<=1:raise ValueError('actual positive strongest old target')
        i=D.events[n];t=D.terms[i].type;r=M.heads[t];z=dict(r.rows).get(C[i],r.default);a=F(z.reserve,z.total);g=F(dict(z.extra).get(y,0),z.total)
        lo+=ticks(a+g/h,D.bits)[0];hi+=ticks(a+g/x,D.bits)[1];D.W.charge(1,kind='actual decoded deterministic all-use head score');n+=1
    if n!=D.n:raise ValueError('actual full source target extent')
    fee=8*D.S*(len(M.wire())-len(M.old));return dict(raw=(lo,hi),paid=(lo-fee,hi-fee),events=n,complete=True,cp=M.wire())
