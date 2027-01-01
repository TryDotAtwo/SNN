"""Exact source enriched content-term DAG for deterministic LCP edits.

Same actual structural LKP schedule, public type signatures. Each
constructor records actual CURRENT public content and own saved public
content of all consumed blocks. Canonical raw content IDs are private
source provenance only, NEVER deployed code labels. For ANY finite
deterministic content Code/Router/typed operation interpretation on
this fixed structural schedule, one topological traversal maps every
source term to its actual state. Raw old target moments pooled once by
actual pre-event content term; arbitrary code edits no raw replay.

Inverse residual contrasts trace collided actual constructors to
discriminating public argument positions. Source-born candidate
predicate, anonymous code split and shared operation clone, not
teacher state labels. Full physical CP and exact all-use score authority.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter,deque
from causal_native_package import index
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_free_terms import DAG as BaseDAG,free_upper
from latent_content_code import predicates,Test
from latent_stack_content import Model

@dataclass(frozen=True)
class PublicValue:
    features:tuple
    y:int

@dataclass(frozen=True)
class Term:
    type:int
    op:int # structural actual op ID; -1 initial root
    args:tuple # actual ordered child term IDs
    content:tuple # (current public content ID,saved per input block)

class DAG(BaseDAG):
    """Actual enriched constructor algebra, same root/reset clock.
    Source owner supplies exact structural LKS1 program schedule and
    actual current prebyte Feature values and observed target. Source
    root raw-symbol route may use features=() without extra extraction.
    General feature code requires actual complete selected Feature bank."""
    def __init__(self,M,bits,L,W,source_token,old_token,expected,*,bins=True,retain_event_ids=True):
        self.public=[None];self.P={};self.meta=[0];self.current=None
        super().__init__(M,bits,L,W,source_token,old_token,expected,bins=bins,retain_event_ids=retain_event_ids)
        self.A.add(2)
    def _content(self,V,y):
        if type(V)is not tuple or len(V)!=len(self.M.features)or any(x is not None and type(x)is not bytes for x in V)or type(y)is not int or not 0<=y<=256:raise ValueError("actual complete public content vector")
        p=PublicValue(V,y);j=self.P.get(p)
        if j is None:self.A.add(3+sum(1+(0 if w is None else len(w))for w in V));j=len(self.public);self.P[p]=j;self.public.append(p)
        return j
    def _term(self,t,o,args):
        if o<0:K=()
        else:
            if self.current is None:raise ValueError("actual observed current content")
            a=self.M.ops[o];n=len(a.inputs)
            if len(self.meta)<n:raise AssertionError("actual aligned source content metadata")
            S=tuple(self.meta[-n:]);K=(self.current,)+S
            if a.mode:self.A.add(1);self.meta.append(self.current)
            else:
                if n>1:self.A.drop(n-1)
                self.meta[-n:]=[S[0]]
        z=Term(t,o,tuple(args),K);j=self.I.get(z)
        if j is None:self.A.add(4+len(args)+len(K));j=len(self.terms);self.I[z]=j;self.terms.append(z)
        return j
    def add_schedule(self,y,b,operations,reset,*,features=(),owner_certified=False):
        if not self.valid or self.sealed or owner_certified is not True or len(self.meta)!=len(self.stack):raise ValueError("actual complete aligned structural source")
        try:
            self.current=self._content(features,y)
            super().add_schedule(y,b,operations,reset,owner_certified=True)
            if reset:
                if len(self.meta)>1:self.A.drop(len(self.meta)-1)
                self.meta=[0]
            if len(self.meta)!=len(self.stack):raise AssertionError("actual content/latent stack alignment")
            self.current=None
        except BaseException:self.close();raise
    def close(self):
        self.public.clear();self.P.clear();self.meta.clear();self.current=None;super().close()
    def summary(self):
        if not self.valid or not self.sealed:raise ValueError("actual complete enriched source")
        U=min(self.raw,sum(free_upper(R,self.bits)for R in self.R.values()))
        return dict(events=self.n,terms=len(self.terms),observed_terms=len(self.R),unique_public=len(self.public)-1,raw_ceiling=self.raw,all_deterministic_content_upper=U,
                    scope="any deterministic finite typed content-code/operation interpretation on SAME structural scheduler+complete actual public arguments, no stochastic exclusion")

def check(D,M):
    if not D.valid or not D.sealed or not isinstance(M,Model)or M.mode or len(M.prior.terms)!=1:raise ValueError("actual complete deterministic content interpretation")
    N=D.M;B=M.base
    def sig(X):return tuple((o.mode,o.inputs,o.output)for o in X.ops)
    if N.old!=M.old or N.G.wire()!=M.G.wire()or N.bank.wire()!=M.bank.wire()or N.features!=M.features or N.reset!=M.reset or N.segment_limit!=M.segment_limit or len(N.types)!=len(M.types)or N.initial!=M.initial or N.policy!=B.policy or N.programs!=B.programs or N.rules!=B.rules or sig(N)!=sig(B)[:len(N.ops)]:raise ValueError("actual same structural key law/public arguments; replay required")

def deterministic(M,i,X):
    o=M.ops[i];T=tuple(M.types[j]for j in o.inputs);O=M.types[o.output]
    if o.default is None:
        A=tuple(v for t,z in zip(T,X)for v in t.decode(z));return O.encode(tuple(z//2 if z&1 else A[z//2]for z in o.coords))
    j=0
    for t,z in zip(T,X):j=j*t.dim+index(z,t.dim)
    r=dict(o.rows).get(j,o.default)
    if len(r.terms)!=1:raise ValueError("actual stochastic operation needs general latent replay")
    return r.terms[0][0]

@dataclass(frozen=True)
class Interpretation:
    colors:tuple
    labels:tuple # actual source public ID -> compact code label shifted+1; root missing0
    calls:tuple # actual (physical op,latent args,output) per term, None at root

def interpret(D,M):
    """All-use exact deterministic code and operation interpretation.
    Evaluate pure code once per actual distinct public vector, then
    actual content+typed state recurrence on immutable term DAG."""
    check(D,M);L=D.L;W=D.W;A=Arena(L);C=[];Q=[];V=[0]
    try:
        A.add(len(D.public)+len(D.terms));V.extend(M.code.value(x.features,x.y,L)+1 for x in D.public[1:])
        for t in D.terms:
            W.charge(1+len(t.args)+len(t.content),kind="actual content-aware term interpretation")
            if t.op<0:C.append(M.prior.terms[0][0]);Q.append(None);continue
            X=tuple(C[j]for j in t.args);Y=tuple(V[j]for j in t.content);r=M.D.get(t.op)
            i=t.op if r is None else r.resolve(tuple(Y[j]for j in r.args),M.parents,L);z=deterministic(M,i,X)
            C.append(z);A.add(2+len(X));Q.append((i,X,z))
        return Interpretation(tuple(C),tuple(V),tuple(Q))
    finally:A.close()

class Colors:
    """Owner residual demands adapter; actual type/state colors, not
    manufactured teacher labels."""
    def __init__(self,D,M):self.D=D;self.I=interpret(D,M)
    def colors(self,D):
        if D is not self.D:raise ValueError("actual same enriched term DAG")
        return self.I.colors

@dataclass(frozen=True)
class Offer:
    op:int # actual structural base operation
    position:int # 0 current,1..arity saved public argument
    leaf:object # split existing code leaf, or None if already distinct
    test:object
    labels:tuple # current two shifted code labels (missing0 allowed)
    weight:object # actual residual priority, NOT additive likelihood
    demands:int
    witnesses:tuple # one actual source pair receipt, private if retained

def residual_offers(D,M,demands,*,tests=None,records,refs=None):
    """Nearest actual constructor conflict witnesses on the complete
    enriched term graph. For each actual opposing source residual pair,
    find nearest same-typed/current-state physical row collision whose
    public content argument differs; split if current code collided,
    otherwise existing code route can distinguish. Deeper/alternate
    proposals deferred, no first-order/global impossibility claim."""
    I=interpret(D,M);L=D.L;W=D.W
    if type(records)is not int or records<1:raise ValueError("actual proposal records")
    if tests is None:
        R=tuple(range(-1,len(M.features)))if refs is None else tuple(refs)
        z=predicates(tuple(D.public[1:]),R,L,records);tests=z["tests"];reason=z["reason"]
    else:tests=tuple(tests);reason=None
    A=Arena(L);O={};cache={};done=0;visited=0
    def bit(i,t):
        k=i,t;v=cache.get(k)
        if v is None:
            p=D.public[i];v=t.apply(p.features,p.y,L);A.add(1);cache[k]=v
        return v
    def put(k,w,a,b):
        R=O.get(k)
        if R is None:
            if len(O)>=records:raise Refused("actual content residual offer records")
            A.add(7);O[k]=[w,1,(a,b)]
        else:R[0]+=w;R[1]+=1
    try:
        for w,u,v,y in demands:
            if not 0<=u<len(D.terms)or not 0<=v<len(D.terms)or D.terms[u].type!=D.terms[v].type or I.colors[u]!=I.colors[v]or w<=0:raise ValueError("actual same-state opposing source residual pair")
            Q=deque(((u,v),));H=Arena(L);seen=set();found=False
            try:
                H.add(1)
                while Q and not found:
                    # Examine entire nearest actual term depth, not
                    # a chosen argument order witness.
                    n=len(Q);nextq=[]
                    for _ in range(n):
                        a,b=Q.popleft();H.drop(1)
                        if a==b or(a,b)in seen:continue
                        H.add(1);seen.add((a,b));visited+=1;W.charge(1,kind="actual content constructor conflict")
                        x,z=D.terms[a],D.terms[b]
                        if x.op<0 or x.op!=z.op or len(x.args)!=len(z.args):continue
                        if I.calls[a][:2]==I.calls[b][:2]:
                            for p,(i,j)in enumerate(zip(x.content,z.content)):
                                if i==j:continue
                                c,d=I.labels[i],I.labels[j]
                                if c!=d:
                                    put((x.op,p,None,None,(c,d)),w,a,b);found=True;continue
                                if not c:continue
                                for t in tests:
                                    W.charge(1,kind="actual native content separator predicate")
                                    if bit(i,t)!=bit(j,t):
                                        put((x.op,p,c-1,t,(c,d)),w,a,b);found=True
                        if not found:
                            for i,j in zip(x.args,z.args):
                                if i!=j:H.add(1);nextq.append((i,j))
                    if not found:Q.extend(nextq)
                done+=1
            finally:H.close()
    except Refused as e:reason=reason or str(e)
    finally:A.close()
    R=tuple(Offer(o,p,c,t,z,w,n,v)for (o,p,c,t,z),(w,n,v)in O.items())
    return dict(offers=tuple(sorted(R,key=lambda a:(-a.weight,-a.demands,a.op,a.position,a.leaf if a.leaf is not None else -1,a.test.wire()if a.test else b"",a.labels))),demands=done,visited=visited,reason=reason,
                scope="nearest actual content conflict proposals, overlapping residual priority; not finite gain or all-code exclusion")

def code_birth(M,offer):
    """Actual total neutral code refinement plus additional router
    argument with wildcard default. No new parameter behavior yet.
    Learner then clones/edits actual selected physical operation row
    and state carrier; full exact source replay prices all-use effect."""
    if offer.test is not None:
        M,new=M.split(offer.leaf,offer.test)
    else:new=None
    R=M.D.get(offer.op);A=()if R is None else R.args
    if offer.position not in A:M=M.expand_router(offer.op,A+(offer.position,))
    return M,new
