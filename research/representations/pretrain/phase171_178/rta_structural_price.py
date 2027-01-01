"""Input-only term skeleton and actual classifier-price separation upper.

A deterministic typed operation can only distinguish two equal-shaped
source terms if at least one aligned public input class differs. Under
arbitrary unknown deterministic operations, this yields source pair
separation *necessary* feature sets before numeric table search.
Disjoint actual terminal-group pairs give additive entropy collision
losses. Weighted coverage minus actual mandatory literal record price
has a certified Lagrangian dual upper. No labels inside term execution.
No data/run; finite actual RTA1/RTA2 classifier semantics only.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from predictive_state_operations import Refused
from raw_typed_grammar import VALUE,OP,REL
from raw_typed_answer import _value_inner
from causal_native_package import u,blob
from answer_cardinality_bound import full_mle
from rta_price_bound import PriceLower


def lcp(a,b):
    i=0
    while i<min(len(a),len(b))and a[i]==b[i]:i+=1
    return i

def bits_of(z):
    while z:
        q=z&-z;yield q.bit_length()-1;z-=q

@dataclass(frozen=True)
class Feature:
    atom:int
    bytes_floor:int

class Atlas:
    """All actually observed public literal atoms on chosen typed carrier.
    Each nondefault key costs at least one key field byte in EVERY actual
    legacy/compact classifier layout. Raw direct/front total key bytes also
    cover disjoint private trie suffix edges. Actual contextual VALUE
    inner layout may be cheaper; take per-key min. Added unseen keys cannot
    remove required trie edges or assigned-key entries. No assumption of
    independent type-ref widths, hence no double charge of other fields.
    """
    def __init__(self,T,K,scheme,W):
        self.T=T;self.K=tuple(K);self.scheme=scheme;self.W=W;A=[]
        for s in (VALUE,OP):
            if K[s]<=1:continue
            V=sorted((x.observable,i)for i,x in enumerate(T.atoms)if not x.anonymous and x.sort==s)
            if len({w for w,i in V})!=len(V):raise ValueError('actual unique public features')
            for j,(w,i)in enumerate(V):
                p=lcp(w,V[j-1][0])if j else 0;q=lcp(w,V[j+1][0])if j+1<len(V)else 0
                c=1+len(w)-max(p,q)
                if s==VALUE:
                    v=_value_inner(w,scheme.value_mode)
                    if v is not None:c=min(c,len(u(v)if scheme.value_mode else blob(v)))
                A.append(Feature(i,c));W.charge(len(w)+1,kind='actual private trie feature tariff')
        self.A=tuple(A);self.ids={x.atom:i for i,x in enumerate(A)};self.all=(1<<len(A))-1;self.words=(len(A)+63)//64
    def mask(self,i):return 0 if i not in self.ids else 1<<self.ids[i]

@dataclass(frozen=True)
class TermGroup:
    key:tuple
    neutral:tuple
    counts:tuple
    old_hi:int
    mle:tuple
    calls:tuple

@dataclass(frozen=True)
class Pair:
    left:int
    right:int
    loss:int
    features:int # required at least one nondefault public atom, or empty
    exact:bool

class Skeleton:
    """Public neutral skeleton maps EVERY literal input to its sort's
    unknown default, preserves all actual signatures and aligned args.
    Identical original hash-consed terms always share deterministic value.
    For equal neutral skeleton, if no selected feature occurs at any
    aligned differing public leaf the entire actual typed value is equal
    for all possible shared operation tables, by DAG induction.
    """
    def __init__(self,T,A,bits,W,records):
        self.T=T;self.atlas=A;self.bits=bits;self.W=W;self.cap=records
        self.neutral=[None]*T.N;self.writer={};self.inter={};self.memo={};self.memo_records=0;self.group=[]
        def intern(x):
            if x not in self.inter:self.inter[x]=len(self.inter)
            return self.inter[x]
        for i,x in enumerate(T.atoms):
            if not x.anonymous:self.neutral[i]=intern(('public',x.sort))
        raw={};groupcalls=defaultdict(list);old={};S={}
        self.base=T.records+T.N+len(A.A)
        self.check(0)
        for kind,i in T.events:
            x=(T.effects if kind else T.calls)[i];args=(x.op,*x.args);a=tuple(self.neutral[j]for j in args)
            if any(v is None for v in a):raise ValueError('actual topological term order')
            z=x.signature,a
            if kind:
                if len(x.outputs)!=1 or self.neutral[x.outputs[0]]is not None:raise ValueError('actual single anonymous term producer')
                self.neutral[x.outputs[0]]=intern(('effect',z));self.writer[x.outputs[0]]=i
            else:
                k=x.signature,args;R=raw.setdefault(k,Counter());R.update(dict(x.moments.counts));old[k]=old.get(k,0)+x.moments.old[1];groupcalls[k].append(i);S[k]=z
            self.check(len(self.inter)+len(self.writer)+len(raw)+len(groupcalls),len(args)+1)
        self.raw_upper=0;self.blocks=defaultdict(list);self.common=Counter();self.old_hi=0
        for k,R in raw.items():
            p=full_mle((R,),bits);j=len(self.group);g=TermGroup(k,S[k],tuple(sorted(R.items())),old[k],p,tuple(groupcalls[k]));self.group.append(g);self.blocks[g.neutral].append(j)
            self.raw_upper+=old[k]+p[1];self.old_hi+=old[k];self.common.update(R)
        self.base+=len(self.writer)+len(self.inter)+sum(4+len(g.key[1])+2*len(g.counts)+len(g.calls)for g in self.group)+len(self.blocks)
        self.check(0)
    def check(self,r=0,w=1):
        if self.base+self.memo_records+r>self.cap:raise Refused('actual skeleton/separator records')
        self.W.charge(w,self.base+self.memo_records+r,'source neutral term structure')
    def separation(self,i,j):
        x,y=self.group[i],self.group[j]
        if x.neutral!=y.neutral:raise ValueError('same neutral shape required')
        # Memo only complete exact pair separator masks. If resource refusal,
        # use ALL possible features (safe relaxed witness, never empty).
        def visit(a,b):
            if a==b:return 0
            if self.neutral[a]!=self.neutral[b]:raise ValueError('actual aligned neutral term equality')
            q=(min(a,b),max(a,b));z=self.memo.get(q)
            if z is not None:return z
            self.check(self.atlas.words+3)
            t=self.T.atoms[a];s=self.T.atoms[b]
            if t.anonymous!=s.anonymous:raise ValueError('actual neutral constructor tag')
            if not t.anonymous:z=self.atlas.mask(a)|self.atlas.mask(b)
            else:
                X=self.T.effects[self.writer[a]];Y=self.T.effects[self.writer[b]]
                if X.signature!=Y.signature or len(X.args)!=len(Y.args):raise ValueError('actual neutral effect constructor')
                z=0
                for u,v in zip((X.op,*X.args),(Y.op,*Y.args)):z|=visit(u,v)
            self.check(self.atlas.words+3);self.memo[q]=z;self.memo_records+=self.atlas.words+3;return z
        try:
            z=0
            for a,b in zip(x.key[1],y.key[1]):z|=visit(a,b)
            return z,True
        except (Refused,MemoryError,RecursionError):return self.atlas.all,False
    def pair(self,i,j):
        x,y=self.group[i],self.group[j];R=Counter(dict(x.counts));R.update(dict(y.counts));_,h=full_mle((R,),self.bits)
        # Both actual MLE log-likelihoods negative; loss is positive JS.
        d=max(0,x.mle[0]+y.mle[0]-h)
        if not d:return None
        z,exact=self.separation(i,j);return Pair(i,j,d,z,exact)
    def pairs(self):
        """Disjoint pair matching; no additive reuse of one observation.
        Pure binary unit groups: opposite extremes give maximum count of
        conflicting disjoint pairs. Weighted/arbitrary groups: deterministic
        empirical-order pairing is only a feasible contrast certificate,
        not claimed maximum matching. Exact source same-term pooling first.
        """
        A=[];complete=True;labels=tuple(sorted(self.common))
        try:
            for R in self.blocks.values():
                if len(R)<2:continue
                def key(i):
                    C=dict(self.group[i].counts);n=sum(C.values());return tuple(F(C.get(y,0),n)for y in labels)
                Q=sorted(R,key=key);i=0;j=len(Q)-1
                while i<j:
                    self.check(len(A)*(self.atlas.words+4),len(labels)+1)
                    if key(Q[i])==key(Q[j]):break
                    p=self.pair(Q[i],Q[j]);i+=1;j-=1
                    if p is not None:A.append(p);complete&=p.exact
        except (Refused,MemoryError,RecursionError):complete=False
        return tuple(A),complete

@dataclass(frozen=True)
class Dual:
    loss:int
    upper:int # covered loss - minimum feature charge
    alpha:tuple
    iterations:int
    complete:bool # coordinate stationary or safe partial, not LP global


def cover_dual(P,cost,W,records,lam=F(1),budget=None):
    """For actual nondefault selected public features S and disjoint pair
    collision penalties d, upper on sum(d covered) - sum(feature fee):
        sum(d-alpha) + sum_f (sum_incident alpha - lam*c_f)_+
                         + (lam-1)*budget.
    alpha in [0,d], lam>=1 (lam>1 requires actual budget cap on feature
    tariff). Every witnessed dual feasible. Exact coordinate breakpoint
    minimization, not stochastic heuristic bound. On refusal retain last
    fully computed feasible objective. Actual full source cost separate.
    """
    lam=F(lam)
    if lam<1 or lam>1 and budget is None:raise ValueError('actual dual code multiplier/budget')
    if any(type(c)is not int or c<=0 for c in cost):raise ValueError('actual positive feature field lower')
    D=sum(p.loss for p in P);offset=F(0)if lam==1 else(lam-1)*budget
    # Trivial all covered-loss ceiling D valid for paid objective on any S.
    cert=F(D);best=tuple(0 for p in P);iters=0;complete=True
    try:
        n=len(cost);inc=sum(q.features.bit_count()for q in P);base=2*n+len(P)+inc
        if base>records:raise Refused('source cover dual records')
        W.charge(base,base,'actual separator coverage incidence')
        A=[F(p.loss)for p in P];V=[F(0)]*n;C=[lam*c for c in cost];R=[tuple(bits_of(p.features))for p in P]
        for p,Q in zip(P,R):
            for j in Q:V[j]+=p.loss
        d=sum((max(F(0),v-c)for v,c in zip(V,C)),F(0))+offset
        if d<cert:cert=d;best=tuple(A)
        while True:
            old=d
            for i,(p,Q)in enumerate(zip(P,R)):
                W.charge(len(Q)+1,base,'exact cover dual coordinate')
                a=A[i];z=F(p.loss)if not Q else min(F(p.loss),max(F(0),min(C[j]-(V[j]-a)for j in Q)))
                if z==a:continue
                x=z-a;v=d-x+sum((max(F(0),V[j]+x-C[j])-max(F(0),V[j]-C[j])for j in Q),F(0))
                if v>d:raise ArithmeticError('nonincreasing exact coordinate dual')
                for j in Q:V[j]+=x
                A[i]=z;d=v
                if d<cert:cert=d;best=tuple(A)
            iters+=1
            if d==old:break
    except (Refused,MemoryError,RecursionError):complete=False
    return Dual(D,-((-cert.numerator)//cert.denominator),best,iters,complete)

@dataclass(frozen=True)
class StructuralBound:
    free:int
    active:int
    bare:int
    upper:int
    paired_loss:int
    dual:int
    features:int
    pairs:int
    complete_pairs:bool
    dual_complete:bool
    proposal:tuple
    panel:object


def feature_priority(P,A,cost,W,records):
    """Greedy actual disjoint separator cover surrogate (proposal ONLY).
    Stop when no positive remaining marginal in THIS submodular surrogate,
    not all model likelihoods. Full actual operation/row fit required.
    """
    n=len(cost);R=[tuple(bits_of(p.features))for p in P];I=[[]for _ in cost];V=[0]*n;active=[True]*len(P);used=set();out=[]
    size=n+len(P)+sum(map(len,R))
    if size>records:return ()
    try:
        W.charge(size,size,'actual separator proposal incidence')
        for i,(p,Q)in enumerate(zip(P,R)):
            for j in Q:I[j].append(i);V[j]+=p.loss
        while True:
            j=max((i for i in range(n)if i not in used),default=None,key=lambda i:(V[i]-cost[i],-cost[i],-i))
            if j is None or V[j]<=cost[j]:break
            W.charge(n+len(I[j]),size,'source feature priority')
            used.add(j);out.append(A.A[j].atom)
            for i in I[j]:
                if active[i]:
                    active[i]=False
                    for k in R[i]:V[k]-=P[i].loss
    except (Refused,MemoryError):pass
    return tuple(out)


def structural_bound(T,K,scheme,answers,bits,W,records,old_bytes=0,cp_cap=None,required=None,*,proposal=False):
    """Code-aware source ceiling before MDD or actual table-cell replay.
    Exact same-term free ceiling, arbitrary operation rows; actual constant
    Bare model separate. Active fee min fields m=2, plus selected literal
    payload lower. Can decide an entire offered carrier. If resource
    refusal, caller retains unconditional raw ceiling, never exclusion.
    """
    P=PriceLower(T,K,scheme,answers,W,bits,old_bytes,cp_cap);F0=P.fields({});base=P.active_fields(F0,2);A=Atlas(T,K,scheme,W);B=Skeleton(T,A,bits,W,records)
    bare=B.old_hi+full_mle((B.common,),bits)[1]-P.ticks(P.bare)
    active=B.raw_upper-P.ticks(base)
    if cp_cap is not None and base>cp_cap:return StructuralBound(B.raw_upper,active,bare,max(active,bare),0,0,len(A.A),0,True,True,(),None)
    if required is not None and active<=required:return StructuralBound(B.raw_upper,active,bare,max(active,bare),0,0,len(A.A),0,True,True,(),None)
    Q,complete=B.pairs();cost=tuple(8*x.bytes_floor*(1<<bits)for x in A.A)
    # Do not hold a full optional memo during coverage dual/proposal.
    B.memo.clear();B.memo_records=0
    cap=max(0,records-B.base);D=cover_dual(Q,cost,W,cap);upper=active-D.loss+D.upper
    # Actual physical cap may further limit possible selected feature tariff.
    # A simple certified fractional knapsack cover upper is optional and
    # independent of all other typed row code. No invented budget multiplier.
    if cp_cap is not None:
        budget=max(0,(cp_cap-base)*8*(1<<bits));v=[0]*len(cost)
        for p in Q:
            for j in bits_of(p.features):v[j]+=p.loss
        z=F(0);r=budget
        for j in sorted(range(len(cost)),key=lambda j:-F(v[j],cost[j])):
            q=min(r,cost[j]);z+=F(v[j]*q,cost[j]);r-=q
            if not r:break
        # For paid upper, ignoring selected cost only here is a relaxation.
        frac=min(F(D.loss),z);upper=min(upper,active-D.loss-((-frac.numerator)//frac.denominator))
    prop=feature_priority(Q,A,cost,W,cap)if proposal else ()
    return StructuralBound(B.raw_upper,upper,bare,max(upper,bare),D.loss,D.upper,len(A.A),len(Q),complete,D.complete,prop,(A,tuple(B.group),Q))
