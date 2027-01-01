"""Typed persistent latent argument registry + shared operation-row Bayes.

A public causal provider emits opaque canonical typed key bytes. A persistent
categorical row is ONE physical latent identity per key (NOT a Dirichlet
redraw). A fresh operation row has its declared Dirichlet prior and actual
new draws use powers as usual. Distinct keys may learn the SAME latent type
or value, which changes shared downstream operation row routing. The owner
must give complete causal value-only transition paths; this module does not
infer actual provider effects from copy matches or answer labels.

Positive circuits reuse exact old prior elimination, with one-hot support
quotient before multiplying latent assignments. Dynamic independent rows
are instantiated lazily; all unseen keys have the declared template prior,
without a source dictionary in the initial checkpoint.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from bayesian_marked_forest import (Arena,Bank,Read,C,V,A,M,ONE,ZERO,q,guard,
                                    u,rational,vbytes,integral,state_wire,
                                    read_state,rpow,add,mul,div,Refused)
DIR,IDENTITY=range(2)

@dataclass(frozen=True)
class Template:
    identity:bytes # semantic carrier/row semantics; physical template ID is its actual ordered index
    kind:int
    alpha:tuple
    def __post_init__(self):
        if type(self.identity)is not bytes or not self.identity or type(self.kind)is not int or self.kind not in (DIR,IDENTITY):
            raise ValueError("actual physical typed prior template")
        a=tuple(q(x)for x in self.alpha)
        if not a or min(a)<0 or not any(a):raise ValueError("actual nonnegative support")
        if self.kind==IDENTITY:
            z=sum(a,F(0));a=tuple(x/z for x in a) # categorical scale is not physical
        object.__setattr__(self,"alpha",a)

def _blob(w):return u(len(w))+w
def templates_wire(T):
    T=tuple(T)
    if not T or any(not isinstance(t,Template)for t in T):raise ValueError("actual ordered physical prior templates")
    return b'BIM1'+u(len(T))+b''.join(_blob(t.identity)+bytes((t.kind,))+u(len(t.alpha))+b''.join(rational(x)for x in t.alpha)for t in T)
def read_templates(w,L):
    R=Read(w,L)
    if R.get(4)!=b'BIM1':raise ValueError("mixed prior template tag")
    T=[]
    for _ in range(R.uint()):
        name=R.get(R.uint());kind=R.get(1)[0]
        T.append(Template(name,kind,tuple(R.ratio()for _ in range(R.uint()))))
    T=tuple(T)
    if R.i!=len(w)or templates_wire(T)!=w:raise ValueError("canonical mixed prior templates")
    return T

class MixedArena(Arena):
    """Actual prior schema bound to complete external CP/provider.
    Row numbers are LOCAL append-only computational coordinates, never
    semantic values or keys passed to the program.

    Registering a new independent prior row does not change previous
    likelihoods. A row exists only for an actual reached causal key.
    Causal generation/complete source-path planning can register a
    superset in advance, if IDs/order are not observable by the kernel.
    Exact forgetting requires a model-semantic never-read certificate,
    not future source last-use.
    """
    def __init__(self,templates,L,parameter_token):
        if type(parameter_token)is not bytes or len(parameter_token)!=32:raise ValueError("actual outer typed provider/parameter CP binding")
        T=tuple(templates);wire=templates_wire(T)
        # Templates are finite actual CP fields, not future source keys.
        for t in T:guard(L,*t.alpha)
        super().__init__((),L)
        self.templates=T;self.schema=wire;self.parameter_token=parameter_token
        try:
            # Lists avoid quadratic tuple-copy costs when new actual keys arrive.
            for f in ("alpha","active","params","index","tot"):setattr(self,f,list(getattr(self,f)))
            self.rows=[];self.registered={}
            self.kind=[]
            z=len(wire)+sum(2+len(t.alpha)for t in T)
            L.charge(len(wire));L.take(z);self.owned+=z;self.base+=z
        except BaseException:self.close();raise
    def bind_program(self,P,parameter_token):
        raise ValueError("mixed registry must bind to actual owner's typed provider, not ordinary marked storage-row shape")
    def row(self,t,key):
        if type(t)is not int or not 0<=t<len(self.templates)or type(key)is not bytes:raise ValueError("actual canonical typed key")
        k=(t,key);L=self.L;L.charge(1+len(key));r=self.registered.get(k)
        if r is not None:return r
        T=self.templates[t];a=T.alpha
        j=tuple(i for i,x in enumerate(a)if x);p=tuple(a[i]for i in j);I={v:i for i,v in enumerate(j)}
        z=sum(p,F(0));guard(L,z)
        # Named metadata/prior references; actual allocator/RSS external.
        n=8+len(key)+4*len(a)+sum(map(vbytes,p))
        L.take(n);r=len(self.rows);fields=(self.rows,self.kind,self.alpha,self.active,self.params,self.index,self.tot)
        try:
            for b,v in zip(fields,(k,T.kind,a,j,p,I,z)):b.append(v)
            self.registered[k]=r
        except BaseException:
            for b in fields:del b[r:]
            self.registered.pop(k,None);L.release(n);raise
        self.owned+=n;self.base+=n;return r
    def row_id(self,t,key):
        """A read-only lookup for an actual already registered row."""
        return self.registered.get((t,key))
    def options(self,t,key):
        r=self.row(t,key);self.L.charge(len(self.active[r]))
        return tuple((j,self.var(r,k))for k,j in enumerate(self.active[r]))
    def mark(self,m):
        # The typed provider must first resolve row identity. Repeated
        # IDENTITY marks mean the SAME latent variable; DIR marks fresh draws.
        if len(m)!=3 or m[0]not in ('choice','identity')or type(m[1])is not int or not 0<=m[1]<len(self.rows):
            raise ValueError("actual registered physical row mark")
        tag,r,j=m
        if (tag=='identity')!=(self.kind[r]==IDENTITY)or j not in self.index[r]:raise ValueError("persistent assignment and fresh parameter draw are different")
        return self.var(r,self.index[r][j])
    def _op(self,tag,a,b):
        if tag==M and type(a)is int and type(b)is int and 0<=a<len(self.nodes)and 0<=b<len(self.nodes):
            x,y=self.nodes[a],self.nodes[b]
            if x[0]==y[0]==V and x[1]==y[1]and self.kind[x[1]]==IDENTITY:
                self.L.charge()
                return a if x[2]==y[2]else self.zero
        return super()._op(tag,a,b)
    def prior_moment(self,r,c):
        """E[prod X_k**c_k] on actual row prior support."""
        L=self.L
        if self.kind[r]==IDENTITY:
            j=None
            for i,n in enumerate(c):
                L.charge()
                if n:
                    if j is not None:return F(0)
                    j=i
            return F(1)if j is None else self.params[r][j] # normalized categorical prior
        x=F(1);j=0;t=self.tot[r];L.charge(sum(c))
        for a,k in zip(self.params[r],c):
            for i in range(k):
                x*=(a+i)/(t+j);j+=1;guard(L,x)
        return x
    def reduce_exponents(self,e):
        """Only for exact prior projection, never exponent-offset
        max envelopes: one-hot support is the logical compatibility ideal."""
        y=[]
        for r,c in e:
            if self.kind[r]==IDENTITY:
                self.L.charge(len(c))
                j=[int(bool(x))for x in c]
                if sum(j)>1:return None
                c=tuple(j)
            y.append((r,c))
        return tuple(y)
    def evaluate(self,root,rows):
        # Circuit simplification is valid on VERTICES for IDENTITY rows,
        # not on arbitrary simultaneous fractional class assignments.
        rows=tuple(tuple(q(v,self.L)for v in r)for r in rows)
        if len(rows)!=len(self.kind)or any(self.kind[i]==IDENTITY and not (sum(r)==1 and all(x in (0,1)for x in r))for i,r in enumerate(rows)):
            raise ValueError("identity rows are actual one-hot latent values")
        return super().evaluate(root,rows)
    def prior_wire(self):
        # Actual expanded STATE roster, not initial template CP. Hash
        # binding used by existing BYS1 exact posterior body.
        n=len(self.schema)+4+len(u(len(self.rows)))+sum(len(u(t))+len(u(len(k)))+len(k)for t,k in self.rows)
        self.L.charge(n);self.L.take(n)
        try:return b'BIR1'+self.schema+u(len(self.rows))+b''.join(u(t)+_blob(k)for t,k in self.rows)
        finally:self.L.release(n)
    def close(self):
        super().close()
        if hasattr(self,"rows"):
            self.rows.clear();self.kind.clear();self.registered.clear()
            for f in ("alpha","params","active","index","tot"):
                if isinstance(getattr(self,f,None),list):getattr(self,f).clear()

@dataclass(frozen=True)
class Assignment:
    """Optional local semantic-path cache of actual persistent assignments.
    Omitting this cache is exact if repeated branch factors are preserved;
    using it avoids generating impossible local choices in the first place.
    Registry row IDs are only private cache keys.
    """
    values:tuple=()
    def lookup(self,D,t,key):
        r=D.row(t,key)
        if D.kind[r]!=IDENTITY:raise ValueError("persistent typed identity lookup")
        for i,j in self.values:
            D.L.charge()
            if i==r:return ((self,j,D.one),)
        return tuple((Assignment(tuple(sorted(self.values+((r,j),)))),j,D.var(r,k))for k,j in enumerate(D.active[r]))
    def forget(self,rows):
        """Only a local cache optimization, not posterior row deletion.
        If subsequently read again, its onehot factor is reinstated and
        the old circuit still enforces the original physical identity."""
        K=frozenset(rows);return Assignment(tuple((i,j)for i,j in self.values if i not in K))

def fresh(D,t,key):
    """One actual operation invocation. Actual share/reuse semantics are
    owner's path state; caller must not charge a second mark for reuse."""
    r=D.row(t,key)
    if D.kind[r]!=DIR:raise ValueError("a persistent identity is not a fresh parameter draw")
    return tuple((j,D.var(r,k))for k,j in enumerate(D.active[r]))

def _identity(D,r):
    if type(r)is not int or not 0<=r<len(D.rows)or D.kind[r]!=IDENTITY:raise ValueError("actual persistent identity row")
    return D.alpha[r]

@dataclass(frozen=True)
class Tie:
    rows:tuple
    merged:tuple

def _ties(D,groups):
    """Disjoint equality groups after transitive closure at owner.
    Priors are actual chosen proper distributions; no implicit π weights."""
    groups=tuple(groups);used=set();out=[]
    for G in groups:
        R=tuple(G.rows)
        if len(R)<2 or len(set(R))!=len(R)or used.intersection(R):raise ValueError("disjoint actual nontrivial identity groups")
        a=tuple(_identity(D,r)for r in R)
        # Same semantic label semantics, not merely same numeric width.
        name=D.templates[D.rows[R[0]][0]].identity
        if any(D.templates[D.rows[r][0]].identity!=name for r in R):raise ValueError("actual same typed latent carrier")
        rho=tuple(q(x,D.L)for x in G.merged)
        if not rho or len(rho)!=len(a[0])or min(rho)<0 or sum(rho)!=1 or any(len(x)!=len(rho)for x in a):raise ValueError("actual merged categorical prior")
        W=[]
        for j,p in enumerate(rho):
            if not p:continue
            D.L.charge(len(R));d=F(1)
            for x in a:
                if not x[j]:raise ValueError("merged support absent in fine prior; build new actual path law")
                d*=x[j];guard(D.L,d)
            v=p/d;guard(D.L,v);W.append((j,v))
        used.update(R);out.append((R,tuple(W)))
    return tuple(out)

def tie_ceiling(D,groups):
    """Pointwise prior density-ratio bound, independent of answer data."""
    hi=F(1)
    for R,W in _ties(D,groups):
        hi*=max(v for _,v in W);guard(D.L,hi)
    return hi

def _equal_factor(D,rows,weights):
    z=D.zero
    for j,w in weights:
        p=D.product((D.constant((w,w)),*(D.var(r,D.index[r][j])for r in rows)))
        z=D.add(z,p)
    return z

def tie_factor(D,groups):
    """Nonnegative density ratio evaluated ON FINE ONEHOT prior support.
    This is not a probability law factor on the continuous simplex."""
    T=_ties(D,groups)
    return D.product(_equal_factor(D,R,W)for R,W in T)

def tie_ratio(B,groups,reference_token,*,owner_certified=False):
    """Exact full observed source evidence ratio (or directed enclosure).
    Acts on the actual JOINT posterior over keys and all op parameters;
    no pairwise independence approximation, no old-loss subtraction.
    Owner certification: replacing only physical identity sharing and
    merged prior leaves every complete path likelihood on the diagonal
    unchanged. Other priors, old input law, operation/control, key-identity
    effects, grammar/answer reserve and source framing identical.
    """
    if not owner_certified:raise ValueError("exact actual diagonal likelihood/prior/source history certificate required")
    T=_ties(B.D,groups);D=B.D
    z=D.product(_equal_factor(D,R,W)for R,W in T)
    upper=F(1)
    for _,W in T:upper*=max(v for _,v in W);guard(D.L,upper)
    a,b=B.predict(z,reference=reference_token)
    b=min(b,upper)
    if a>b:raise ArithmeticError("actual joint tie evidence enclosure")
    return a,b

def tie_screen(B,groups,reference_token,required,*,owner_certified=False):
    """Safe staged screen using actual pair collision events. If it
    resolves at caller's break-even EVIDENCE ratio, no joint contraction.
    Otherwise return enclosure and explicitly unresolved; caller may try
    tie_ratio only when its complete cost can change the decision.
    Pair events include required merged-support membership.
    """
    if not owner_certified:raise ValueError("exact actual diagonal likelihood/prior/source history certificate required")
    D=B.D;R=_ties(D,groups);L=D.L;required=q(required,L)
    if required<0:raise ValueError("actual nonnegative break-even ratio")
    top=bottom=F(1)
    pairs=[]
    for rows,W in R:
        top*=max(v for _,v in W);bottom*=min(v for _,v in W);guard(L,top,bottom)
        j=tuple((a,F(1))for a,_ in W)
        pairs.extend((rows[0],r,j)for r in rows[1:])
    # Event of all required ties implies each listed pair equality.
    # Union bound for complement only; NO independence product.
    U=F(1);miss=F(0);done=0
    if top<=required:return (F(0),top),"excluded",done
    for a,b,j in pairs:
        try:
            z=_equal_factor(D,(a,b),j);l,h=B.predict(z,reference=reference_token)
        except (Refused,MemoryError):
            return (F(0),top),"unresolved",done
        U=min(U,h);miss+=1-l;guard(L,U,miss);done+=1
        h=top*U;guard(L,h)
        if h<=required:return (F(0),h),"excluded",done
    l=bottom*max(F(0),1-miss);h=top*U;guard(L,l,h)
    return (l,h),("wins"if l>required else "unresolved"),done

def required_ratio(old_bytes,new_bytes,L):
    """Actual complete initial/state code byte fee only; other cost
    dimensions remain separate unless owner declares measured tariff."""
    if any(type(x)is not int or x<0 for x in (old_bytes,new_bytes)):raise ValueError("actual physical byte prices")
    n=8*(new_bytes-old_bytes)
    if L.bits is not None and abs(n)+1>L.bits:raise Refused("exact code-odds comparison limbs")
    return F(2)**n

def retie_roots(D,E,roots,row_mapping,*,owner_certified=False):
    """Exact reusable detached positive circuit -> coarser tied prior.
    No new raw parsing/semantic replay iff owner supplies actual
    path-likelihood diagonal certificate. The target E is already the
    actual decoded provider/merged priors. Row mapping is COMPLETE for
    old actual registered keys, and may only merge IDENTITY variables.
    No key/control identity passed to operations beyond selected values.
    This converts all actual cumulative factors, not just next-cut means.
    """
    if not owner_certified:raise ValueError("actual path/value-only diagonal certificate required")
    I=tuple(row_mapping)
    if len(I)!=len(D.rows)or any(type(s)is not int or not 0<=s<len(E.rows)for s in I):raise ValueError("actual complete physical row map")
    used=set()
    for r,s in enumerate(I):
        a,b=D.templates[D.rows[r][0]],E.templates[E.rows[s][0]]
        if a.identity!=b.identity or a.kind!=b.kind or len(a.alpha)!=len(b.alpha):raise ValueError("actual mapped typed row semantics")
        if a.kind==DIR:
            if a.alpha!=b.alpha or s in used:raise ValueError("changing/tieing another operation prior requires own candidate")
            used.add(s)
        elif any(y and not x for x,y in zip(a.alpha,b.alpha)):
            raise ValueError("target binding support not offered by fine source graph")
    roots=tuple(roots);L=E.L;seen=set();todo=list(roots);held=0;refs=Counter();P={}
    try:
        while todo:
            i=todo.pop();L.charge()
            if type(i)is not int or not 0<=i<len(D.nodes):raise ValueError("actual fine DAG root")
            if i in seen:continue
            L.take(3);held+=3;seen.add(i);w=D.nodes[i]
            if w[0]in (A,M):
                for j in w[1:]:refs[j]+=1;todo.append(j)
        for i in roots:refs[i]+=1
        for i in sorted(seen):
            w=D.nodes[i];L.charge();tag=w[0]
            if tag==C:z=E.constant(w[1])
            elif tag==V:
                r,k=w[1:];s=I[r];j=D.active[r][k];v=E.index[s].get(j)
                z=E.zero if v is None else E.var(s,v)
            else:
                z=(E.add if tag==A else E.mul)(P[w[1]],P[w[2]])
                for j in w[1:]:
                    refs[j]-=1
                    if not refs[j]:P.pop(j)
            P[i]=z
        return tuple(P[i]for i in roots)
    finally:L.release(held)

def migrated_bank(B,E,row_mapping,*,owner_certified=False):
    """Exact posterior under the tied prior for the SAME observed factor
    history. Does NOT reconstruct discarded exact history after an
    approximate posterior envelope; then it migrates only the supplied
    new density and no original evidence claim is valid.
    Caller charges changed whole code and records initial prior odds.
    """
    if B.D is E:raise ValueError("distinct decoded target prior owner")
    E0=Bank(E);roots=retie_roots(B.D,E,(c.root for c in B.components),row_mapping,owner_certified=owner_certified)
    trial=E0.stage_relative(E.product(roots),E.parameter_token)
    E0.commit(trial);return E0

def snapshot_wire(B):
    D=B.D
    if not isinstance(D,MixedArena):raise ValueError("actual mixed identity/prior state")
    z=state_wire(B,D.parameter_token);L=D.L
    n=4+32+32+len(u(len(D.rows)))+sum(len(u(t))+len(u(len(k)))+len(k)for t,k in D.rows)+len(u(len(z)))+len(z)
    L.charge(n);L.take(n)
    try:return b'BIS1'+D.parameter_token+sha256(D.schema).digest()+u(len(D.rows))+b''.join(u(t)+_blob(k)for t,k in D.rows)+_blob(z)
    finally:L.release(n)

def restore_snapshot(templates,w,L,parameter_token):
    """Actual trusted owner full observer checkpoint, separate external
    public state and binding key semantics. No reachable-history proof."""
    D=MixedArena(templates,L,parameter_token);R=Read(w,L)
    try:
        if R.get(4)!=b'BIS1'or R.get(32)!=parameter_token or R.get(32)!=sha256(D.schema).digest():raise ValueError("actual typed prior/provider binding")
        for i in range(R.uint()):
            if D.row(R.uint(),R.get(R.uint()))!=i:raise ValueError("canonical actual row roster")
        B=read_state(D,R.get(R.uint()),parameter_token)
        if R.i!=len(w)or snapshot_wire(B)!=w:raise ValueError("canonical mixed identity posterior")
        return B
    except BaseException:D.close();raise

