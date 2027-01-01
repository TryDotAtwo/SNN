"""Joint Bayesian MAP (not chosen dictionary), query and answer.

Actual raw-feature separable donor recipe. Persistent key categories
unknown, onehot reference variables; optional shared KT bucket prior
conditional on actual decoded low-bit unary feature operations.
No per-key or per-class fitted literal row CP. Actual complete latent
query and answer factor integrated jointly; answer observations can
change future query predictions through same map posterior.
"""
from dataclasses import dataclass
from hashlib import sha256
from fractions import Fraction as F
from bayesian_marked_forest import (Bank,Component,Refused,ONE,ZERO,
                                    q,pair,guard,add,mul,div,u,rational,project)
from latent_identity_registry import MixedArena,Template,IDENTITY,DIR,snapshot_wire
from segment_latent_bayes import bind_frame,denominator,nonempty
from segment_latent_source import compact_trial_suffix
from joint_binding_filter import prior_view

def blob(w):return u(len(w))+w

@dataclass(frozen=True)
class Bucket:
    group:int
    namespace:int
    op:object=None # None constant bucket, otherwise actual unary SpanBank op
    def __post_init__(self):
        if type(self.group)is not int or self.group<0 or type(self.namespace)is not int or self.namespace<0 or self.op is not None and(type(self.op)is not int or self.op<0):
            raise ValueError("actual low-bit feature prior bucket")

class Model:
    """JBM1 contextual proper full joint source-query-answer model.
    Reuse actual accepted JQG2 bytes once, append new raw-feature
    recipe, only additional SpanBank ops, actual gate/carrier/prior
    code, no chosen deterministic class dictionary.
    """
    def __init__(self,base_query_cp,bank,recipe,features,answers,K,rate,
                 buckets=(),head=True,local=False):
        from phase234_query_library import decode as decode_query
        from phase194_joint_local import read_local
        from latent_join_keys import Problem
        self.base=bytes(base_query_cp);self.old,b,G,R,t=decode_query(self.base)
        if bank.G.wire()!=G.wire()or bank.routes!=b.routes or tuple(bank.ops[:len(b.ops)])!=b.ops:
            raise ValueError("actual old unchanged shared operation/provider library")
        self.bank=bank;self.G=G;self.extra=bank.ops[len(b.ops):]
        self.P=Problem(G,bank,recipe,features,1)
        self.answers=tuple(answers);_,Z=read_local(self.old);A=Z[-1]if isinstance(Z,tuple)else Z
        if not self.answers or tuple(A.answers)!=self.answers:raise ValueError("actual embedded old answer literal dictionary")
        self.K=K;self.rate=q(rate);self.head=head;self.local=local
        if type(K)is not int or K<1 or not 0<self.rate<1 or type(head)is not bool or type(local)is not bool:
            raise ValueError("actual finite class carrier/positive old reserve")
        H=tuple(sorted(buckets,key=lambda a:a.group));D={}
        for a in H:
            if not isinstance(a,Bucket)or a.group in D or a.group not in self.P.groups or a.op is not None and(not 0<=a.op<len(bank.ops)or bank.ops[a.op].arity!=1):
                raise ValueError("actual typed unary prior feature provider")
            D[a.group]=a
        if H and set(D)!=set(self.P.groups):raise ValueError("complete group->prior bucket rule")
        self.buckets=H;self.BD=D
    def wire(self):
        from causal_join_emitter import refcode
        x=b'JBM1'+self.base[4:]+u(len(self.extra))+b"".join(o.wire()for o in self.extra)
        x+=blob(self.P.base.wire(self.G))
        x+=b"".join(u(f.group)+refcode(f.ref)for f in self.P.features)
        x+=u(self.K)+rational(self.rate)+bytes((int(self.head)+2*int(self.local)+4*int(bool(self.buckets)),))
        if self.buckets:x+=b"".join(u(a.namespace)+u(0 if a.op is None else a.op+1)for a in self.buckets)
        return x
    @classmethod
    def read(cls,w,answers,L):
        from causal_native_package import Reader as Code,finish
        from joint_query_fixed_head import query_prefix
        from phase234_query_library import decode as decode_query
        from learned_span_operations import SpanBank,Operation
        from causal_join_emitter import Recipe,refread
        from latent_join_keys import Feature
        R=Code(w)
        if R.raw(4)!=b'JBM1':raise ValueError("actual Bayesian map/head tag")
        p=query_prefix(R);_,b,G,_,_=decode_query(p)
        O=tuple(Operation.read(R)for _ in range(R.uint()))
        bank=SpanBank(G,b.ops+O,b.routes);S=Code(R.blob());recipe=Recipe.read(S,G);finish(S,recipe.wire(G))
        features=tuple(Feature(R.uint(),refread(R))for _ in recipe.atoms)
        K=R.uint();a,b0=R.uint(),R.uint()
        if not b0:raise ValueError("actual positive gate denominator")
        rate=F(a,b0);flags=R.raw(1)[0]
        if flags>=8:raise ValueError("actual map/head flags")
        H=[]
        if flags&4:
            for g in sorted({f.group for f in features}):
                n,i=R.uint(),R.uint();H.append(Bucket(g,n,None if not i else i-1))
        M=cls(p,bank,recipe,features,answers,K,rate,H,bool(flags&1),bool(flags&2));finish(R,M.wire());return M
    def templates(self):
        # Uniform reference onehot is a computational gauge in
        # hierarchical mode; actual class prior conditional on KT η.
        # All priors are explicit universal categorical code choices.
        return (Template(b'latent-map-class',IDENTITY,(1,)*self.K),
                Template(b'latent-bucket-kt',DIR,(F(1,2),)*self.K),
                Template(b'latent-answer-kt',DIR,(F(1,2),)*(len(self.answers)+1)))
    def binding(self):return sha256(self.wire()).digest()
    def physical(self,cell,scope=None):
        g,w=cell
        if g not in self.P.groups or type(w)is not bytes:raise ValueError("actual typed raw feature key")
        x=u(g)+blob(w)
        if self.local:
            if type(scope)is not bytes:raise ValueError("actual independent local segment/frame token")
            x=blob(scope)+x
        return x
    def bucket(self,cell,L):
        if not self.buckets:return None
        g,w=cell;a=self.BD[g]
        z=b"" if a.op is None else self.bank.apply(a.op,(w,),L)
        return u(a.namespace)+blob(z)

class State:
    def __init__(self,M,L,reference_token,*,B=None):
        if type(reference_token)is not bytes or len(reference_token)!=32:raise ValueError("actual common old query+answer likelihood identity")
        self.M=M;self.L=L;self.reference=reference_token
        self.D=MixedArena(M.templates(),L,M.binding())if B is None else B.D;self.B=Bank(self.D)if B is None else B
        if self.D.parameter_token!=M.binding()or self.D.templates!=M.templates()or self.D.L is not L:raise ValueError("actual bound prior")
        self.initialized={r for r,k in enumerate(self.D.kind)if k==IDENTITY}if B is not None else set()
        self.bound={};self.serial=0;self.birth=self.D.one;self.row_cut=len(self.D.rows);self.node_cut=self.D.snapshot()
        # Head carrier anonymous labels physically finite, no per-class
        # literal code. Instantiate prior rows before optional local cut.
        self.H=tuple(self.D.row(2,u(j))for j in range(M.K))if M.head else ()
    def close(self):self.D.close()
    def _birth_factor(self,r,b):
        D=self.D
        # Sum over latent class, conditional θ_b prior vs uniform
        # independent reference π=1/K. On new child support integral=1.
        z=D.zero
        for j in range(self.M.K):z=D.add(z,D.mul(D.var(r,j),D.var(b,j)))
        return D.mul(D.constant((F(self.M.K),)*2),z)
    def _attach_birth(self,r,b,root):
        """Exact normalization-free dynamic conditional prior extension.
        New child is independent reference and unused. Its integral
        of this birth factor is 1 for EVERY θ_b; existing correlated
        factor component mass stays exactly unchanged."""
        B=self.B;D=self.D;C0=[]
        if any(r in c.rows for c in B.components):raise ValueError("actual unused independent new persistent reference child")
        if root==D.one:return
        found=False
        for c in B.components:
            if b in c.rows:
                if found:raise AssertionError("actual disjoint prior components")
                t=D.mul(c.root,root);C0.append(Component(t,D.scopes[t],c.mass));found=True
            else:C0.append(c)
        if not found:C0.append(Component(root,D.scopes[root],ONE))
        C0.sort(key=lambda c:min(c.rows));B._check(tuple(C0));B.components=tuple(C0);B.epoch+=1
    def prepare_cells(self,cells,scope=None):
        """Complete prior-public key geometry ONLY, before likelihood.
        For local redraw, bucket θ rows global and registered first;
        actual local identity birth factors stay in scratch likelihood,
        then integrate locally before global update."""
        D=self.D;M=self.M;C=tuple(sorted(set(cells)));G={}
        for c in C:
            b=M.bucket(c,self.L)
            if b is not None:G[c]=D.row(1,b)
        self.row_cut=len(D.rows);self.node_cut=D.snapshot();H={};R=[]
        for c in C:
            r=D.row(0,M.physical(c,scope));H[c]=r
            if M.local:
                if r<self.row_cut:raise ValueError("fresh actual local key scope")
                if c in G:R.append(self._birth_factor(r,G[c]))
            elif r not in self.initialized:
                if c in G:self._attach_birth(r,G[c],self._birth_factor(r,G[c]))
                self.initialized.add(r)
        self.bound=H;self.birth=D.product(R);self.serial+=1
    def key(self,D,cell,scope_token=None):
        if D is not self.D or cell not in self.bound:raise ValueError("actual complete prior key schedule")
        return self.bound[cell]
    def wire_state(self):
        if self.M.local:
            # Local physical identities must have been integrated and
            # their fresh suffix reclaimed before source checkpoint.
            if any(k==IDENTITY for k in self.D.kind):raise ValueError("actual complete local scope retirement")
        elif any(k==IDENTITY and r not in self.initialized for r,k in enumerate(self.D.kind)):
            raise Refused("actual incomplete latent key birth state")
        return snapshot_wire(self.B)
    @classmethod
    def restore(cls,M,w,L,reference_token):
        from latent_identity_registry import restore_snapshot
        B=restore_snapshot(M.templates(),w,L,M.binding())
        try:
            S=cls(M,L,reference_token,B=B)
            if S.wire_state()!=w:raise ValueError("actual canonical completed map state")
            return S
        except BaseException:B.D.close();raise

@dataclass(frozen=True)
class Pending:
    owner:object
    epoch:int
    revision:int
    serial:int
    query:int
    old:int # same new query branch with old answer
    classes:tuple # (latent label, positive query mass relative current)
    rows:frozenset

def _count(D,n):return D.constant((F(n),)*2)
def _class_hits(D,C):
    L=D.L;A=[]
    for c in C.common:
        h=D.zero
        for j in range(1,C.k):
            R=[]
            for H in C.roles:
                z=D.zero
                for r,v in H.items():
                    k=D.index[r].get(c);L.charge()
                    if k is not None and v[j]:z=D.add(z,D.mul(D.var(r,k),_count(D,v[j])))
                if z==D.zero:break
                R.append(z)
            if len(R)==len(C.roles):h=D.add(h,D.product(R))
        if h!=D.zero:A.append((c,h))
    return tuple(A)

def prepare(S,f,scope=None,*,owner_certified=False,route="auto"):
    """Actual complete query target factor from same causal prior
    source chart. All outputs proper complete stopped WHOLE QUERY
    strings; first-boundary invalid renderer requires distinct
    actual fallback count law (not assumed here). No answer target."""
    if not owner_certified:raise ValueError("actual complete same raw-feature prior counts/disjoint rendered inverse and proper stopped query law")
    D=S.D;L=S.L;M=S.M
    p=pair(f.current,L);o=pair(f.old,L)
    if not 0<p[0]<=p[1]<=1 or not 0<o[0]<=o[1]<=1:raise ValueError("actual stopped query old/current targets")
    S.prepare_cells((c for R in f.roles for c in R),scope)
    C=bind_frame(D,f,S,scope)
    try:
        H=_class_hits(D,C);a=M.rate
        if H:
            R=denominator(D,C,route);empty=R.empty;inv=R.reciprocal
        else:empty=nonempty(D,C).no;inv=D.zero
        old=D.add(_count(D,1-a),D.mul(empty,D.constant(mul((a,a),div(o,p,L),L))))
        T=tuple((c,D.mul(D.mul(h,inv),D.constant(div((a,a),p,L))))for c,h in H)
        old=D.mul(old,S.birth);T=tuple((c,D.mul(v,S.birth))for c,v in T)
        z=old
        for c,v in T:z=D.add(z,v)
        return Pending(S,S.B.epoch,D.revision,S.serial,z,old,T,C.identity_rows)
    finally:C.close(D)

def joint(P,target,By):
    S=P.owner;D=S.D;L=S.L
    if P.epoch!=S.B.epoch or P.revision!=D.revision or P.serial!=S.serial:raise ValueError("actual same pending query posterior")
    if not S.M.head:return P.query
    By=pair(By,L)
    if not 0<By[0]<=By[1]<=1 or target is not None and(type(target)is not int or not 0<=target<len(S.M.answers)):
        raise ValueError("actual observed old stopped answer/literal index")
    z=P.old
    for c,v in P.classes:
        r=S.H[c];a=D.var(r,0)
        if target is not None:a=D.add(a,D.mul(D.var(r,target+1),D.constant(div(ONE,By,L))))
        z=D.add(z,D.mul(v,a))
    return z

def answer_components(P):
    """Exact actual marginal one-answer weights after observed query,
    preserving JOINT map/head parameter correlation. Old answer law
    same in every branch. Pending query factor not separately committed."""
    S=P.owner;D=S.D;L=S.L
    if P.epoch!=S.B.epoch:raise ValueError("actual same pending query posterior")
    if not S.M.head:return (F(1),)+(F(0),)*len(S.M.answers)
    z=S.B.predict(P.query,reference=S.reference)
    if z[0]!=z[1]or z[0]<=0:raise Refused("actual exact query evidence")
    A=[]
    for j in range(len(S.M.answers)+1):
        v=P.old if j==0 else D.zero
        for c,w in P.classes:v=D.add(v,D.mul(w,D.var(S.H[c],j)))
        p=S.B.predict(v,reference=S.reference)
        if p[0]!=p[1]:raise Refused("actual exact joint map/head posterior")
        A.append(p[0]/z[0])
    if not A[0]>0 or sum(A,F(0))!=1:raise ArithmeticError("actual proper stopped answer mixture")
    return tuple(A)

def stage_observed(P,target,By):
    """Complete actual one observed query+answer. Query-only detached
    mode head=False updates map with Q; attached updates J. Future
    query law generally DIFFERS across these two Bayes models."""
    S=P.owner;D=S.D
    Q=S.B.predict(P.query,reference=S.reference)
    r=joint(P,target,By)
    if S.M.local:
        if any(c.rows&P.rows for c in S.B.components):raise ValueError("actual unused local reference")
        K=D.scopes[r]-P.rows
        if K!=D.scopes[r]:
            Z=project(D,r,K)
            try:r=D.from_poly(Z)
            finally:Z.close()
        # No other pending factors retained across exact local reset.
        r=compact_trial_suffix(S.B,r,S.node_cut,S.row_cut,owner_certified=True,drop_rows=True)
    T=S.B.stage_relative(r,S.reference)
    return Q,T,div(T.probability,Q,S.L)


def runtime_launch(S,V,scope=None,*,owner_certified=False):
    """Actual complete prior renderer fallback for deployable proper
    JBM1. NO target observed/filtered yet. Enumerate distinct full
    fine donor bindings (may be expensive), retain actual feature
    values and rendered words; class eligibility deterministic
    onehot. Same denominator law as separable Panel source.
    """
    if not owner_certified or V.G.wire()!=S.M.G.wire()or V.bank.wire()!=S.M.bank.wire()or V.target_field!=1:
        raise ValueError("actual complete causal prior source view")
    from contextlib import closing
    from latent_awake_witness import all_of,is_value,reciprocal
    from stopped_witness_binding import Cursor
    M=S.M;P=M.P;D=S.D;L=S.L;R=P.direct();F0=[];keys=set();held=0
    try:
        ports=[]
        for a,f in zip(R.atoms,P.features):
            v=next((v for ref,v in a.columns if ref==f.ref),None)
            if v is None:raise AssertionError("actual raw feature witness variable")
            ports.append((f.group,v))
        with closing(R.assignments(V))as Y:
            for E in Y:
                C=tuple((g,E[v])for g,v in ports);w=R.render.apply(E,V.bank,L)
                n=4+len(w)+sum(2+len(v)for g,v in C);L.take(n);held+=n;F0.append((w,C));keys.update(C)
        S.prepare_cells(keys,scope);G=[];W=[]
        for w,C in F0:
            rows=tuple(sorted({S.key(D,c)for c in C}))
            for j in range(M.K):
                I=all_of(D,(is_value(D,r,j)for r in rows))
                L.take(4);held+=4;G.append((I,F(1)));W.append((w,j,I.yes))
        H=reciprocal(D,0,G,owner_certified=True,allow_empty=True);a=M.rate
        yield Cursor(0,None,0,(0,)),D.mul(S.birth,_count(D,1-a))
        v=D.product((S.birth,_count(D,a),H.empty))
        if v!=D.zero:yield Cursor(0,None,0,(1,)),v
        for w,j,z in W:
            v=D.product((S.birth,_count(D,a),H.root,z))
            if v!=D.zero:yield Cursor(0,w,0,(2,j)),v
    finally:L.release(held)

def begin_runtime(S,V,old_target,scope=None,*,owner_certified=False):
    """Actual same proper stopped query+answer law via joint Filter.
    old_target(field,effect,symbol,context) dispatches decoded current
    query (tag0), original JML empty fallback (tag1), common strongest
    old answer (field1, ANY tag). Caller actual public observer update.
    No class-independent posterior approximation.
    """
    from stopped_witness_binding import Kernel,Cursor
    from joint_binding_filter import Filter
    if not owner_certified:raise ValueError("actual stopped old observer/render certificate")
    D=S.D
    def launch(effect,context,is_old):
        if effect[0]!=2 or not S.M.head:
            yield Cursor(1,None,0,effect),D.one
        else:
            r=S.H[effect[1]]
            yield Cursor(1,None,0,effect),D.var(r,0)
            for j,w in enumerate(S.M.answers,1):
                yield Cursor(1,w,0,effect),D.var(r,j)
    kernel=Kernel(D,256,old_target,launch,owner_certified=True)
    init=runtime_launch(S,V,scope,owner_certified=True);H=[];held=0
    # Actual prior births happen before Filter freezes base epoch.
    try:
        for state,r in init:D.L.take(2);held+=2;H.append((state,r))
        return Filter(S.B,H,kernel,S.reference,owner_certified=True)
    finally:init.close();D.L.release(held)


def finish_runtime(S,F0,*,owner_reset_certified=False):
    """Actual complete observed query+answer STOP and no retained
    hidden effects. Local scopes integrated, new row/node suffix
    reclaimed exactly as source. No query/answer posterior double commit."""
    from stopped_witness_binding import terminal
    if not owner_reset_certified or F0.B is not S.B or not terminal(F0):raise ValueError("actual complete joint reset")
    if not S.M.local:return F0.finish(owner_reset_certified=True)
    R=frozenset(S.bound.values());F0.forget_fresh(R,never_read=True)
    r=compact_trial_suffix(S.B,F0.root,S.node_cut,S.row_cut,owner_certified=True,drop_rows=True)
    T=S.B.stage_relative(r,S.reference)
    a=max(T.probability[0],F0.mass[0]);b=min(T.probability[1],F0.mass[1])
    if a>b:raise ArithmeticError("actual local full joint evidence")
    S.B.commit(T);F0.close();return (a,b),T.reports
