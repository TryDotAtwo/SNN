"""Exact Bayesian class posterior on actual separable source joins.

Consumes training owner's immutable latent_join_keys.Panel.Frame:
roles[r][(physical feature group, raw value)] = (N,H_E1,...)
computed from the COMPLETE prior completed segment provider. N is
input-only prior witness geometry. H is the actual rendered-target
inverse slice; never restrict the prior witness set using H.

No donor Cartesian-product enumeration. Positive finite occupancy
statistics give the exact latent denominator on onehot support.
No raw loader, generator labels or source run.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from bayesian_marked_forest import (Bank,Read,Refused,ONE,ZERO,
                                    q,pair,guard,u,div,project)
from latent_identity_registry import MixedArena,IDENTITY,DIR,_identity
from latent_awake_witness import Indicator,is_value,all_of,any_of
from latent_partition_response import partitions

GLOBAL,SCOPED=range(2)
def _blob(w):return u(len(w))+w
def _sum(D,R):
    x=D.zero
    for r in R:x=D.add(x,r)
    return x
def _int(n,L):
    if type(n)is not int or n<0:raise ValueError("actual nonnegative count")
    if L.bits is not None and n.bit_length()>L.bits:raise Refused("actual source join count width")
    return n
def _product(X,L):
    z=1
    for v in X:L.charge();z=_int(z*v,L)
    return z
def _constant(D,n):
    a=F(n);guard(D.L,a);return D.constant((a,a))
def _cell(w):return 2+sum(1+(n.bit_length()+7)//8 for n in w)

@dataclass(frozen=True)
class KeyPolicy:
    """Physical causal feature-group -> common semantic carrier/key
    namespace. Actual templates have explicit categorical priors.
    Same (template,namespace,scope,raw value) means SAME latent key.
    Actual scope token emitted by decoded public lifetime rule, NOT
    a hidden answer label or a source-specific lookup table.
    """
    mode:int
    groups:tuple # (actual group ID, template ID, key namespace bytes)
    def __post_init__(self):
        G=tuple(self.groups)
        if type(self.mode)is not int or self.mode not in (GLOBAL,SCOPED)or not G or any(type(a)is not int or a<0 or type(b)is not int or b<0 or type(c)is not bytes for a,b,c in G)or tuple(sorted(G))!=G or len({a for a,b,c in G})!=len(G):raise ValueError("canonical actual causal key policy")
        object.__setattr__(self,"groups",G)
    def wire(self):
        return b'SBK1'+bytes((self.mode,))+u(len(self.groups))+b''.join(u(a)+u(b)+_blob(c)for a,b,c in self.groups)
    @classmethod
    def read(cls,w,L):
        R=Read(w,L)
        if R.get(4)!=b'SBK1':raise ValueError("actual segment key policy tag")
        m=R.get(1)[0];G=tuple((R.uint(),R.uint(),R.get(R.uint()))for _ in range(R.uint()))
        z=cls(m,G)
        if R.i!=len(w)or z.wire()!=w:raise ValueError("canonical segment key policy")
        return z
    def physical(self,cell,scope_token=None):
        g,w=cell
        if type(w)is not bytes:raise ValueError("actual public raw role value")
        for a,t,s in self.groups:
            if a==g:
                if self.mode==SCOPED:
                    if type(scope_token)is not bytes:raise ValueError("actual public semantic scope token")
                    k=_blob(s)+_blob(scope_token)+_blob(w)
                else:k=_blob(s)+_blob(w)
                return t,k
        raise ValueError("actual decoded feature group absent")
    def key(self,D,cell,scope_token=None):
        t,k=self.physical(cell,scope_token);r=D.row(t,k);_identity(D,r);return r

@dataclass(frozen=True)
class CountRows:
    roles:tuple # actual dict row ID->positive count vector
    k:int
    identity_rows:frozenset
    common:tuple # actual possible common labels
    labels:tuple # all actual offered prior labels
    total:tuple # actual denominator count per role
    cells:int
    def close(self,D):D.L.release(self.cells)

def bind_frame(D,f,keys,scope_token=None):
    """Alias only actual same physical key; distinct raw witness rows
    retain their COUNT multiplicity even if mapped key is same.
    Complete inverse maps are owner's disjoint rendered-hit partition."""
    L=D.L;roles=[];R=set();held=0;total=[];common=None;all_labels=set();type_ids=set()
    try:
        if type(f.k)is not int or f.k<1 or len(f.roles)<2:raise ValueError("actual separable variable-arity count chart")
        for r in f.roles:
            H={};labels=set();t=0
            for c,v in r.items():
                L.charge(1+len(v));v=tuple(v)
                if len(v)!=f.k or any(type(x)is not int for x in v)or v[0]<=0 or any(not 0<=x<=v[0]for x in v[1:]):raise ValueError("actual complete positive donor/inverse counts")
                i=keys.key(D,c,scope_token)
                name=D.templates[D.rows[i][0]].identity
                type_ids.add(name);labels.update(D.active[i]);all_labels.update(D.active[i]);R.add(i)
                if i not in H:
                    n=3+len(v);L.take(n);held+=n;H[i]=v
                else:H[i]=tuple(_int(a+b,L)for a,b in zip(H[i],v))
                t=_int(t+v[0],L)
            total.append(t);roles.append(H);common=labels if common is None else common&labels
        if len(type_ids)>1:raise ValueError("actual common typed latent carrier across join roles")
        return CountRows(tuple(roles),f.k,frozenset(R),tuple(sorted(common or ())),tuple(sorted(all_labels)),tuple(total),held)
    except BaseException:L.release(held);raise

def nonempty(D,C):
    """Exact join-exists indicator. Denominator magnitude unnecessary
    on a no-hit target. For a never-match event this retains NEGATIVE
    likelihood evidence from nonempty wrong-output expert."""
    if not C.common:return Indicator(D.zero,D.one)
    # A physical key offered in every role guarantees at least one
    # compatible tuple regardless of its actual latent value.
    if set.intersection(*(set(x)for x in C.roles)):return Indicator(D.one,D.zero)
    return any_of(D,(all_of(D,(any_of(D,(is_value(D,r,c)for r in H if c in D.index[r]))for H in C.roles))for c in C.common))

def numerator(D,C):
    """h(z)=sum inverse E sum class c product actual per-role
    compatible inverse counts. No product-witness enumeration.
    These are exact raw rendering inverses, not learned target labels."""
    z=D.zero;L=D.L
    for j in range(1,C.k):
        if any(not any(v[j]for v in H.values())for H in C.roles):continue
        for c in C.common:
            X=[]
            for H in C.roles:
                y=D.zero
                for r,v in H.items():
                    L.charge()
                    k=D.index[r].get(c)
                    if k is not None and v[j]:
                        y=D.add(y,D.mul(D.var(r,k),_constant(D,v[j])))
                if y==D.zero:break
                X.append(y)
            if len(X)==len(C.roles):z=D.add(z,D.product(X))
    return z

@dataclass(frozen=True)
class Denominator:
    owner:object
    revision:int
    reciprocal:int
    empty:int
    route:str
    peak_states:int
    final_counts:int

def _finish(D,H,route,peak):
    z=D.zero
    for n,p in H.items():
        if n:z=D.add(z,D.mul(p,_constant(D,F(1,n))))
    return Denominator(D,D.revision,z,H.get(0,D.zero),route,peak,len(H))

def _density(D,C):
    """Actual row contribution vector across ALL roles; physical
    aliases shared, not independent role copies."""
    return tuple((r,tuple(H.get(r,(0,))[0]for H in C.roles))for r in sorted(C.identity_rows))

def _fixed(D,C):
    if not C.common:return Denominator(D,D.revision,D.zero,D.one,"empty",1,1)
    if len(C.labels)==1 or len(C.identity_rows)==1:
        n=_product(C.total,D.L)
        if n:return Denominator(D,D.revision,_constant(D,F(1,n)),D.zero,"constant",1,1)
        return Denominator(D,D.revision,D.zero,D.one,"constant-empty",1,1)
    return None

def _occupancy(D,C):
    """Shared occupancy count polynomial. Keep all possible common
    label columns, except one may be omitted when ALL active labels
    common (last column determined by integer fixed totals). Labels
    unable to occur in every role contribute no witness product.
    Each unique physical latent key is applied exactly once.
    """
    L=D.L;m=len(C.roles);J=C.common
    omit=J[-1]if C.labels==J else None
    K=tuple(c for c in J if c!=omit);I={c:i for i,c in enumerate(K)}
    a=len(K);n=a*m;Z={};held=0;H={};hh=0;peak=0
    def put(T,w,z):
        if z==D.zero:return 0
        if w in T:T[w]=D.add(T[w],z);return 0
        t=_cell(w);L.take(t)
        try:T[w]=z
        except BaseException:L.release(t);raise
        return t
    def put_count(n,z):
        nonlocal hh
        if n in H:H[n]=D.add(H[n],z)
        else:
            t=_cell((n,));L.take(t);hh+=t;H[n]=z
    try:
        held=put(Z,(0,)*n,D.one);peak=1
        for r,v in _density(D,C):
            E=[];other=D.zero
            for j,c in enumerate(D.active[r]):
                if c in I:E.append((I[c],D.var(r,j)))
                else:other=D.add(other,D.var(r,j))
            if other!=D.zero:E.append((-1,other))
            Q={};qh=0
            try:
                for w,z in Z.items():
                    for j,p in E:
                        L.charge(1+(m if j>=0 else 0))
                        if j<0:x=w
                        else:
                            h=j*m;u0=tuple(_int(i+d,L)for i,d in zip(w[h:h+m],v));x=w[:h]+u0+w[h+m:]
                        qh+=put(Q,x,D.mul(z,p))
            except BaseException:L.release(qh);raise
            L.release(held);Z=Q;held=qh;peak=max(peak,len(Z))
        for w,z in Z.items():
            L.charge(1+n);k=0
            for i in range(a):k=_int(k+_product(w[i*m:(i+1)*m],L),L)
            if omit is not None:
                u0=tuple(C.total[j]-sum(w[i*m+j]for i in range(a))for j in range(m))
                if min(u0)<0:raise ArithmeticError("actual omitted occupancy column")
                k=_int(k+_product(u0,L),L)
            put_count(k,z)
        return _finish(D,H,"occupancy",peak)
    finally:L.release(held+hh)

def _partition(D,C):
    """Exact alternate symmetric label-free occupancy statistic.
    Evaluate n once per local anonymous partition, preserve actual
    global onehot variables via injective-label partition factor."""
    L=D.L;m=len(C.roles);W=dict(_density(D,C));H={};held=0;peak=0;P=partitions(D,tuple(sorted(C.identity_rows)))
    try:
        for mapping,z in P:
            G={}
            for r,c in mapping:
                L.charge(m);v=W[r];a=G.get(c,(0,)*m);G[c]=tuple(_int(x+y,L)for x,y in zip(a,v))
            n=0
            for v in G.values():n=_int(n+_product(v,L),L)
            if n in H:H[n]=D.add(H[n],z)
            else:t=_cell((n,));L.take(t);held+=t;H[n]=z
            peak=max(peak,len(H))
        return _finish(D,H,"partition",peak)
    finally:P.close();L.release(held)

def _cap_mul(a,b,cap):return min(cap,a*b)
def _cap_pow2(n,cap):return cap if n>=cap.bit_length()else min(cap,1<<n)

def _forecast(D,C):
    """Actual geometry-only operation-count forecasts, saturated at
    available resource. Not a hard wall prediction or proof of
    infeasibility. Sparse exact execution may fit despite upper."""
    L=D.L;n=len(C.identity_rows);k=len(C.labels);b=min(n,k);m=len(C.roles);cap=max(1,L.work-L.used+1)
    a=len(C.common)-int(C.common==C.labels)
    x=1
    for r in C.identity_rows:
        u0=sum(c in C.common for c in D.active[r])
        x=_cap_mul(x,max(1,u0+int(any(c not in C.common for c in D.active[r]))),cap)
    y=1
    for i in range(max(0,a)):
        for v in C.total:y=_cap_mul(y,v+1,cap)
        if y>=cap:break
    occ=min(cap,max(1,n)*max(1,k)*max(1,m)*min(x,y))
    # Bell/Stirling bound for actual offered finite carrier. Avoid a
    # forecast computation itself larger than remaining named work.
    if n*b>max(0,L.work-L.used):return occ,cap
    S=[0]*(b+1);S[0]=1
    for i in range(n):
        T=[0]*(b+1)
        for j in range(1,min(i+1,b)+1):L.charge();T[j]=min(cap,j*S[j]+S[j-1])
        S=T
    p=min(cap,sum(S))*min(cap,max(1,n)*max(1,m)+max(1,k)*max(1,b)*_cap_pow2(b,cap))
    return occ,min(cap,p)

def denominator(D,C,route="auto"):
    r=_fixed(D,C)
    if r is not None:return r
    if route=="auto":
        a,b=_forecast(D,C);route="partition"if b<a else"occupancy"
    if route=="occupancy":return _occupancy(D,C)
    if route=="partition":return _partition(D,C)
    raise ValueError("actual exact denominator route")

class DenomCache:
    """Optional reuse of SAME complete prior input geometry across
    observed target inverse slices. Key uses actual persistent row IDs
    and complete denominator counts, role-permutation invariant.
    No H/target-dependent shortcut. Clear before row/graph remap;
    live roots must be supplied as actual anchors if collecting."""
    def __init__(self,D):
        self.D=D;self.revision=D.revision;self.data={};self.held=0
    def key(self,C):
        return tuple(sorted(tuple(sorted((r,v[0])for r,v in H.items()))for H in C.roles))
    def get(self,C,route="auto"):
        D=self.D
        if self.revision!=D.revision:raise ValueError("actual denominator cache row/graph revision")
        k=self.key(C);v=self.data.get(k)
        if v is not None:return v
        v=denominator(D,C,route);n=3+sum(1+2*len(x)for x in k)
        if D.L.live+n<=D.L.cells:
            try:D.L.take(n)
            except Refused:return v
            self.held+=n
            try:self.data[k]=v
            except MemoryError:self.held-=n;D.L.release(n)
        return v
    def close(self):self.D.L.release(self.held);self.held=0;self.data.clear()

@dataclass(frozen=True)
class Factor:
    root:int
    identity_rows:frozenset
    route:str
    states:int

def expert(D,f,keys,scope_token=None,*,fallback="original",invalid_fallback="original",route="auto",cache=None,owner_certified=False,valid_rendered_certified=False,invalid_count=None):
    """Exact expert ratio against SAME current proper old stopped
    segment probability f.current. Complete nonempty latent join emits
    uniform distinct donor bindings; empty has actual declared old
    fallback. No-match still supplies denominator/empty penalty.
    """
    if not owner_certified:raise ValueError("actual causal complete prior segment provider and exact disjoint rendered inverse/STOP binding")
    if not valid_rendered_certified and invalid_count is None:raise Refused("actual every generated binding valid first-boundary segment OR complete invalid-count fallback required")
    if cache is not None and cache.D is not D:raise ValueError("actual denominator owner")
    p=pair(f.current,D.L);b=pair(f.old,D.L)
    if not 0<p[0]<=p[1]<=1 or not 0<b[0]<=b[1]<=1:raise ValueError("actual complete stopped segment old target masses")
    a=ONE if fallback=="current"else div(b,p,D.L)if fallback=="original"else None
    I=ONE if invalid_fallback=="current"else div(b,p,D.L)if invalid_fallback=="original"else None
    if a is None or I is None:raise ValueError("actual empty/invalid join fallback")
    C=bind_frame(D,f,keys,scope_token)
    try:
        h=numerator(D,C)
        # Actual complete invalid rendered-binding count, prior geometry
        # only. Owner certifies 0<=h+u<=n pointwise and invalid fallback
        # proper stopped law. If every generated binding valid, u=0.
        u0=D.zero if valid_rendered_certified else invalid_count(D,f,C,keys,scope_token)
        if type(u0)is not int or not 0<=u0<len(D.nodes):raise ValueError("actual complete positive invalid-count factor")
        if h==D.zero and u0==D.zero:
            e=nonempty(D,C).no
            z=D.mul(e,D.constant(a))
            return Factor(z,C.identity_rows,"no-hit/existence",0)
        # Sufficient exact all-hit certificate: one inverse contains
        # every role cell. All complete witness hits, no count reciprocal.
        if u0==D.zero and any(all(all(v[j]==v[0]for v in H.values())for H in C.roles)for j in range(1,C.k)):
            E=nonempty(D,C);z=D.add(D.mul(E.yes,D.constant(div(ONE,p,D.L))),D.mul(E.no,D.constant(a)))
            return Factor(z,C.identity_rows,"all-hit/existence",0)
        R=denominator(D,C,route)if cache is None else cache.get(C,route)
        z=D.add(D.mul(D.mul(h,R.reciprocal),D.constant(div(ONE,p,D.L))),
                D.mul(R.empty,D.constant(a)))
        if u0!=D.zero:z=D.add(z,D.mul(D.mul(u0,R.reciprocal),D.constant(I)))
        return Factor(z,C.identity_rows,R.route,R.peak_states)
    finally:C.close(D)

def fixed_gate(D,alpha):
    x=q(alpha,D.L);guard(D.L,x)
    if not 0<=x<1:raise ValueError("actual positive current old reserve")
    return D.constant((1-x,1-x)),D.constant((x,x))
def shared_gate(D,row,old_label=0,join_label=1):
    if type(row)is not int or not 0<=row<len(D.rows)or D.kind[row]!=DIR or set(D.active[row])!={old_label,join_label}or old_label==join_label:raise ValueError("actual proper shared two-choice Dirichlet gate with old support")
    return D.var(row,D.index[row][old_label]),D.var(row,D.index[row][join_label])

def mixture(D,old_mark,experts,*,owner_certified=False):
    """Arbitrary complete proper outer recipe-choice row incl current
    base. Same map/operation bank across all actual recipes, no
    unknown continuous awake ticket denominator."""
    if not owner_certified:raise ValueError("actual proper complete outer categorical row")
    z=old_mark;R=set();routes=[];maxstates=0
    for mark,E in experts:
        if not isinstance(E,Factor):raise ValueError("actual expert factor")
        z=D.add(z,D.mul(mark,E.root));R.update(E.identity_rows);routes.append(E.route);maxstates=max(maxstates,E.states)
    return Factor(z,frozenset(R),"+".join(routes),maxstates)

def observe(B,F0,count,reference_token,*,retire_local=False,owner_certified=False):
    """Actual complete observed segment joint factor. Grouped count
    only for verified repeated identical full causal charts/old law
    and SAME global scope; local redraw integrates one occurrence
    FIRST then powers its factor (shared operation rows retained).
    Public Prior.append(actual completed bytes) caller AFTER commit.
    """
    if not owner_certified or type(count)is not int or count<1:raise ValueError("actual chronology, multiplicity and no lost state across completed segment")
    D=B.D;r=F0.root
    if retire_local:
        if any(c.rows & F0.identity_rows for c in B.components):raise ValueError("actual fresh independent segment-local identity rows")
        K=D.scopes[r]-F0.identity_rows
        if K!=D.scopes[r]:
            P=project(D,r,K)
            try:r=D.from_poly(P)
            finally:P.close()
    r=D.power(r,count);T=B.stage_relative(r,reference_token);B.commit(T)
    return T


@dataclass(frozen=True)
class GeneralWitness:
    word:bytes
    ticket:object
    eligible:object # latent_awake_witness.Indicator
    valid:bool
    terminal:object=None # actual explicit delimiter/STOP event tag when needed

def general_expert(D,witnesses,target,old,current,*,identity_rows,target_terminal=None,
                   fallback="original",invalid_fallback="original",
                   owner_certified=False):
    """General exact fallback for ANY actual complete finite prior
    witness set/renderer, including already linked/cyclic roles. No
    count-chart separability assumed. Eligibility is a stable actual
    onehot predicate; rendered word computed BEFORE target. Each
    distinct physical binding counted once; invalid output declared
    fallback, or owner supplies already-valid first-boundary pushforward.

    This source target factor requires no discarded hidden witness
    effect across segment boundary (otherwise use full joint Filter).
    All input witnesses are processed for denominator regardless hit.
    Cost may be exponential; explicit resource refusal.
    """
    if not owner_certified or type(target)is not bytes:raise ValueError("actual complete causal prior witness/renderer/STOP certificate")
    from latent_awake_witness import reciprocal,_check
    L=D.L;p=pair(current,L);b=pair(old,L)
    if not 0<p[0]<=p[1]<=1 or not 0<b[0]<=b[1]<=1:raise ValueError("actual stopped target masses")
    a=ONE if fallback=="current"else div(b,p,L)if fallback=="original"else None
    I=ONE if invalid_fallback=="current"else div(b,p,L)if invalid_fallback=="original"else None
    if a is None or I is None:raise ValueError("actual declared fallback")
    G=[];held=0;H=U=D.zero;rows=frozenset(identity_rows)
    for r in rows:_identity(D,r)
    try:
        for w in witnesses:
            if not isinstance(w,GeneralWitness)or type(w.word)is not bytes or type(w.valid)is not bool:raise ValueError("actual generated witness")
            c=_check(D,w.eligible);t=q(w.ticket,L);guard(L,t)
            if t<=0:raise ValueError("actual positive fixed witness ticket")
            L.take(3);held+=3;G.append((c,t))
            # Target used ONLY numerator; all candidates retained G.
            if not w.valid:U=D.add(U,D.mul(c.yes,_constant(D,t)))
            elif w.word==target and w.terminal==target_terminal:H=D.add(H,D.mul(c.yes,_constant(D,t)))
        R=reciprocal(D,0,G,owner_certified=True,allow_empty=True)
        z=D.add(D.mul(D.mul(H,R.root),D.constant(div(ONE,p,L))),D.mul(R.empty,D.constant(a)))
        if U!=D.zero:z=D.add(z,D.mul(D.mul(U,R.root),D.constant(I)))
        return Factor(z,rows,"general-prior-witness",R.max_count_states)
    finally:L.release(held)
