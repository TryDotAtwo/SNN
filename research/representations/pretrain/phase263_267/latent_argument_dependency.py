"""General latent argument-operation birth as a prior-density edit.

Independent fine persistent key rows are actual one-hot variables. An
alternative causal dependency DAG replaces selected child priors by
proper categorical K(child | selected parent values, operation rows).
The complete observed path likelihood must be the SAME function of
these variables and all other priors. Then exact source evidence ratio
is a joint posterior expectation of a positive density ratio. No
answer-conditioned provider or implicit source-specific key universe.
"""
from dataclasses import dataclass
from contextlib import contextmanager
from fractions import Fraction as F
from latent_identity_registry import MixedArena,DIR,IDENTITY,_identity
from bayesian_marked_forest import Bank,Refused,ONE,ZERO,q,guard,add,div

@dataclass(frozen=True)
class Rectangle:
    # Actual unique physical parent variables, in Binding.parents order.
    # Repeated argument aliases already share that one parent variable.
    masks:tuple

@dataclass(frozen=True)
class Fixed:
    p:tuple

@dataclass(frozen=True)
class Shared:
    row:int # actual fresh operation-parameter DIR row, not persistent child

@dataclass(frozen=True)
class Case:
    rect:Rectangle
    law:object # Fixed or Shared

@dataclass(frozen=True)
class Binding:
    child:int
    parents:tuple
    cases:tuple

@contextmanager
def rectangles(D,child,parents,rects,*,allow_child=False):
    """Verify EXACT disjoint-cover product of actual fine prior support.
    Arbitrary explicit finite proper row table is the singleton fallback;
    compact rectangles share rows without expanding all label tuples.
    Aliases must be projected onto unique physical parent IDs first.
    """
    _identity(D,child);parents=tuple(parents);rects=tuple(rects);L=D.L
    if len(set(parents))!=len(parents)or(child in parents and not allow_child):raise ValueError("unique actual argument variables; dependency child distinct")
    for r in parents:_identity(D,r)
    held=3+len(parents)+len(rects)+sum(len(D.active[r])for r in parents);L.take(held)
    try:
        S=tuple(frozenset(D.active[r])for r in parents);volume=1
        for x in S:
            L.charge()
            volume*=len(x)
            if L.bits is not None and volume.bit_length()>L.bits:raise Refused("actual finite argument domain width")
        R=[];used=0
        for r in rects:
            if not isinstance(r,Rectangle)or len(r.masks)!=len(S)or any(type(a)not in (tuple,frozenset)for a in r.masks):raise ValueError("actual immutable parent rectangle")
            n=2+sum(1+len(x)for x in r.masks);L.take(n);held+=n
            z=tuple(frozenset(x)for x in r.masks)
            if any(not a or not a<=b for a,b in zip(z,S)):raise ValueError("actual nonempty parent support masks")
            v=1
            for a in z:v*=len(a);L.charge(1+len(a))
            for x in R:
                L.charge(1+sum(min(len(a),len(b))for a,b in zip(z,x)))
                if all(not a.isdisjoint(b)for a,b in zip(z,x)):raise ValueError("overlapping parent rectangles")
            R.append(z);used+=v
        if used!=volume:raise ValueError("incomplete actual conditional row table")
        yield tuple(R)
    finally:L.release(held)

def _event(D,parents,masks):
    factors=[]
    for r,S in zip(parents,masks):
        a=D.zero
        for j in sorted(S):a=D.add(a,D.var(r,D.index[r][j]))
        factors.append(a)
    return D.product(factors)

def _law(D,child,law):
    p=D.alpha[child];L=D.L
    if isinstance(law,Fixed):
        Q=tuple(q(x,L)for x in law.p)
        if len(Q)!=len(p)or min(Q)<0 or sum(Q)!=1:raise ValueError("actual proper point conditional row")
        if any(a and not b for a,b in zip(Q,p)):raise ValueError("new support not in fine prior")
        return tuple((j,D.constant((a,a)),a/p[j])for j,a in enumerate(Q)if a)
    if isinstance(law,Shared):
        r=law.row
        if type(r)is not int or not 0<=r<len(D.rows)or D.kind[r]!=DIR or len(D.alpha[r])!=len(p):
            raise ValueError("actual shared fresh typed operation row")
        if any(a and not b for a,b in zip(D.alpha[r],p)):raise ValueError("new operation support not in fine prior")
        # Same outcome TYPE and actual physical row mapping verified by
        # owner; numeric arity alone is never a semantic certificate.
        return tuple((j,D.var(r,k),1/p[j])for k,j in enumerate(D.active[r]))
    raise ValueError("actual fixed or shared proper conditional row")

@dataclass(frozen=True)
class PriorFactor:
    owner:object
    revision:int
    root:int
    ceiling:F

def conditional_factor(D,B):
    """Actual everywhere normalized conditional row K under declared
    code. A parent rectangle's indicator multiplies the child's
    conditional/prior density ratio. Sum over disjoint exhaustive rows.
    """
    if not isinstance(B,Binding):raise ValueError("actual typed binding")
    parents=tuple(B.parents);p=_identity(D,B.child);C=tuple(B.cases)
    z=D.zero;top=F(0)
    with rectangles(D,B.child,parents,(x.rect for x in C))as R:
        for masks,case in zip(R,C):
            y=D.zero
            for j,k,b in _law(D,B.child,case.law):
                c=1/p[j];guard(D.L,c,b)
                a=D.product((D.constant((c,c)),D.var(B.child,D.index[B.child][j]),k))
                y=D.add(y,a);top=max(top,b)
            z=D.add(z,D.mul(_event(D,parents,masks),y))
    return PriorFactor(D,D.revision,z,top)

def _topological(B):
    B=tuple(B);I={}
    for b in B:
        if not isinstance(b,Binding)or b.child in I:raise ValueError("each actual child prior is replaced ONCE")
        I[b.child]=b
    degree={r:0 for r in I};out={r:[]for r in I}
    for r,b in I.items():
        for j in b.parents:
            if j in I:
                degree[r]+=1;out[j].append(r)
    Q=[r for r,n in degree.items()if not n];k=0
    while k<len(Q):
        i=Q[k];k+=1
        for j in out[i]:
            degree[j]-=1
            if not degree[j]:Q.append(j)
    if len(Q)!=len(B):raise ValueError("acyclic actual latent argument prior")
    return tuple(I[i]for i in Q)

def dependency_factor(D,bindings,*,owner_certified=False):
    """Static finite DAG prior ratio. For open causal key registration
    owner must additionally ensure parent keys exist before actual child
    birth, the rule is applied once, and all path-dependent differences
    are represented at their actual branch. Merely allocating symbolic
    row IDs before source replay is not a causal birth proof.
    """
    if not owner_certified:raise ValueError("actual typed prior/provider/all-path value-only likelihood certificate required")
    B=tuple(bindings);L=D.L
    n=7*len(B)+sum(len(b.parents)for b in B);L.charge(n);L.take(n)
    try:
        R=[];top=F(1)
        for b in _topological(B):
            P=conditional_factor(D,b);R.append(P.root);top*=P.ceiling;guard(L,top)
        return PriorFactor(D,D.revision,D.product(R),top)
    finally:L.release(n)

def dependency_ratio(B,bindings,reference_token,*,owner_certified=False):
    """Joint source evidence ratio under changed child priors, not a
    product of per-child posterior/marginal gains. All other prior
    factors, public control, parser and value-only effects unchanged.
    """
    P=dependency_factor(B.D,bindings,owner_certified=owner_certified);l,h=B.predict(P.root,reference=reference_token)
    h=min(h,P.ceiling)
    if l>h:raise ArithmeticError("actual directed prior-ratio enclosure")
    return (l,h),P

def universal_ceiling(D,children):
    """ALL proper conditional laws on these existing finite child
    supports, even latent operation-parameter dependent ones. It is
    independent of source answers or argument choices and not a quality
    guarantee. More support/changed semantic effect requires rebuild.
    """
    R=tuple(children)
    if len(set(R))!=len(R):raise ValueError("distinct actual changed child priors")
    z=F(1)
    for r in R:
        a=_identity(D,r);z/=min(x for x in a if x);guard(D.L,z)
    return z

def replace_prior(B,P,reference_token,*,exact_history=False):
    """Current exact fine posterior times actual complete prior ratio,
    producing the chosen finite-DAG posterior in the ORIGINAL product
    prior coordinates. Retain the factor for all future reads; DO NOT
    apply it a second time. This is a model migration, not a new answer.
    For open provider births owner must manage actual causal once-only
    extension/snapshot. The physical CP must encode that control.
    """
    if not exact_history or P.owner is not B.D or P.revision!=B.D.revision:raise ValueError("actual exact fine likelihood history and current verified new prior ratio required")
    T=B.stage_relative(P.root,reference_token);B.commit(T);return T

@dataclass(frozen=True)
class RowClass:
    rect:Rectangle
    identity:bytes # actual shared row semantics, physical code separate

@dataclass(frozen=True)
class TableBound:
    scores:tuple # actual (row identity, ((child label,(lo,hi)),...))
    offer:tuple  # deterministic proper row witness (identity, chosen label)
    evidence:tuple # max lower offered vs all-table upper

def one_child_table_bound(B,child,parents,partition,*,owner_certified=False):
    """Exact all-real arbitrary proper POINT table at ONE edited child.
    Partition of parent values and actual tied row names are fixed.
    Joint posterior counts, NOT product of individual marginals. If
    bounds exact, returned deterministic offer attains the upper.
    Does NOT upper bound a kernel depending on other latent parameter
    values correlated under this posterior, nor multiple changed births.
    Such candidates must use full dependency_factor or universal_ceiling.
    """
    if not owner_certified:raise ValueError("actual value-only likelihood/partition/complete fine posterior certificate required")
    D=B.D;L=D.L;p=_identity(D,child);C=tuple(partition);parents=tuple(parents)
    if any(not isinstance(c,RowClass)or type(c.identity)is not bytes for c in C):raise ValueError("actual physical row classes")
    S={};held=0
    try:
        with rectangles(D,child,parents,(x.rect for x in C))as R:
            for c,m in zip(C,R):
                L.charge()
                if c.identity not in S:
                    n=2+len(c.identity)+2*len(D.active[child]);L.take(n);held+=n
                    S[c.identity]={j:ZERO for j in D.active[child]}
                v=S[c.identity];a=_event(D,parents,m)
                for k,j in enumerate(D.active[child]):
                    z=D.mul(a,D.var(child,k))
                    w=div(B.predict(z),(p[j],p[j]),L)
                    v[j]=add(v[j],w,L)
        lo=hi=F(0);out=[];rows=[]
        for c,V in sorted(S.items()):
            j=max(V,key=lambda k:(V[k][0],-k))
            lo+=V[j][0];hi+=max(x[1]for x in V.values());guard(L,lo,hi)
            out.append((c,j));rows.append((c,tuple(sorted(V.items()))))
        hi=min(hi,universal_ceiling(D,(child,)))
        if lo>hi:raise ArithmeticError("actual all-table evidence enclosure")
        return TableBound(tuple(rows),tuple(out),(lo,hi))
    finally:L.release(held)
