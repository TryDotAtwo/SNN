"""Exact positive awake normalization for latent witness compatibility.

The compatible set may depend on global latent semantic values, not
only public source bytes. Fixed positive ticket weights and ALWAYS-ON
old reserve allow its latent denominator to be represented exactly
as a finite positive polynomial on the ACTUAL deterministic
compatibility support. No division by unknown prior parameters, no
fresh redraw of membership, no target-conditioned witness selection.
"""
from dataclasses import dataclass
from bisect import bisect_left,bisect_right
from fractions import Fraction as F
from bayesian_marked_forest import q,guard,vbytes,Refused
from latent_identity_registry import _identity
from latent_argument_dependency import rectangles,_event
from stopped_witness_binding import Cursor

@dataclass(frozen=True)
class Indicator:
    yes:int
    no:int

def _check(D,P):
    if not isinstance(P,Indicator)or any(type(r)is not int or not 0<=r<len(D.nodes)for r in (P.yes,P.no)):
        raise ValueError("actual complete positive deterministic indicator")
    return P

def _sum(D,X):
    z=D.zero
    for x in X:z=D.add(z,x)
    return z

def is_value(D,r,j):
    _identity(D,r);k=D.index[r].get(j)
    return Indicator(D.zero if k is None else D.var(r,k),
                     _sum(D,(D.var(r,i)for i,x in enumerate(D.active[r])if x!=j)))

def same(D,a,b):
    """Exact positive yes/no class equality; one common typed
    semantic carrier. Complement uses positive prefix/suffix sums,
    not subtraction or a quadratic Cartesian label-pair table."""
    _identity(D,a);_identity(D,b)
    if D.templates[D.rows[a][0]].identity!=D.templates[D.rows[b][0]].identity:
        raise ValueError("actual same typed latent carrier")
    if a==b:return Indicator(D.one,D.zero)
    L=D.L;B=D.active[b];n=len(B);held=2*(n+1);L.take(held)
    try:
        P=[D.zero]*(n+1);S=[D.zero]*(n+1)
        for i in range(n):P[i+1]=D.add(P[i],D.var(b,i))
        for i in range(n-1,-1,-1):S[i]=D.add(D.var(b,i),S[i+1])
        yes=no=D.zero
        for i,j in enumerate(D.active[a]):
            L.charge();v=D.var(a,i);l=bisect_left(B,j);h=bisect_right(B,j)
            if l<h:yes=D.add(yes,D.mul(v,D.var(b,l)))
            no=D.add(no,D.mul(v,D.add(P[l],S[h])))
        return Indicator(yes,no)
    finally:L.release(held)

def all_of(D,indicators):
    """Conjunction as positive first-failure partition. Every input
    indicator deterministic and complementary on actual same support."""
    y=D.one;n=D.zero
    for p in indicators:
        _check(D,p)
        n=D.add(n,D.mul(y,p.no));y=D.mul(y,p.yes)
    return Indicator(y,n)

def any_of(D,indicators):
    y=D.zero;n=D.one
    for p in indicators:
        _check(D,p)
        y=D.add(y,D.mul(n,p.yes));n=D.mul(n,p.no)
    return Indicator(y,n)

@dataclass(frozen=True)
class ValueCase:
    rect:object # actual exhaustive disjoint parent Rectangle
    value:int

def composition_equal(D,child,parents,cases,*,owner_certified=False):
    """Arbitrary actual deterministic typed operation table, compare
    its output to existing child identity. Parent aliases first unified.
    Rectangular factorization preserves all actual compatible values."""
    if not owner_certified:raise ValueError("actual complete typed deterministic operation certificate")
    C=tuple(cases);parents=tuple(parents);yes=no=D.zero
    with rectangles(D,child,parents,(x.rect for x in C),allow_child=True)as R:
        for masks,c in zip(R,C):
            if not isinstance(c,ValueCase)or type(c.value)is not int:raise ValueError("actual typed operation output label")
            v=_event(D,parents,masks);p=is_value(D,child,c.value)
            yes=D.add(yes,D.mul(v,p.yes));no=D.add(no,D.mul(v,p.no))
    return Indicator(yes,no)

@dataclass(frozen=True)
class Candidate:
    word:bytes # generated candidate bytes, NOT future observed query
    effect:object # actual semantic continuation from same witness
    ticket:object
    eligible:Indicator

@dataclass(frozen=True)
class Reciprocal:
    owner:object
    revision:int
    root:int
    distinct_groups:int
    max_count_states:int
    final_count_states:int
    empty:int # actual zero compatible-weight indicator (rho=0 optional)

def _masscell(x):return 3+vbytes(x)
def reciprocal(D,rho,groups,*,owner_certified=False,allow_empty=False):
    """1/(rho+Σ_i t_i c_i) on actual latent value support. Every
    c_i is a deterministic indicator with positive exact complement.
    Correct for arbitrarily CORRELATED eligibilities. Known rational
    t_i, no normalization of unknown continuous tickets.
    With explicit allow_empty and rho=0, reciprocal is zero on empty
    and separate empty indicator returned for owner's proper fallback.

    Sparse count convolution, grouping identical eligibility factors.
    DP keys are actual reachable weighted sums (not a guessed dense
    range). A structural D.zero state is skipped; logical zero may
    be retained safely until exact prior integration.
    """
    if not owner_certified:raise ValueError("actual deterministic complementary stable eligibility support certificate")
    L=D.L;rho=q(rho,L);guard(L,rho)
    if rho<0 or(rho==0 and not allow_empty):raise ValueError("actual always-eligible reserve or explicit zero-weight fallback")
    G={};base=rho;held=0;Z={};zh=0;peak=0
    def put(X,d,v):
        if v==D.zero:return 0
        if d in X:X[d]=D.add(X[d],v);return 0
        n=_masscell(d);L.take(n)
        try:X[d]=v
        except BaseException:L.release(n);raise
        return n
    try:
        for p,t in groups:
            _check(D,p);t=q(t,L);guard(L,t)
            if t<=0:raise ValueError("actual positive fixed witness ticket")
            if p.yes==D.zero:continue # actual never eligible (certified)
            if p.yes==D.one:base+=t;guard(L,base);continue
            k=(p.yes,p.no)
            if k not in G:
                n=_masscell(t);L.take(n);held+=n;G[k]=t
            else:
                a=G[k];b=a+t;guard(L,b);n=_masscell(b)-_masscell(a)
                if n>=0:L.take(n);held+=n
                else:L.release(-n);held+=n
                G[k]=b
        # Opposite deterministic memberships y and not-y: shift the
        # smaller fixed weight into the constant denominator and retain
        # only the difference on the larger side. This is exact on
        # support, no signed circuit factors.
        for k in tuple(G):
            if k not in G:continue
            rev=(k[1],k[0])
            if rev==k or rev not in G:continue
            a,b=G[k],G[rev];base+=min(a,b);guard(L,base)
            if a==b:
                del G[k];del G[rev];n=_masscell(a)+_masscell(b);L.release(n);held-=n
            else:
                keep,drop,v=(k,rev,a-b)if a>b else(rev,k,b-a)
                n=_masscell(v)-_masscell(a)-_masscell(b)
                if n>0:L.take(n);held+=n
                G[keep]=v;del G[drop]
                if n<0:L.release(-n);held+=n
        zh=put(Z,F(0),D.one);peak=1
        # Same denominator law independent of order. Sorting by actual
        # weights then structural IDs is deterministic, not a fit to
        # observed target or claim of universal minimum intermediate size.
        for (y,n),t in sorted(G.items(),key=lambda a:(a[1],a[0])):
            W={};wh=0
            try:
                for d,z in Z.items():
                    L.charge();wh+=put(W,d,D.mul(z,n))
                    v=d+t;guard(L,v);wh+=put(W,v,D.mul(z,y))
            except BaseException:L.release(wh);raise
            L.release(zh);Z=W;zh=wh;peak=max(peak,len(Z))
        root=empty=D.zero
        for d,z in Z.items():
            if base+d==0:empty=D.add(empty,z);continue
            p=1/(base+d);guard(L,p);root=D.add(root,D.mul(z,D.constant((p,p))))
        if root==D.zero and not allow_empty:raise ArithmeticError("actual complete positive reciprocal")
        return Reciprocal(D,D.revision,root,len(G),peak,len(Z),empty)
    finally:L.release(held+zh)

def latent_ticket_launch(D,candidates,rho,old_effect,*,owner_certified=False):
    """Proper exact finite awake joint query/answer branch launch under
    actual latent identity/composition map. Candidate eligibility is
    determined by PRIOR source and its own generated candidate render;
    actual future observed query/answer cannot appear in the provider.
    Each physical binding contributes its own fixed ticket. Identical
    eligibility groups share denominator only, not latent effect state.
    """
    if not owner_certified:raise ValueError("actual causal complete prior source bindings and stable deterministic membership certificate")
    L=D.L;W=[];held=0
    try:
        for c in candidates:
            if not isinstance(c,Candidate)or type(c.word)is not bytes:raise ValueError("actual generated witness bytes/effect")
            _check(D,c.eligible);t=q(c.ticket,L);guard(L,t)
            if t<=0:raise ValueError("actual positive ticket")
            n=4+vbytes(t);L.take(n);held+=n;W.append((c,t))
        rho=q(rho,L);guard(L,rho)
        if rho<=0:raise ValueError("actual positive old joint reserve")
        R=reciprocal(D,rho,((c.eligible,t)for c,t in W),owner_certified=True)
        yield Cursor(0,None,0,old_effect),D.mul(D.constant((rho,rho)),R.root)
        for c,t in W:
            p=D.product((D.constant((t,t)),c.eligible.yes,R.root))
            if p!=D.zero:yield Cursor(0,c.word,0,c.effect),p
    finally:L.release(held)
