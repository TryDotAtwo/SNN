"""Positive exact online posterior of raw fields + semantic answer.

The decoded owner supplies finite proper joint emission/effect rows,
not a separately normalized shadow posterior depending on unknown
parameters. Every raw BYTE and actual STOP is an observed event.
An immutable hidden state contains all actual future-relevant effects
and local physical draws (or owner exact quotient). Global persistent
identities and fresh operation-row probabilities live in MixedArena.

Keep a joint unnormalized frontier THROUGH query STOP and answer.
Base Bank may be collapsed/updated only at a certified semantic reset
where all remaining latent memory is in global prior coordinates.
No dataset loader, fitting or fixtures.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bayesian_marked_forest import (Bank,Component,Refused,ONE,ZERO,C,V,A,M,
                                    q,pair,guard,add,mul,div,project,integral)
from latent_identity_registry import MixedArena,DIR,IDENTITY

@dataclass(frozen=True)
class ScopeValue:
    """Frame/call local physical draw state. Actual owner keys include
    namespace and birth occurrence as needed; no raw equality implies
    reuse unless the decoded lifetime/key rule says so."""
    values:tuple=()
    def _get(self,key):
        if type(key)is not bytes:raise ValueError("actual immutable local binding key")
        for k,j in self.values:
            if k==key:return True,j
        return False,None
    def _put(self,key,j):return ScopeValue(tuple(sorted(self.values+((key,j),))))
    def fixed(self,D,key,probabilities):
        have,j=self._get(key)
        p=tuple(q(x,D.L)for x in probabilities)
        if not p or min(p)<0 or sum(p)!=1:raise ValueError("actual proper local birth row")
        # If prior call is reused, owner certifies same physical type
        # and value meaning, not necessarily same CURRENT birth weights.
        if have:
            if not 0<=j<len(p):raise ValueError("actual same typed local draw")
            return ((self,j,D.one),)
        return tuple((self._put(key,j),j,D.constant((v,v)))for j,v in enumerate(p)if v)
    def parameter(self,D,key,row):
        if type(row)is not int or not 0<=row<len(D.rows)or D.kind[row]!=DIR:raise ValueError("actual fresh proper operation row")
        have,j=self._get(key)
        if have:
            if not 0<=j<len(D.alpha[row]):raise ValueError("actual same typed local draw")
            return ((self,j,D.one),)
        return tuple((self._put(key,j),j,D.var(row,k))for k,j in enumerate(D.active[row]))
    def retire(self,keys,*,never_read=False):
        if not never_read:raise ValueError("local physical effect lifetime certificate")
        S=frozenset(keys);return ScopeValue(tuple((k,j)for k,j in self.values if k not in S))

def persistent(D,row):
    """Timeless independent global categorical value on actual key row.
    Repeated appearances of these marks are idempotent, not redraws.
    Owner may use a local Assignment to avoid impossible branches."""
    if type(row)is not int or not 0<=row<len(D.rows)or D.kind[row]!=IDENTITY:raise ValueError("actual persistent typed binding")
    return tuple((j,D.var(row,k))for k,j in enumerate(D.active[row]))

def conditional_birth(D,child,parents_resolved,kernel,*,birth_certified=False):
    """One actual path-specific FIRST birth on an unused independent
    reference identity row. kernel is actual 'fixed' proper row or
    ('shared',DIR row), selected by resolved parent VALUES. Return
    positive ratio K_j/π_j times child indicator.
    Owner must preserve birth status per actual latent path/lifetime
    and prohibit access to this value BEFORE birth. Do not use registry
    allocation order or repeated key lookup as a birth certificate.
    """
    if not birth_certified:raise ValueError("actual same physical first birth and causal resolved parent row certificate")
    if type(child)is not int or not 0<=child<len(D.rows)or D.kind[child]!=IDENTITY:raise ValueError("actual unused persistent child reference")
    L=D.L;p=D.alpha[child];kind,row=kernel
    if kind=="fixed":
        r=tuple(q(x,L)for x in row)
        if len(r)!=len(p)or min(r)<0 or sum(r)!=1:raise ValueError("actual proper conditional birth row")
        if any(x and not y for x,y in zip(r,p)):raise ValueError("child support exceeds reference")
        K=tuple((j,D.constant((x,x)))for j,x in enumerate(r)if x)
    elif kind=="shared":
        if type(row)is not int or not 0<=row<len(D.rows)or D.kind[row]!=DIR or len(D.alpha[row])!=len(p):raise ValueError("actual shared typed conditional operation row")
        if any(x and not y for x,y in zip(D.alpha[row],p)):raise ValueError("child support exceeds reference")
        K=tuple((j,D.var(row,k))for k,j in enumerate(D.active[row]))
    else:raise ValueError("actual conditional birth implementation")
    out=[]
    for j,k in K:
        z=1/p[j];guard(L,z)
        out.append((j,D.product((D.constant((z,z)),D.var(child,D.index[child][j]),k))))
    return tuple(out)

def _intersect(x,y):
    z=max(x[0],y[0]),min(x[1],y[1])
    if z[0]>z[1]:raise ArithmeticError("actual same-law directed enclosures disagree")
    return z
def _sum(D,R):
    z=D.zero
    for r in R:z=D.add(z,r)
    return z
def _node(D,r):
    if type(r)is not int or not 0<=r<len(D.nodes):raise ValueError("actual positive factor root")
    return r

@dataclass(frozen=True)
class Trial:
    owner:object
    serial:int
    frontier:tuple
    root:int
    evidence:tuple   # all observed prefix likelihood / actual gauge
    relative:tuple   # current conditional / current actual gauge
    probability:tuple
    cells:int

class Filter:
    """Conditional exact positive finite frontier for one actual model.
    Kernel(state, symbol, public_context) gives all successor/factor
    pairs for THAT symbol, using only causal known prefix. Row over all
    symbols/effects is proper under owner-decoded model. A first-birth
    reference-density ratio may normalize only after integrating its
    actually unused independent child coordinate; owner certifies that
    path-specific law, not an arbitrary pointwise probability row.
    Actual STOP termination certificate separate from row sums; state carries phase.

    Edge factors may be K_a / b_h(a) for a common positive public scalar
    b supplied as scale per target, independent of latent variables.
    This is only an evaluation gauge, not an unknown-parameter posterior
    denominator. Set scale=ONE and use actual K for ungauged symbols.
    """
    def __init__(self,B,initial,kernel,reference_token,*,owner_certified=False,record_cost=None,prefix=False):
        if not owner_certified or type(reference_token)is not bytes or len(reference_token)!=32:raise ValueError("actual proper joint kernel, causal gauge and source/control certificate")
        self.B=B;self.D=B.D;self.L=B.D.L
        self.kernel=kernel;self.reference=reference_token
        self.record_cost=(lambda s:1)if record_cost is None else record_cost
        self.base_epoch=B.epoch;self.revision=self.D.revision
        self.serial=0;self.segment_count=0;self.pending=None;self.closed=False;self.view=None
        self.cells=0;self.frontier=()
        H={};held=0
        try:
            for s,r in initial:held+=self._put(H,s,_node(self.D,r))
            self.frontier=tuple(H.items());self.cells=held
            self.root=_sum(self.D,H.values())
            if not H:raise ValueError("actual nonempty initial latent state")
            self.mass=B.predict(self.root,reference=self.reference)
            if prefix:
                if self.mass[0]<=0:raise Refused("actual pending-prefix evidence unresolved")
            else:
                # Owner actual initial distribution integrates to one
                # (possibly reference-density birth representation), or
                # proper fixed-input conditioned shadow with known exact
                # parameter-independent normalizer. Integral is 1.
                if not self.mass[0]<=1<=self.mass[1]:raise ValueError("actual normalized initial state")
                self.mass=ONE
        except BaseException:
            self.L.release(held);self.closed=True;self.cells=0;self.frontier=();raise
    def _check(self):
        if self.closed or self.B.epoch!=self.base_epoch or self.D.revision!=self.revision:raise ValueError("actual immutable joint observer cut/base prior")
    def _put(self,H,s,r):
        D=self.D;L=self.L
        if r==D.zero:return 0
        if s in H:H[s]=D.add(H[s],r);return 0
        n=self.record_cost(s)
        if type(n)is not int or n<0:raise ValueError("actual state record extent")
        n+=2;L.take(n)
        try:H[s]=r
        except BaseException:L.release(n);raise
        return n
    def _mass(self,r):
        V=self.view
        if V is not None and self.D.scopes[r]<=V.rows:
            return V.B.predict(r,reference=self.reference)
        return self.B.predict(r,reference=self.reference)
    def _weights(self,symbol,context,retain):
        self._check();D=self.D;L=self.L;H={};held=0;z=D.zero
        try:
            for s,w in self.frontier:
                L.charge()
                for t,k in self.kernel(s,symbol,context):
                    L.charge();r=D.mul(w,_node(D,k))
                    if retain:held+=self._put(H,t,r)
                    else:z=D.add(z,r)
            if retain:z=_sum(D,H.values())
            return H,held,z
        except BaseException:L.release(held);raise
    def _score(self,r,scale):
        self._check();L=self.L;b=pair(scale,L)
        if not 0<b[0]<=b[1]<=1:raise ValueError("actual common positive target gauge")
        v=self._mass(r);rel=div(v,self.mass,L);p=mul(rel,b,L)
        p=p[0],min(F(1),p[1])
        if p[0]>p[1]:raise ArithmeticError("actual proper next symbol enclosure")
        return v,rel,p
    def target(self,symbol,context,scale=ONE):
        """Noncommitting proper conditional event interval.
        Kernel computes a fixed causal target slice; do not train/route
        on the target. Zero probability is allowed for prediction."""
        H,n,r=self._weights(symbol,context,False)
        return self._score(r,scale)[2]
    def law(self,alphabet,context,gauge=None):
        """All actual alphabet events including STOP. If any interval
        unresolved, return directed law enclosure (not midpoint pmf)."""
        A=tuple(alphabet)
        if not A or len(set(A))!=len(A):raise ValueError("complete actual event alphabet")
        z=[];lo=hi=F(0)
        for a in A:
            p=self.target(a,context,ONE if gauge is None else gauge(a));z.append((a,p))
            lo+=p[0];hi+=p[1];guard(self.L,lo,hi)
        if not lo<=1<=hi:raise ArithmeticError("actual complete joint emission law")
        return tuple(z)
    def stage(self,symbol,context,scale=ONE):
        """One speculative actual target transition; public old
        observer and adaptation must NOT be committed by kernel."""
        self._check()
        if self.pending is not None:raise ValueError("discard or commit actual outstanding trial")
        H,n,r=self._weights(symbol,context,True)
        try:
            v,k,p=self._score(r,scale)
            T=Trial(self,self.serial,tuple(H.items()),r,v,k,p,n);self.pending=T;return T
        except BaseException:self.L.release(n);raise
    def discard(self,T):
        if T is not self.pending:raise ValueError("actual outstanding trial")
        self.L.release(T.cells);self.pending=None
    def commit(self,T):
        self._check()
        if T is not self.pending or T.owner is not self or T.serial!=self.serial:raise ValueError("actual joint symbol trial")
        if T.probability[0]<=0 or T.evidence[0]<=0:raise Refused("actual observed event positive mass unresolved")
        self.L.release(self.cells);self.cells=T.cells
        self.frontier=T.frontier;self.root=T.root;self.mass=T.evidence
        self.pending=None;self.serial+=1
        return T.probability,T.relative
    def observe(self,symbol,context,scale=ONE):
        T=self.stage(symbol,context,scale)
        try:return self.commit(T)
        except BaseException:
            if self.pending is T:self.discard(T)
            raise
    def silent(self,kernel,context,*,owner_certified=False):
        """One actual finite PROPER internal operation (e.g. launch
        an output witness at a field cut), no observed symbol.
        Owner supplies complete row, including any certified first
        birth, not a potentially nonterminating epsilon recursion."""
        self._check();D=self.D;L=self.L
        if self.pending is not None or not owner_certified:raise ValueError("actual proper finite internal transition certificate")
        H={};held=0
        try:
            for s,w in self.frontier:
                L.charge()
                for t,k in kernel(s,context):
                    L.charge();held+=self._put(H,t,D.mul(w,_node(D,k)))
            z=_sum(D,H.values());v=_intersect(self._mass(z),self.mass);F0=tuple(H.items())
        except BaseException:L.release(held);raise
        L.release(self.cells);self.cells=held;self.root=z;self.mass=v;self.frontier=F0;self.serial+=1
    def prepare_view(self,rows):
        """Optional exact prior projection to offered future row scope.
        Persistent full base remains untouched for complete history
        commit, and new/unused root scopes automatically use direct base.
        Owner admits preprocessing by actual repeated future access cost."""
        self._check()
        if self.pending is not None:raise ValueError("actual cut")
        self.view=prior_view(self.B,rows)
        return self.view
    def forget_fresh(self,rows,*,never_read=False):
        """Exact local retirement before enclosing frame reset.
        Rows must be independent of pre-frame Bank (no earlier evidence);
        branch-specific conditional birth factors already in frontier
        are integrated jointly with all other factors. Never retire from
        source last-use alone; actual future kernel cannot refer to row."""
        self._check();D=self.D;L=self.L
        if self.pending is not None or not never_read:raise ValueError("actual semantic local row lifetime certificate")
        R=frozenset(rows);old=frozenset().union(*(c.rows for c in self.B.components))
        if old&R or any(type(r)is not int or not 0<=r<len(D.params)for r in R):raise ValueError("actual fresh local rows only; global projection at boundary")
        H={};held=0
        try:
            for s,r in self.frontier:
                K=D.scopes[r]-R
                if K!=D.scopes[r]:
                    P=project(D,r,K)
                    try:r=D.from_poly(P)
                    finally:P.close()
                held+=self._put(H,s,r)
            z=_sum(D,H.values());v=self._mass(z);v=_intersect(v,self.mass)
            F0=tuple(H.items())
        except BaseException:L.release(held);raise
        L.release(self.cells);self.cells=held;self.root=z;self.mass=v;self.frontier=F0;self.serial+=1
    def finish(self,*,owner_reset_certified=False):
        """Commit the FULL observed history factor to actual global
        posterior, ONLY at true hidden-state reset/projection point.
        Query STOP alone is not such a cut when answer shares witness.
        Return current segment-relative evidence (full frame only if
        no earlier common-factor commits) and complete exact Bank
        update, not a detached head. Earlier segment normalizers caller
        already has; never add them twice to per-symbol score."""
        self._check()
        if self.pending is not None or not owner_reset_certified:raise ValueError("actual no lost future hidden memory certificate")
        T=self.B.stage_relative(self.root,self.reference);v=_intersect(T.probability,self.mass)
        self.B.commit(T);self.close()
        return v,T.reports
    def close(self):
        if not self.closed:
            if self.pending is not None:self.L.release(self.pending.cells);self.pending=None
            self.L.release(self.cells);self.cells=0;self.frontier=();self.closed=True;self.view=None

@dataclass(frozen=True)
class PriorView:
    B:Bank
    rows:frozenset

def prior_view(B,rows):
    """Exact marginal prior on only offered local access rows.
    Scratch prefix evaluation can reuse this compressed prior;
    full persistent posterior still used when final observed factor
    committed. Do not treat marginal rows as independent of each other."""
    D=B.D;R=frozenset(rows)
    if any(type(r)is not int or not 0<=r<len(D.params)for r in R):raise ValueError("actual registered prior row scope")
    V=Bank(D);C0=[]
    for c in B.components:
        K=c.rows&R
        if not K:continue
        if K==c.rows:C0.append(c);continue
        p=project(D,c.root,K)
        try:r=D.from_poly(p)
        finally:p.close()
        if D.scopes[r]:
            z=_intersect(integral(D,r),c.mass)
            C0.append(Component(r,D.scopes[r],z))
    C0.sort(key=lambda c:min(c.rows));V.components=tuple(C0);V._check(V.components)
    return PriorView(V,R)

def retire_boundary(B,rows,*,never_read=False):
    """Exact global marginalization at a genuine frame/semantic reset.
    Retains FULL joint posterior of all remaining rows and operation
    parameters, integrating dead identities together with their factors.
    Actual future key/birth rules cannot reuse deleted semantic values.
    The dynamic row roster remains until separately compacted."""
    if not never_read:raise ValueError("actual future no-read/no-prior-parent certificate")
    D=B.D;R=frozenset(rows)
    if any(type(r)is not int or not 0<=r<len(D.params)for r in R):raise ValueError("actual registered retired rows")
    K=frozenset().union(*(c.rows for c in B.components))-R
    V=prior_view(B,K).B;B._check(V.components)
    B.components=V.components;B.epoch+=1
