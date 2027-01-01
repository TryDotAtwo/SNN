"""Observable cone eviction: exact rank-only one-cut proper fallback.

Actual closed finite feature span V (contains constant1; rank r).
Feature columns φ_s=(1,...). K=cone of columns; its base P is the
reachable moment polytope. n−βm in K means all positive V readouts
n dominate βm. Closure of actual common future positive kernels/slices,
and copyless product-cone propagation, extend this to complete future
raw path likelihood (not necessarily every hidden-world distribution).

Choose any independent r feature columns as B. For all actual columns
λ=B^{-1}φ, κ=max λ_i≥1. Center c=(sum B_i)/r. Then c−βm in K for
every m∈P at β=1/(rκ), by nonnegative simplex residual coordinates.
A determinant-improving swap with λ_i>1 may refine κ. Finite because
strict determinant increase on finite basis sets; stop at κ=1 or
actual quality/resource request. At κ=1 guarantee β=1/r, sharp for
simplex. This is rank, affine dimension r−1; r=1 all moments equal.
No need global max-volume simplex or enumerate basis sets. For a
known actual moment state, local-only basis plus its λ(m) suffices
without ANY full all-column κ scan, giving an actual certificate.

Optional proper state replacement by a shared immutable type center;
does not alias independent physical draws. One-cut NLL debit −log2β,
not paid per future read. Actual physical state/cache/decoder and
all incremental/remainder cost must be owner measured/admitted.
No assertion of a real memory saving from this mathematical offer.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from bayesian_marked_forest import guard,pbytes
from predictive_state_operations import ticks
from typed_stochastic_blocks import Block

def f(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual exact feature/cost scalar")
def _vec(v,r,L):
    q=tuple(map(f,v))
    if len(q)!=r or q[0]!=1:raise ValueError("actual closed feature column including constant")
    guard(L,*q);L.charge(r);return q
def _dot(u,v,L):
    z=F(0)
    for a,b in zip(u,v):
        z+=a*b;guard(L,z);L.charge()
    return z
def _coords(I,x,L):return tuple(_dot(a,x,L)for a in I)
def _cells(v):return 2+sum(pbytes((abs(x),abs(x)))for x in v)
def _inverse(B,L,A):
    r=len(B);Q=[];cost=0
    def row(k,v):
        nonlocal cost
        guard(L,*v);a=_cells(v);d=a-(0 if k==len(Q)else _cells(Q[k]));A.add(max(0,d))
        if k==len(Q):Q.append(v)
        else:Q[k]=v
        if d<0:A.drop(-d)
        cost+=d
    for i in range(r):row(i,tuple(B[j][i]for j in range(r))+tuple(F(i==j)for j in range(r)))
    for i in range(r):
        j=next((j for j in range(i,r)if Q[j][i]),None);L.charge(r-i)
        if j is None:raise ValueError("actual independent feature columns required")
        Q[j],Q[i]=Q[i],Q[j];a=Q[i][i];L.charge(2*r);row(i,tuple(v/a for v in Q[i]))
        for j in range(r):
            if j==i:continue
            a=Q[j][i]
            if a:L.charge(2*r);row(j,tuple(v-a*w for v,w in zip(Q[j],Q[i])))
    I=tuple(v[r:]for v in Q);A.add(sum(_cells(v)for v in I));A.drop(cost);return I

@dataclass(frozen=True)
class Basis:
    ids:tuple
    columns:tuple
    inverse:tuple
    kappa:object # positive bound, None if local-only basis
    pivot:object # (actual state ID,column slot) if κ>1
    @property
    def rank(self):return len(self.ids)
    @property
    def beta(self):return None if self.kappa is None else 1/(self.rank*self.kappa)
    @property
    def center(self):return tuple(sum(x[i]for x in self.columns)/self.rank for i in range(self.rank))
    @property
    def rep(self):return tuple(sorted((i,F(1,self.rank))for i in self.ids))
    def cells(self):return 6+len(self.ids)+sum(map(_cells,self.columns))+sum(map(_cells,self.inverse))+(0 if self.kappa is None else pbytes((self.kappa,self.kappa)))

def _basis(column,size,rank,ids,L,A,local_only=False):
    I=tuple(ids)
    if len(I)!=rank or len(set(I))!=rank or any(type(i)is not int or not 0<=i<size for i in I):raise ValueError("actual independent basis IDs")
    B=[]
    for i in I:
        v=_vec(column(i),rank,L);A.add(_cells(v));B.append(v)
    B=tuple(B);J=_inverse(B,L,A)
    k=None if local_only else F(1);p=None
    for j in range(0 if local_only or rank==1 else size):
        x=_vec(column(j),rank,L);v=_coords(J,x,L)
        if sum(v)!=1:raise ArithmeticError("actual feature column affine coordinates")
        for i,a in enumerate(v):
            if a>k:k=a;p=(j,i)
    if rank==1:k=F(1) # owner certified every column has constant1
    R=Basis(I,B,J,k,p);A.add(6+len(I)+(0 if k is None else pbytes((k,k))));return R

def find_ids(column,size,rank,L):
    """Generic actual column fallback only; Plan supplies existing
    echelon pivots, avoiding this second rank scan."""
    E=[];B=[];A=Arena(L)
    try:
        for j in range(size):
            x=_vec(column(j),rank,L)
            for i,a in E:
                b=x[i]
                if b:L.charge(rank);x=tuple(v-b*w for v,w in zip(x,a));guard(L,*x)
            i=next((i for i,a in enumerate(x)if a),None)
            if i is None:continue
            a=x[i];v=tuple(b/a for b in x);guard(L,*v);A.add(2+_cells(v));E.append((i,v));B.append(j)
            if len(B)==rank:return tuple(B)
        raise ValueError("actual column rank below declared feature rank")
    finally:A.close()

class Centre:
    """Retains ONE verified complete-basis scan. Optional further
    determinant pivots have transactional incumbent preservation.
    Actual same ordered type domain/feature basis/future bank owner.
    """
    def __init__(self,column,size,rank,L,*,binding,basis_ids=None,target_beta=None,local_only=False,owner_certified=False):
        if owner_certified is not True or type(size)is not int or type(rank)is not int or not 1<=rank<=size or type(binding)is not bytes or not binding or not callable(column):raise ValueError("actual finite closed feature bank and type binding")
        target=None if target_beta is None else f(target_beta)
        if type(local_only)is not bool or local_only and target is not None or target is not None and not 0<target<=F(1,rank):raise ValueError("rank-only requested guarantee (larger actual m-specific possible)")
        self.L=L;self.binding=binding;self.size=size;self.rank=rank;self.closed=False;self.held=Arena(L);self.refinements=0;self.complete_pivots=False;self.B=None;self.type=None
        try:
            ids=find_ids(column,size,rank,L)if basis_ids is None else tuple(basis_ids)
            A=Arena(L)
            try:q=_basis(column,size,rank,ids,L,A,local_only);self.held.add(q.cells());self.B=q
            finally:A.close()
            self.complete_pivots=self.B.kappa==1
            if target is None:return
            # Always keep previous verified best, even if next
            # complete scan or candidate basis refuses.
            cur=self.B;C=Arena(L)
            try:
                C.add(cur.cells())
                while self.B.beta<target and cur.pivot is not None:
                    j,i=cur.pivot;ids=list(cur.ids);ids[i]=j;D=Arena(L)
                    try:
                        z=_basis(column,size,rank,tuple(ids),L,D)
                        if z.beta>self.B.beta:
                            H=Arena(L)
                            try:
                                H.add(z.cells());self.B=z;self.held.close();self.held=H;H=None
                            finally:
                                if H is not None:H.close()
                        C.close();C=D;D=None;cur=z;self.refinements+=1
                    finally:
                        if D is not None:D.close()
                self.complete_pivots=cur.pivot is None
            except (Refused,MemoryError):pass
            finally:C.close()
        except BaseException:self.close();raise
    @classmethod
    def from_plan(cls,P,t,*,target_beta=None,local_only=False,owner_certified=False):
        if owner_certified is not True or P.closed or type(t)is not int or not 0<=t<len(P.B):raise ValueError("actual complete owner bound typed Plan")
        S=P.B[t];rank=len(S.B);I=tuple(j for j,q,z in S.E)
        # Existing echelon pivot columns are independent: row-transformed
        # basis evaluated at pivots is triangular with unit diagonal.
        from causal_native_package import u
        C=cls(lambda j:tuple(v[j]for v in S.B),S.n,rank,P.L,binding=P.binding()+u(t),basis_ids=I,target_beta=target_beta,local_only=local_only,owner_certified=True)
        C.type=t;return C
    def close(self):
        if not self.closed:self.closed=True;self.held.close();self.B=None
    def offer(self,m,typ,bits,*,owner_certified=False):
        """One actual reachable belief's stronger certificate. Output
        same observable type; positive residual is independently checked."""
        if self.closed or owner_certified is not True or type(typ)is not int or typ<0 or self.type is not None and typ!=self.type or type(bits)is not int or bits<1:raise ValueError("actual same closed future state type")
        L=self.L;v=_vec(m,self.rank,L);B=self.B;r=self.rank;c=B.center;guard(L,*c);x=_coords(B.inverse,v,L)
        if sum(x)!=1 or B.kappa is not None and max(x)>B.kappa:raise ArithmeticError("actual reachable hull coordinate certificate")
        b=1/(r*max(x));guard(L,b)
        if not 0<b<=1:raise ArithmeticError("actual center dominance")
        if b==1:
            if c!=v:raise ArithmeticError("actual exact equal moment center")
            R=()
        else:
            w=tuple((F(1,r)-b*a)/(1-b)for a in x);guard(L,*w)
            if min(w)<0 or sum(w)!=1:raise ArithmeticError("actual positive residual witness")
            R=tuple(sorted((i,a)for i,a in zip(B.ids,w)if a))
            # Verify actual observable mixture equality exactly.
            z=tuple(b*v[j]+(1-b)*_dot(w,tuple(q[j]for q in B.columns),L)for j in range(r))
            if z!=c:raise ArithmeticError("actual center identity witness")
        return Eviction(Block(typ,(),B.rep),b,-ticks(b,bits)[0],bits,R)

@dataclass(frozen=True)
class Eviction:
    block:object # immutable shared default representative, not physical alias
    beta:F
    debit_upper_ticks:int
    scale_bits:int
    residual:tuple

def verify_dominance(column,size,m,n,beta,residual,L,*,owner_certified=False):
    """General exact positive feasibility witness, e.g. owner LP
    primal. No solver truth assumption; finite same-type cone.
    At β=1 normalized state must be exactly identical."""
    if owner_certified is not True:raise ValueError("actual same closed type and known reachable moments")
    b=f(beta);r=len(m);m=_vec(m,r,L);n=_vec(n,r,L);R=tuple((i,f(w))for i,w in residual)
    if not 0<b<=1:raise ValueError("actual positive observable dominance")
    if b==1:return m==n and not R
    if not R or len(set(i for i,w in R))!=len(R)or any(type(i)is not int or not 0<=i<size or w<=0 for i,w in R)or sum(w for i,w in R)!=1:return False
    v=[F(0)]*r
    for i,w in R:
        x=_vec(column(i),r,L)
        for j,a in enumerate(x):v[j]+=w*a;guard(L,v[j]);L.charge()
    return all(a==b*c+(1-b)*d for a,c,d in zip(n,m,v))

def select(retain_cost,evict_cost,caps,eviction,loss_allowance_ticks,*,scale_bits):
    """Robust physical selector over OWNER complete incremental
    resource intervals (same dimensions, all nonnegative exact costs;
    upper None = unresolved). No invented weights/amortization.
    Each offer includes preparation/cache/state/remaining execution,
    physical state bytes and full CP delta as applicable.
    Choose eviction only when quality admissible AND strictly dominates
    retained cost box, or retaining is proven unadmitted and eviction
    fully admitted. Otherwise keep certified retained route; unresolved
    is not exclusion. Owner handles actual memory mutation/proper state.
    """
    R=tuple(retain_cost);E=tuple(evict_cost);K=tuple(caps)
    if not len(R)==len(E)==len(K)or not R or type(loss_allowance_ticks)is not int or loss_allowance_ticks<0 or not isinstance(eviction,Eviction)or scale_bits!=eviction.scale_bits:raise ValueError("actual complete resource offer and same-scale loss allowance")
    def check(A):
        Q=[]
        for (a,b),c in zip(A,K):
            a=f(a);b=None if b is None else f(b);c=None if c is None else f(c)
            if a<0 or b is not None and b<a or c is not None and c<0:raise ValueError("actual directed resource interval")
            Q.append((a,b,c))
        return tuple(Q)
    R=check(R);E=check(E)
    def status(A):
        if any(c is not None and a>c for a,b,c in A):return "excluded"
        return "admitted" if all(c is None or b is not None and b<=c for a,b,c in A)else"unknown"
    a,b=status(R),status(E);quality=eviction.debit_upper_ticks<=loss_allowance_ticks
    dom=all(e[1]is not None and e[1]<=r[0]for r,e in zip(R,E))and any(e[1]<r[0]for r,e in zip(R,E))
    if quality and b=="admitted"and(dom or a=="excluded"):return "evict"
    if a=="admitted":return "retain"
    return "unresolved"
