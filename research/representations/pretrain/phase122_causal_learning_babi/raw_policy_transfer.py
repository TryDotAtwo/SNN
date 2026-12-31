"""Observable response transfer under actual raw action/query selection.
Sharp single-action propensity sensitivity, safe sequential path
bounds; no hidden role labels or fabricated confounding assumptions.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import prod
@dataclass(frozen=True)
class Box:
    lo:tuple;hi:tuple
    def __post_init__(self):
        L=tuple(map(F,self.lo));U=tuple(map(F,self.hi))
        if not L or len(L)!=len(U)or any(not 0<=l<=u<=1 for l,u in zip(L,U))or sum(L)>1 or sum(U)<1:raise ValueError("nonempty proper row box")
        object.__setattr__(self,'lo',L);object.__setattr__(self,'hi',U)
    def contains(self,q):
        q=tuple(map(F,q));return len(q)==len(self.lo)and sum(q)==1 and all(l<=x<=u for l,x,u in zip(self.lo,q,self.hi))
    def extreme(self,w,maximize=False):
        """Exact linear objective on box simplex: fill remaining
        proper mass in sorted actual reward order. Exchange proof."""
        w=tuple(map(F,w));n=len(self.lo)
        if len(w)!=n:raise ValueError("same actual outcome partition")
        q=list(self.lo);r=1-sum(q)
        for i in sorted(range(n),key=lambda i:((-w[i])if maximize else w[i],i)):
            a=min(r,self.hi[i]-q[i]);q[i]+=a;r-=a
            if not r:break
        if r or not self.contains(q):raise RuntimeError("proper extreme witness")
        return sum((a*b for a,b in zip(q,w)),F(0)),tuple(q)
    def coordinate(self,i):
        if not 0<=i<len(self.lo):raise ValueError("outcome")
        return max(self.lo[i],1-sum(self.hi)+self.hi[i]),min(self.hi[i],1-sum(self.lo)+self.lo[i])
    def margin(self,i,j):
        """Exact extremal tau_i−tau_j in O(n) rational operations."""
        if i==j:return F(0),F(0)
        if not 0<=i<len(self.lo)or not 0<=j<len(self.lo):raise ValueError("outcome")
        def lower(i,j):
            a=self.coordinate(i)[0];b=min(self.hi[j],1-a-sum(self.lo)+self.lo[i]+self.lo[j])
            return a-b
        return lower(i,j),-lower(j,i)
    def robust_map(self):
        strict=[];weak=[];n=len(self.lo)
        for i in range(n):
            A=tuple(self.margin(i,j)[0]for j in range(n)if i!=j)
            if all(a>=0 for a in A):weak.append(i)
            if all(a>0 for a in A):strict.append(i)
        return tuple(strict),tuple(weak)
    def singleton(self):
        R=tuple(self.coordinate(i)for i in range(len(self.lo)))
        return tuple(a for a,b in R)if all(a==b for a,b in R)else None

def one_action(m,lower=0,upper=1):
    """Population m_y=P(observed action a,raw response atom y | h).
    Latent propensity contract lo<=π(a|W,h)<=hi, fixed response
    kernel invariant under external action, no other assumptions.
    Sharp identified set for interventional raw response row."""
    m=tuple(map(F,m));l,u=F(lower),F(upper);p=sum(m)
    if not m or any(x<0 for x in m)or not 0<=l<=u<=1 or not l<=p<=u:raise ValueError("actual propensity/event mass contract")
    if not u:return Box((F(0),)*len(m),(F(1),)*len(m))
    return Box(tuple(x/u for x in m),tuple(min(F(1),x/l)if l else F(1)for x in m))
def one_action_witness(m,tau,lower=0,upper=1):
    """Actual latent world construction proving sharpness of row box.
    W is potential response atom, target response deterministic W.
    Returns (world mass, source action probability, response atom).
    Other action response laws can independently match observed
    complement conditional when only this action's constraint given."""
    m=tuple(map(F,m));tau=tuple(map(F,tau));B=one_action(m,lower,upper)
    if not B.contains(tau):raise ValueError("outside identified target row")
    R=tuple((q,m[i]/q,i)for i,q in enumerate(tau)if q)
    if sum(q for q,p,i in R)!=1 or any(not F(lower)<=p<=F(upper)for q,p,i in R):raise RuntimeError("sharp propensity witness")
    return R
def interval_mass_box(M,lower=0,upper=1):
    """Safe relaxation for simultaneous observable joint mass
    intervals; ignores their cross-coordinate dependence. Not sharp
    unless actual observation uncertainty is the rectangular contract."""
    l,u=F(lower),F(upper);M=tuple((F(a),F(b))for a,b in M)
    if not 0<=l<=u<=1 or any(not 0<=a<=b<=1 for a,b in M)or not M:raise ValueError("actual sensitivity intervals")
    if not u:
        if any(a for a,b in M):raise ValueError("impossible positive source event")
        return Box((F(0),)*len(M),(F(1),)*len(M))
    return Box(tuple(a/u for a,b in M),tuple(min(F(1),b/l)if l else F(1)for a,b in M))
def ratio(behavior,target):
    """Exact observable policy likelihood ratio under caller-certified
    sequential ignorability and invariant response/update law.
    Missing source support never silently treated as zero target."""
    A=tuple(map(F,behavior));B=tuple(map(F,target))
    if len(A)!=len(B)or any(not 0<=q<=1 for q in A+B):raise ValueError("actual causal path probabilities")
    if not prod(A):raise ValueError("source path support absent")
    return prod(B)/prod(A)
def path_bounds(source_mass,behavior_lower,behavior_upper,target_probs):
    """Safe target trajectory mass given actual observed-action
    source path mass, latent propensity envelopes along same path
    and externally selected target policy probabilities. Unlike
    one_action, joint trajectory boxes generally not sharp due
    shared hidden-state consistency across paths."""
    p=F(source_mass);L=tuple(map(F,behavior_lower));U=tuple(map(F,behavior_upper));R=tuple(map(F,target_probs))
    if not 0<=p<=1 or len(L)!=len(U)or len(L)!=len(R)or any(not 0<=l<=u<=1 for l,u in zip(L,U))or any(not 0<=x<=1 for x in R):raise ValueError("actual causal path bound")
    a,b,c=prod(L),prod(U),prod(R)
    if p>b:raise ValueError("source path mass beyond propensity envelope")
    if not c:return F(0),F(0)
    # Target action product times hidden-path response probability.
    lo=p*c/b if b else F(0)
    hi=min(c,p*c/a)if a else c
    return lo,hi
def path_box(rows):
    A=tuple(path_bounds(*x)for x in rows)
    return Box(tuple(l for l,h in A),tuple(h for l,h in A))

