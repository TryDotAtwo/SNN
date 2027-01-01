"""Exact all-use coupling quadratic for arbitrary causal DIRECT
operations on independent neutral observed role carriers.

Actual Walsh reward term χ_B=prod_{j in B} z_j. Aliased actual role
IDs cancel by parity. Given independent E z_j=μ_j, use orthogonal
centered basis ξ_S=prod_{j in S}(z_j−μ_j):
  χ_B=sum_{S⊆B} (prod_{j in B minus S} μ_j) ξ_S.
For reward i coefficients c_{i,S}, covariance pair sum is
  sum_S Var(ξ_S) sum_{j<i} c_j,S c_i,S.
Stream each support once, maintain aggregate coefficients A_S and
add cross products with new reward, no reward-pair enumeration and
no subtract of huge nearly equal endpoint boxes. Arbitrary finite
tied linear Walsh terms, actual variable arity and aliases.
Correlated internal latent state requires general marked circuit.
No raw/run.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from heapq import heappush,heappop
from persistent_cold_reward import box,add,sub,mul,ZERO,ONE,ceil,floor
from predictive_state_operations import Refused,ticks

def square(a):
    l,h=a
    return (F(0)if l<=0<=h else min(l*l,h*h),max(l*l,h*h))
def variance(m):
    a,b=square(m);return max(F(0),1-b),min(F(1),1-a)
def scale(a,v):return mul(a,(F(v),F(v)))
def parity_ids(A):
    S=set()
    for j in A:
        if type(j)is not int or j<0:raise ValueError('actual latent role ID')
        if j in S:S.remove(j)
        else:S.add(j)
    return tuple(sorted(S))

@dataclass(frozen=True)
class Term:
    support:tuple
    weights:tuple # (actual tied parameter key, exact rational coefficient)
    def __post_init__(self):
        A=parity_ids(self.support);D=defaultdict(F)
        for k,v in self.weights:D[k]+=F(v)
        object.__setattr__(self,'support',A);object.__setattr__(self,'weights',tuple((k,v)for k,v in D.items()if v))

@dataclass(frozen=True)
class Reward:
    target:int # actual chronological observed target ID, unique
    terms:tuple
    def __post_init__(self):
        T=tuple(self.terms)
        if type(self.target)is not int or self.target<0 or any(not isinstance(t,Term)or any(j>self.target for j in t.support)for t in T):raise ValueError('actual causal direct reward support')
        object.__setattr__(self,'terms',T)

def direct_remote(t,p,group):
    """Actual one-parent residual op θ=(a,b), r_t=z_t(a+b z_p).
    Parent identity supplied by decoded earlier provider, not fixed lag."""
    if type(p)is not int or not 0<=p<t:raise ValueError('actual earlier retrieved role')
    return Reward(t,(Term((t,),(((group,'a'),F(1)),)),
                     Term((t,p),(((group,'b'),F(1)),))))

class Panel:
    """One source-only aggregate pass. A[S] vector of actual tied
    coefficients for all earlier reward expansions. K sparse
    unordered parameter-pair coefficient ledger; D cold vector.
    last_use(v) actual last source reward whose term can reference
    role v, optional exact expiration. max_prior_arity caller-proven
    bound on every reward's distinct earlier latent support.
    """
    def __init__(self,means,W,*,records,last_use=None,max_prior_arity=None):
        if type(records)is not int or records<1 or max_prior_arity is not None and (type(max_prior_arity)is not int or max_prior_arity<0):raise ValueError('actual support resource')
        self.means=means;self.W=W;self.cap=records;self.last=last_use;self.arity=max_prior_arity
        self.A={};self.V={};self.expiry=[];self.ids={};self.keys=[];self.D={};self.K={};self.previous=-1;self.events=0;self.used=0
    def admit(self,extra=0):
        n=self.used+len(self.A)+len(self.V)+len(self.D)+len(self.K)+len(self.expiry)+len(self.keys)+extra
        if n>self.cap:raise Refused('actual centered support/parameter record cap')
        self.W.charge(0,n,'actual shared centered support payload')
    def m(self,j):
        a,b=box(self.means(j))
        if not -1<=a<=b<=1:raise ValueError('actual neutral directed role mean')
        return a,b
    def param(self,k):
        if k not in self.ids:self.ids[k]=len(self.keys);self.keys.append(k);self.admit()
        return self.ids[k]
    def expand(self,R):
        # Group exact alias-equivalent monomials BEFORE centered
        # expansion. Sparse per-use coefficient vector.
        T={}
        for q in R.terms:
            A=T.setdefault(q.support,defaultdict(F))
            for k,v in q.weights:A[self.param(k)]+=v
        D={};cache={}
        prior={j for B in T for j in B if j<R.target}
        if self.arity is not None and len(prior)>self.arity:raise ValueError('actual advertised prior support bound violated')
        for B,C in T.items():
            C={j:v for j,v in C.items()if v}
            if not C:continue
            A={():ONE}
            for j in B:
                if j not in cache:cache[j]=self.m(j)
                m=cache[j];v=variance(m);E={}
                # Exact algebraic zeros/forced roles simplify, no
                # arbitrary magnitude threshold. O(actual local expansion).
                for S,c in A.items():
                    z=mul(c,m)
                    if z!=ZERO:E[S]=z
                    if v[1]>0 and (self.arity is None or len(S)<self.arity):E[S+(j,)]=c
                A=E;self.admit(len(A)+sum(len(x)for x in D.values()));self.W.charge(len(A),kind='actual centered monomial expansion')
            for S,c in A.items():
                E=D.setdefault(S,{})
                for j,v in C.items():E[j]=add(E.get(j,ZERO),scale(c,v))
                self.W.charge(len(C),kind='actual local tied centered coefficients')
        return D,cache
    def update(self,R):
        if not isinstance(R,Reward)or R.target<=self.previous:raise ValueError('actual unique chronological reward IDs')
        self.previous=R.target;self.events+=1
        # Expire only actual source-proven last-use scopes strictly
        # before this target. Current same-S pair still included.
        while self.expiry and self.expiry[0][0]<R.target:
            t,S=heappop(self.expiry)
            if S in self.A:self.used-=len(self.A.pop(S));self.V.pop(S,None)
        D,cache=self.expand(R)
        C=D.pop((),{})
        for j,v in C.items():self.D[j]=add(self.D.get(j,ZERO),v)
        for S,B in D.items():
            B={j:v for j,v in B.items()if v!=ZERO}
            if not B:continue
            if S not in self.A:
                v=ONE
                for j in S:
                    if j not in cache:cache[j]=self.m(j)
                    v=mul(v,variance(cache[j]))
                if v[1]==0:continue
                # If this actual support cannot appear AFTER now,
                # single occurrence has no cross reward term.
                end=None if self.last is None else min(self.last(j)for j in S)
                if end is not None and end<R.target:raise ValueError('actual last-use contract')
                if end==R.target:continue
                self.A[S]=dict(B);self.V[S]=v;self.used+=len(B)
                if end is not None:heappush(self.expiry,(end,S))
                self.admit();continue
            A=self.A[S];v=self.V[S]
            # Cross pairs with earlier rewards only, exact shared
            # support orthogonality. Canonical unordered parameter
            # pair ledger; off-diagonal contributions summed once
            # for each actual ordered cross term.
            self.W.charge(len(A)*len(B),kind='actual centered shared interaction Gram')
            for j,a in A.items():
                for k,b in B.items():
                    q=(min(j,k),max(j,k));self.K[q]=add(self.K.get(q,ZERO),mul(v,mul(a,b)))
            for j,b in B.items():
                if j not in A:self.used+=1
                A[j]=add(A.get(j,ZERO),b)
            self.admit()
        return self
    def finish(self):
        return Quadratic(tuple(self.keys),dict(self.D),dict(self.K),self.events)

@dataclass(frozen=True)
class Quadratic:
    keys:tuple
    cold:object
    pair:object
    events:int
    def value(self,theta):
        V=tuple(F(theta.get(k,0))for k in self.keys);D=C=ZERO
        for i,a in self.cold.items():D=add(D,scale(a,V[i]))
        for (i,j),a in self.pair.items():C=add(C,scale(a,V[i]*V[j]))
        return D,C
    def gradient(self,theta):
        V=tuple(F(theta.get(k,0))for k in self.keys);D={k:self.cold.get(i,ZERO)for i,k in enumerate(self.keys)};G={k:ZERO for k in self.keys}
        for (i,j),a in self.pair.items():
            if i==j:G[self.keys[i]]=add(G[self.keys[i]],scale(a,2*V[i]))
            else:
                G[self.keys[i]]=add(G[self.keys[i]],scale(a,V[j]));G[self.keys[j]]=add(G[self.keys[j]],scale(a,V[i]))
        return D,G
    def matrix(self,side='mid'):
        """Numeric eigendirection proposal only; exact value() authority."""
        import numpy as np
        n=len(self.keys);A=np.zeros((n,n),dtype=np.float64)
        for (i,j),(l,h)in self.pair.items():
            z=(l+h)/2 if side=='mid'else l if side=='lower'else h
            A[i,j]+=float(z)/(1 if i==j else 2)
            if i!=j:A[j,i]+=float(z)/2
        return A

def two_parameter_direction(Q,keys,*,amplitude=F(1)):
    """Exact robust quadratic optimum on actual 2-coefficient l1
    diamond (one actual affine binary row family). Sign quadrants
    fixed; interval coefficient sign determines robust lower poly.
    Endpoints and algebraic stationary point, no integer sweep.
    This is a proposal for actual pair excess, not full likelihood.
    Strict deployed reserve/physical rational ticket cost separate.
    """
    x,y=keys;I={k:i for i,k in enumerate(Q.keys)}
    a=F(amplitude)
    if not 0<a<=1:raise ValueError('actual binary row contrast reserve')
    X=Y=Z=ZERO
    if x in I:X=Q.pair.get((I[x],I[x]),ZERO)
    if y in I:Y=Q.pair.get((I[y],I[y]),ZERO)
    if x in I and y in I:Z=Q.pair.get(tuple(sorted((I[x],I[y]))),ZERO)
    best=(F(0),{x:F(0),y:F(0)})
    for s,t in product((1,-1),repeat=2):
        z=Z[0]if s*t>0 else -Z[1]
        # q(u)=Xlo*u²+Ylo*(1-u)²+z*u*(1-u).
        A=X[0]+Y[0]-z;B=z-2*Y[0];E={F(0),F(1)}
        if A<0:E.add(max(F(0),min(F(1),-B/(2*A))))
        for u in E:
            p={x:a*s*u,y:a*t*(1-u)};d,c=Q.value(p)
            if c[0]>best[0]:best=(c[0],p)
    return best

