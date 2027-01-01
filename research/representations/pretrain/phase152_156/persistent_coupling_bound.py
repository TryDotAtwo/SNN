"""General all-rate structural upper on persistent LATENT coupling
excess relative to SAME neutral public detached operation law.

Independent primitive random seeds generate the actual neutral causal
DAG (an extra seed even for deterministic gate is safe). Each reward
factor depends only on its ancestor seeds, including observed target
identity. Fractional hypergraph Hölder/Finner with exponents p_i:
  sum_{i: seed s in ancestor(i)} 1/p_i <= 1
  E prod_i F_i <= prod_i (E F_i**p_i)**(1/p_i),
where normalized positive emitted F_i has actual neutral mean1.
No pair enumeration, valid all higher-order dependence.

Actual descendant reward-use degrees upper computed by saturated
reverse path counts, then forward ancestor max. O(nodes+edges+scopes);
optional exact unique descendant sets only if named cap admits.
Convex endpoint moment chord optimized over directed actual mean box;
all-rate upper monotone to physical alpha cap. Range/Hoeffding bounds
safe fallback when exact large exponent arithmetic not admitted.
No corpus/run; same detached distinct from stronger hard/confidence.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from predictive_state_operations import Refused,ticks
from persistent_cold_reward import box,ceil
from collections import defaultdict

@dataclass(frozen=True)
class Geometry:
    exponents:tuple
    node_degree_upper:tuple
    ancestor_max:tuple
    exact_degree:bool
    nodes:int
    rewards:int

def geometry(parents,scopes,W,*,exact_records=None):
    """Actual chronological primitive seed graph. Each parent index
    < child; each reward scope actual latent variable IDs (target
    role + all actual argument dependencies). Empty scope constant.
    Caller certifies complete causal/alias graph for evaluated model
    or conservative union of every offered provider variant.
    """
    P=tuple(tuple(sorted(set(x)))for x in parents);S=tuple(tuple(sorted(set(x)))for x in scopes);N=len(P);R=len(S)
    if any(any(type(j)is not int or not 0<=j<i for j in a)for i,a in enumerate(P))or any(any(type(j)is not int or not 0<=j<N for j in a)for a in S):raise ValueError('actual causal seed incidence')
    d=[0]*N
    for a in S:
        for j in a:d[j]+=1
        W.charge(len(a)+1,N,'actual reward seed scope count')
    for i in range(N-1,-1,-1):
        # Path count overcounts duplicate ancestry; saturate at total
        # true reward count. No exponentially growing integer limbs.
        for j in P[i]:d[j]=min(R,d[j]+d[i])
        W.charge(len(P[i])+1,N,'actual saturated descendant degree upper')
    exact=False
    if exact_records is not None:
        # Optional exact descendant reward sets, no irreversible choice
        # if dense/fill; path bound already available.
        B=[set()for _ in P];used=0;refused=False
        for i,a in enumerate(S):
            if used+len(a)>exact_records:refused=True;break
            for j in a:B[j].add(i)
            used+=len(a);W.charge(len(a)+1,N+used,'actual exact seed reward postings')
        if not refused:
            for i in range(N-1,-1,-1):
                for j in P[i]:
                    if used+len(B[i])>exact_records:refused=True;break
                    k=len(B[j]);W.charge(len(B[i])+1,N+used,'actual exact descendant reward union')
                    B[j].update(B[i]);used+=len(B[j])-k
                if refused:break
        if not refused:d=[len(x)for x in B];exact=True
        del B
    a=[]
    for i,x in enumerate(P):
        a.append(max(d[i],max((a[j]for j in x),default=0)))
        W.charge(len(x)+1,2*N,'actual ancestor max reuse degree')
    q=tuple(max(1,max((a[j]for j in x),default=0))for x in S)
    # For any true ancestor seed s of reward i, p_i>=actual d_s.
    # Therefore its reciprocal load <= d_s/degree_upper_s <=1.
    return Geometry(q,tuple(d),tuple(a),exact,N,R)

@dataclass(frozen=True)
class Factor:
    """Actual counterfactual emitted g=P_emit(z|args)/pi_z range and
    actual neutral mean enclosure from same source. Range must cover
    every actual latent assignment (or all offered op/menu variants).
    alpha_max is actual physical positive reserve cap.
    """
    lo:F
    hi:F
    mean:tuple
    alpha_max:F
    def __post_init__(self):
        a,b=F(self.lo),F(self.hi);l,h=box(self.mean);q=F(self.alpha_max)
        if not 0<=a<=b or not a<=h or not l<=b or not 0<=q<1:raise ValueError('actual finite neutral factor bounds')
        object.__setattr__(self,'lo',a);object.__setattr__(self,'hi',b);object.__setattr__(self,'mean',(max(a,l),min(b,h)));object.__setattr__(self,'alpha_max',q)
    def normalized_max(self):
        a=self.alpha_max;m=self.mean[0]
        return (1-a+a*self.hi)/(1-a+a*m)

def power(x,p,L):
    """Actual bounded rational operations, no unadmitted enormous
    numerator/denominator exponent construction."""
    q=F(1);x=L.checked(x)
    while p:
        if p&1:q=L.mul(q,x)
        p//=2
        if p:x=L.mul(x,x)
    return q

def chord(F0,p,L):
    """Exact max over unknown actual neutral mean U in interval of
    endpoint extremal convex moment E F**p. For fixed U, chord on
    g∈[a,b]. Derivative sign wrt U linear decreasing: test endpoints
    and the single algebraic stationary root. Any exact limb refusal
    caller uses cheap safe upper instead."""
    a,b=F0.lo,F0.hi;l,h=F0.mean;q=F0.alpha_max
    if p==1 or not q or a==b or l==h and l in(a,b):return F(1)
    r=1-q;A=power(L.add(r,L.mul(q,a)),p,L);B=power(L.add(r,L.mul(q,b)),p,L)
    d=L.div(L.add(B,-A),b-a);c=L.add(A,-L.mul(d,a))
    if d<=0:return F(1)
    # E moment numerator c+dU, denominator (r+qU)^p.
    # Stationary U=(d*r-p*q*c)/((p-1)*q*d)
    u=L.div(L.add(L.mul(d,r),-L.mul(L.mul(p,q),c)),L.mul(L.mul(p-1,q),d))
    T={l,h,max(l,min(h,u))}
    def val(v):
        x=L.add(c,L.mul(d,v));y=power(L.add(r,L.mul(q,v)),p,L)
        return L.div(x,y)
    return max(F(1),*(val(v)for v in T))

def moment_upper(F0,p,bits,W,*,L=None):
    """Upper bits on (1/p)*ln E normalized F**p, valid ALL
    actual alpha<=alpha_max. For fixed U, centered scaling increases
    with alpha and convex moment nondecreasing from mean1.
    Cheap bound F<=b, EF=1 => E F^p<=b^(p-1).
    Hoeffding lemma using ln(1+beta X)<=beta X gives independent
    quadratic fallback p*beta²*range²/8 nats. Optional exact chord.
    """
    if type(p)is not int or p<1:raise ValueError('actual fractional matching exponent')
    if p==1 or not F0.alpha_max or F0.lo==F0.hi or F0.mean[0]==F0.mean[1]and F0.mean[0]in(F0.lo,F0.hi):return 0,'exact neutral factor'
    S=1<<bits;b=F0.normalized_max();u=ceil(F(p-1,p)*ticks(b,bits)[1]);a=F0.alpha_max
    beta=a/(1-a+a*F0.mean[0]);v=ceil(F(3,16)*p*beta*beta*(F0.hi-F0.lo)**2*S)
    z=min(u,v);route='range/Hoeffding'
    W.charge(1,kind='actual all-rate coupling moment bound')
    if L is not None:
        try:
            k=chord(F0,p,L);v=ceil(F(ticks(k,bits)[1],p))
            if v<=z:z=v;route='exact convex moment chord'
        except (Refused,MemoryError,RecursionError):
            # Optional arithmetic refinement only. External work
            # refusal can preserve already safe range/Hoeffding.
            pass
    return z,route

def upper(G,F0,bits,W,*,L=None,components=None,relative_fee_bytes=0):
    """True all-rate predictive and paid coupling upper vs SAME
    detached law for declared actual source graph and factor boxes.
    components optional actual independent complete reward partition
    (proved by disjoint neutral ancestor seeds). Simpler per-component
    max omission bound also safe, takes strongest available.
    All unseen graph/operation supports unresolved.
    """
    F0=tuple(F0)
    if len(F0)!=G.rewards or len(G.exponents)!=G.rewards or type(relative_fee_bytes)is not int:raise ValueError('actual complete source reward geometry')
    z=0;routes=defaultdict(int);b=[]
    for x,p in zip(F0,G.exponents):
        q,r=moment_upper(x,p,bits,W,L=L);z+=q;routes[r]+=1
        b.append(ticks(x.normalized_max(),bits)[1])
    # At least any one normalized factor has expectation1; no
    # independence needed to omit its max price globally.
    omission=sum(b)-max(b,default=0)
    if components is not None:
        A=tuple(tuple(x)for x in components)
        if sorted(i for x in A for i in x)!=list(range(len(F0)))or any(not x for x in A):raise ValueError('actual complete independent reward component cover')
        omission=sum(sum(b[i]for i in x)-max(b[i]for i in x)for x in A)
    z=min(z,omission)
    return dict(raw_upper=z,paid_upper=z-8*relative_fee_bytes*(1<<bits),routes=dict(routes),
                unique_degrees=G.exact_degree,max_exponent=max(G.exponents,default=1),rewards=G.rewards,
                scope='fixed/conservative actual neutral source graph and advertised factor boxes; all rates to physical caps; same detached comparison')

