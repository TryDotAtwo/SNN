"""Causal exact categorical memory. Full deterministic recurrence or
certified one-shot reservoir; independent replicas are irreversibly
consumed by reads. All raw writes retained only through chosen state."""
from fractions import Fraction as F
from math import prod,lcm,ceil
from random_relative_compile import compile,dot,mv
from random_relative_dyadic import uv,zint,qwire,Bridge,Entropy,scaled,rational_times,divide,cmp,Refused
def matrix(Q):
    d=Q.d;return tuple(tuple(r)+(Q.u[i],)for i,r in enumerate(Q.P))+(tuple(F(0)for _ in range(d))+(F(1),),)
def correction(Q,X,k,y):
    if not Q.n:return X
    V=[]
    for c,r in enumerate(X):
        z=r[1:]+(-dot(Q.p[:-1],r),);V.append(tuple(a+(b if c==y else 0)for a,b in zip(z,Q.E[k])))
    if any(x<0 for r in V for x in r):raise RuntimeError("actual nonnegative correction")
    return tuple(V)
class Exact:
    def __init__(self,K,entropy):
        self.K=K;self.E=entropy;self.t=0;self.X=tuple(tuple(F(0)for _ in K.P)for _ in range(K.v))
    def write(self,k,y):
        if not 0<=k<self.K.k or not 0<=y<self.K.v:raise ValueError("finite key/value")
        self.X=tuple(tuple(a+(self.K.U[k][i]if y==c else 0)for i,a in enumerate(mv(self.K.P,r)))for c,r in enumerate(self.X));self.t+=1
    def weights(self,q):return tuple(a+dot(self.K.R[q],r)for a,r in zip(self.K.prior[q],self.X))
    def law(self,q):
        C=self.weights(q);z=sum(C);return tuple(x/z for x in C)
    def read(self,q):return self.E.categorical(tuple(map(scaled,self.weights(q))))
    def wire(self):
        return b'RSE1'+uv(self.t)+b''.join(qwire(x)for r in self.X for x in r)
def geom(t,a,E):
    if not 0<=a<1 or t<1:raise ValueError("truncated geometric")
    while True:
        j=0
        while j<t:
            if not E.coin(scaled(a)):return j
            j+=1
def scalar_replace(t,lam,E):
    if lam==0:return True
    if lam==1:return E.integer(t)==0
    a=min(lam,1/lam);j=geom(t,a,E)
    return j==(0 if lam<1 else t-1)
def powers_coin(a,t,E):
    # A product of t exact Bernoulli probabilities with early failure.
    for _ in range(t):
        if not E.coin(scaled(a)):return False
    return True
def scalar_read(t,lam,u,c,R,E):
    if not t:return E.categorical(tuple(map(scaled,c)))
    if lam in (0,1):
        V=(scaled(u if lam==0 else u*t),)+tuple(map(scaled,c));j=E.categorical(V)
        return R if not j else j-1
    a=min(lam,1/lam);B=scaled(u/(1-a));V=(B,)+tuple(map(scaled,c))
    while True:
        j=E.categorical(V)
        if j==0:
            if not powers_coin(a,t,E):return R
        elif lam<1 or powers_coin(a,t-1,E):return j-1
class S:
    def __init__(self,K,Q,entropy,reads=1,instrument=False):
        if type(reads)!=int or reads<1 or len(Q)!=K.q:raise ValueError("declared independent read budget")
        self.K=K;self.Q=tuple(Q);self.E=entropy;self.t=0;self.B=tuple(Bridge(matrix(q),instrument)for q in Q);self.X=tuple(tuple(tuple(F(0)for _ in range(q.n))for _ in range(K.v))for q in Q)
        self.R=[tuple(tuple(None for _ in range(q.d))for q in Q)for _ in range(reads)]
    def write(self,k,y):
        if not 0<=k<self.K.k or not 0<=y<self.K.v:raise ValueError("finite key/value")
        t=self.t+1;V=[]
        # New state for each replica uses old reservoirs simultaneously.
        # Fresh iid entropy at every trial; no read from consumed state.
        U=[]
        for q,B in zip(self.Q,self.B):
            p=B.precision(t);U.append((p,None if q.d<=1 else B.upper(t,p)))
        for R in self.R:
            A=[]
            for q,B,old,(p,T) in zip(self.Q,self.B,R,U):
                Z=[]
                if q.d==1:
                    if not q.u[0]:raise RuntimeError("trimmed scalar write")
                    z=y if scalar_replace(t,q.P[0][0],self.E)else old[0]
                    if z is None:raise RuntimeError("scalar predecessor")
                    A.append((z,));continue
                for i in range(q.d):
                    if not T[i][q.d][0]:Z.append(None);continue
                    # Conditioned path first transition selects
                    # newest write (*) or old channel j. A.s. finite.
                    while True:
                        ok,j=B.trial(i,q.d,t,p,self.E)
                        if ok:break
                    z=y if j==q.d else old[j]
                    if z is None:raise RuntimeError("positive predecessor missing")
                    Z.append(z)
                A.append(tuple(Z))
            V.append(tuple(A))
        self.X=tuple(correction(q,x,k,y)for q,x in zip(self.Q,self.X));self.R=V;self.t=t
    def read(self,q):
        if not self.R:raise Refused("no fresh independent reservoir retained; exact replay/direct state required")
        if not 0<=q<self.K.q:raise ValueError("query")
        Q,B=self.Q[q],self.B[q];R=self.R[0][q];t=self.t
        c=tuple(a+(x[0]if x else 0)for a,x in zip(self.K.prior[q],self.X[q]))
        if Q.d<=1:
            y=self.E.categorical(tuple(map(scaled,c)))if not Q.d else scalar_read(t,Q.P[0][0],Q.r[0]*Q.u[0],c,R[0],self.E)
            self.R.pop(0);return y
        p=B.precision(t)if t else 1
        T=B.upper(t,p)if t else B.ident()
        W=tuple(rational_times(r,T[i][Q.d])for i,r in enumerate(Q.r))
        V=tuple(map(scaled,c))
        while True:
            j=self.E.categorical(W+V)
            if j>=Q.d:y=j-Q.d;break
            if B.accept(j,Q.d,t,p,self.E):
                y=R[j]
                if y is None:raise RuntimeError("live query reservoir missing")
                break
        # Destroy every channel/query of this replica; any revealed
        # value could constrain its other internally correlated states.
        self.R.pop(0);return y
    def cp(self):
        return b'RSC1'+uv(self.K.q)+b''.join(uv(len(Q.wire()))+Q.wire()for Q in self.Q)+b''.join(qwire(x)for p in self.K.prior for x in p)
    def wire(self):
        return b'RSS1'+uv(self.t)+uv(len(self.R))+b''.join(qwire(x)for A in self.X for r in A for x in r)+b''.join(uv(0 if x is None else x+1)for A in self.R for r in A for x in r)
    def report(self):
        return dict(writes=self.t,unused_replicas=len(self.R),state_wire_bytes=len(self.wire()),compiled_bytes=len(self.cp()),bridges=tuple(B.report()for B in self.B),entropy=self.E.report())
def direct_bound(K,H):
    # Named semantic lane and basic scratch coefficient width upper.
    D=lcm(*(x.denominator for G in(K.P,K.U)for r in G for x in r));A=max([D]+[sum(int(D*x)for x in r)+max(int(D*u[i])for u in K.U)for i,r in enumerate(K.P)])
    w=1+H*max(A.bit_length(),D.bit_length());R=lcm(*(x.denominator for G in(K.R,K.prior)for r in G for x in r))
    v=max([R]+[int(R*x)for G in(K.R,K.prior)for r in G for x in r]).bit_length()
    # Exact projective common denominator upper and per-lane Python
    # Fraction temporary products (coarse bound, named only).
    return dict(retained_coefficient_bits=w,semantic_state_bits=K.v*K.d*2*w+H.bit_length(),read_and_update_coefficient_proxy_bits=w+v+K.d.bit_length()+K.v.bit_length()+2,code_bytes=len(K.wire()))
def reservoir_bound(K,Q,H,reads):
    # Coarse named packed mathematical payload bound; constant-factor
    # exponent/mantissa/stack estimates derived from actual CP, horizon.
    S0=H.bit_length()+reads.bit_length()
    coeff=[];sp=0;queries=[]
    for q in Q:
        D=q.meta["delta_common_denominator"];c=F(q.meta["delta_coefficient_upper"]);m=q.meta["delta_degree"]
        a=ceil(2*D*H*c*max(1,H+q.n)**m);w=max(a.bit_length()+1,D.bit_length());S0+=K.v*q.n*2*w+reads*q.d*max(1,K.v.bit_length())
        # Rounding uses p+2 significand bits, exponent width from all
        # actual positive coefficients and fixed dimension/row sums.
        M=matrix(q);d=len(M);c0=max([1]+[abs(x.numerator).bit_length()+x.denominator.bit_length()for r in M for x in r if x])+d.bit_length()+2
        p=1+(4*max(1,H)-1).bit_length();e=(c0*(H+2)+p+4).bit_length()+2
        # Named constituents; no combined allocator/scratch cap
        # asserted. Matrix powers use four slots inside pair(), and
        # the packed path stack stores fixed endpoint indices.
        stack=(3*max(1,(d-1).bit_length())+1)*max(1,H.bit_length())
        matrix_entries=4*d*d
        pair_bits=matrix_entries*(p+2+e)
        # CDF prefix boundary count and maximum sparse blocks per
        # boundary are both at most candidate lane count, actual
        # mantissa product bit widths separate.
        lanes=max(d,q.d+K.v)
        local=dict(states=q.d,correction=q.n,coefficient_bits=w,precision=p,exponent_bits=e,packed_stack_bits=stack,pair_matrix_entries=matrix_entries,pair_matrix_named_bits=pair_bits,cdf_max_boundaries=lanes,cdf_max_blocks_per_boundary=lanes)
        sp=max(sp,pair_bits);queries.append(local)
    return dict(semantic_state_bits=S0,max_pair_matrix_named_bits=sp,scope="named per-query constants; other parked matrices, CDF integers and host allocation not combined into cap",queries=queries,compiled_bytes=sum(len(q.wire())for q in Q))
def vbits(M):return max([1]+[x.numerator.bit_length()+x.denominator.bit_length()for r in M for x in r])
def choose(K,H,reads,*,max_state_bits=None,force_full=False,compile_limits=None):
    """Conservative default exact recurrence. If its named bound fails
    explicit state budget, try certified randomized route for declared
    finite reads. Comparison is named memory, NOT time/RSS admission.
    Retained + scalar scratch proxies exposed separately."""
    if type(H)!=int or H<0 or type(reads)!=int or reads<1:raise ValueError("declared horizon/read budget")
    D=direct_bound(K,H)
    if max_state_bits is None or D["semantic_state_bits"]<=max_state_bits:return dict(route="direct",direct=D)
    if force_full:return dict(route=None,direct=D,reason="complete-law state bound exceeds contract")
    try:Q,C=compile(K,**({}if compile_limits is None else compile_limits))
    except Refused as e:return dict(route=None,direct=D,reason=str(e))
    if Q is None:return dict(route=None,direct=D,certificate=C,reason="bad key difference has asymptotic linear lower; no offered reservoir route")
    R=reservoir_bound(K,Q,H,reads)
    if R["semantic_state_bits"]>max_state_bits:return dict(route=None,direct=D,reservoir=R,certificate=C,reason="named reservoir state bound exceeds contract")
    return dict(route="reservoir",direct=D,reservoir=R,certificate=C,compiled=Q)
