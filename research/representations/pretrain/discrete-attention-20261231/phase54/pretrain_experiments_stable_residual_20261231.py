"""Positive multiplicative latent residual on an arbitrary causal base.
Neutral path and implicit past/current residual cross-moment.
Source-only reference: exact probability and rational certificates.
"""
from fractions import Fraction as F
from math import gcd,lcm
from collections import Counter,defaultdict
from stateful_renewal_inverse import primitive,packvec,readvec
from unpaired_context import uv,unuv,atom,readatom

def _proper(a,K):
    a=tuple(F(x)for x in a)
    if len(a)!=K or min(a)<0 or sum(a)!=1:raise ValueError("proper row")
    return a

class Trace:
    """Base state IDs BEFORE target byte, doc reset. Base rows exact
    positive normalized. Caller supplies causal base provider; trace
    does not learn or consult target for its current base state."""
    def __init__(self,base,docs):
        self.base=tuple(tuple(F(x)for x in a)for a in base);self.A=len(self.base[0]);A=self.A
        if not A or any(len(a)!=A or min(a)<=0 or sum(a)!=1 for a in self.base):raise ValueError("positive base")
        self.docs=tuple((tuple(b),tuple(y))for b,y in docs)
        if any(len(b)!=len(y)or any(not 0<=z<len(self.base)for z in b)or any(not 0<=x<A for x in y)for b,y in self.docs):raise ValueError("causal trace")
        self.N=sum(len(y)for b,y in self.docs)

class Moment:
    """C_gamma past onehot exponential trace x current base residual.
    Both orientations O(N+S*A), no dense time-by-alphabet table."""
    def __init__(self,T,gamma,*,floating=False):
        self.T=T;self.g=float(gamma)if floating else F(gamma);self.float=floating
        self.B=tuple(tuple(float(x)for x in a)for a in T.base)if floating else T.base
        if not 0<=self.g<1:raise ValueError("retention")
    def apply(self,v):
        T=self.T;z=0.0 if self.float else F(0);A=T.A
        ev=tuple(sum(x*y for x,y in zip(a,v))for a in self.B);out=[z]*A
        for b,y in T.docs:
            q=z
            for t in range(len(y)-1,-1,-1):
                out[y[t]]+=q
                q=v[y[t]]-ev[b[t]]+self.g*q
        return tuple(out)
    def adjoint(self,u):
        T=self.T;z=0.0 if self.float else F(0);A=T.A
        out=[z]*A;W=[z]*len(self.B)
        for b,y in T.docs:
            q=z
            for s,x in zip(b,y):
                out[x]+=q;W[s]+=q
                q=u[x]+self.g*q
        for w,a in zip(W,self.B):
            if w:
                for j,x in enumerate(a):out[j]-=w*x
        return tuple(out)

def _row_cp(v):
    """Positive primitive ticket vector, choose actual shortest of
    full varuint or default/sparse override, canonical ties."""
    v=tuple(v);A=len(v)
    if not A or any(type(x)!=int or x<=0 for x in v)or gcd(*v)!=1:raise ValueError("positive primitive tilt")
    out=b'\x00'+b''.join(uv(x)for x in v)
    for d in set(v):
        o=[(i,x)for i,x in enumerate(v)if x!=d]
        q=b'\x01'+uv(d)+uv(len(o))+b''.join(uv(i)+uv(x)for i,x in o)
        if(len(q),q)<(len(out),out):out=q
    return out

def _readrow(cp,i,A):
    start=i
    if i>=len(cp):raise ValueError("row tag")
    t=cp[i];i+=1
    if t==0:
        a=[]
        for _ in range(A):x,i=unuv(cp,i);a.append(x)
    elif t==1:
        d,i=unuv(cp,i);N,i=unuv(cp,i);a=[d]*A;last=-1
        if N>A:raise ValueError("overrides")
        for _ in range(N):
            j,i=unuv(cp,i);x,i=unuv(cp,i)
            if not last<j<A or x==d:raise ValueError("override")
            a[j]=x;last=j
    else:raise ValueError("row tag")
    if _row_cp(a)!=cp[start:i]:raise ValueError("noncanonical tilt")
    return tuple(a),i

def _lookup_cp(v):
    """Nonnegative integer index row, actual dense vs default sparse."""
    v=tuple(v)
    if not v or min(v)<0:raise ValueError("lookup")
    out=b'\x00'+b''.join(uv(x)for x in v)
    for d in set(v):
        o=[(i,x)for i,x in enumerate(v)if x!=d]
        q=b'\x01'+uv(d)+uv(len(o))+b''.join(uv(i)+uv(x)for i,x in o)
        if(len(q),q)<(len(out),out):out=q
    return out

def _readlookup(cp,i,N):
    start=i;t=cp[i];i+=1
    if t==0:
        a=[]
        for _ in range(N):x,i=unuv(cp,i);a.append(x)
    elif t==1:
        d,i=unuv(cp,i);k,i=unuv(cp,i);a=[d]*N;last=-1
        if k>N:raise ValueError("lookup count")
        for _ in range(k):
            j,i=unuv(cp,i);x,i=unuv(cp,i)
            if not last<j<N or x==d:raise ValueError("lookup index")
            a[j]=x;last=j
    else:raise ValueError("lookup tag")
    if _lookup_cp(a)!=cp[start:i]:raise ValueError("noncanonical lookup")
    return tuple(a),i

class Residual:
    """K positive latent states. Emissions B*g/Z; transition
    (1-gamma) input-specific reset + gamma deterministic operation.
    Deterministic operation can be arbitrary total finite map, learned
    dictionary sharing, identity used only in spectral birth proposal.
    """
    def __init__(self,tilt,gamma,initial,reset,ops):
        self.K=len(tilt);self.A=len(tilt[0]);K=self.K;A=self.A
        self.tilt=tuple(tuple(r)for r in tilt);self.gamma=F(gamma)
        self.initial=_proper(initial,K);self.reset=tuple(_proper(a,K)for a in reset);self.ops=tuple(tuple(a)for a in ops)
        if not 1<=A<=256 or not K or not 0<=self.gamma<=1 or len(self.reset)!=A or len(self.ops)!=A or any(len(r)!=A or any(type(x)!=int or x<=0 for x in r)or gcd(*r)!=1 for r in self.tilt)or any(len(f)!=K or any(type(x)!=int or not 0<=x<K for x in f)for f in self.ops):raise ValueError("latent model")
        # Sparse normalization per tilt row, base row exact expectation.
        self.dev=[]
        for a in self.tilt:
            d=min(set(a),key=lambda d:(sum(x!=d for x in a),d));self.dev.append((d,tuple((i,x-d)for i,x in enumerate(a)if x!=d)))
        self.cache={}
    def normalizer(self,b):
        b=tuple(b)
        if b not in self.cache:
            self.cache[b]=tuple(F(d)+sum(q*b[x]for x,q in v)for d,v in self.dev)
        return self.cache[b]
    def ratio(self,b,x):
        return tuple(F(a[x],1)/q for a,q in zip(self.tilt,self.normalizer(b)))
    def next(self,b,p):
        b=tuple(b);p=_proper(p,self.K);Z=self.normalizer(b)
        out=tuple(b[x]*sum(p[z]*self.tilt[z][x]/Z[z]for z in range(self.K))for x in range(self.A));assert sum(out)==1
        return out
    def transition(self,p,x):
        p=_proper(p,self.K);g=self.gamma;q=[(1-g)*a for a in self.reset[x]]
        for z,a in enumerate(p):q[self.ops[x][z]]+=g*a
        assert sum(q)==1;return tuple(q)
    def step(self,b,p,x):
        r=self.ratio(b,x);q=sum(a*v for a,v in zip(p,r))
        h=tuple(a*v/q for a,v in zip(p,r))
        return q,self.transition(h,x)
    def score(self,T):
        q=F(1)
        for b,y in T.docs:
            p=self.initial
            for s,x in zip(b,y):
                a,p=self.step(T.base[s],p,x);q*=a
        return q
    def neutral(self):
        return Residual(tuple((1,)*self.A for _ in range(self.K)),self.gamma,self.initial,self.reset,self.ops)

def pack(M):
    K,A=M.K,M.A;g=M.gamma
    keys=[]
    for a,f in zip(M.reset,M.ops):
        keys.append(atom(packvec(primitive(a)))+atom(_lookup_cp(f)))
    D=tuple(sorted(set(keys)));ids={v:i for i,v in enumerate(D)};r=tuple(ids[x]for x in keys)
    return b'RLS1'+uv(K)+uv(A)+uv(g.numerator)+uv(g.denominator)+atom(packvec(primitive(M.initial)))+uv(len(D))+b''.join(atom(x)for x in D)+atom(_lookup_cp(r))+b''.join(atom(_row_cp(a))for a in M.tilt)

def unpack(cp):
    if cp[:4]!=b'RLS1':raise ValueError("residual tag")
    K,i=unuv(cp,4);A,i=unuv(cp,i);g,i=unuv(cp,i);d,i=unuv(cp,i)
    if not 0<K<=len(cp)or not 0<A<=256 or not d or g>d:raise ValueError("dimensions")
    raw,i=readatom(cp,i);p,j=readvec(raw,0,K)
    if j!=len(raw):raise ValueError("initial")
    D,i=unuv(cp,i);rows=[];maps=[]
    if not 0<D<=A:raise ValueError("dictionary")
    for _ in range(D):
        raw,i=readatom(cp,i);a,j=readatom(raw,0);b,j=readatom(raw,j)
        if j!=len(raw):raise ValueError("operation record")
        r,k=readvec(a,0,K);f,l=_readlookup(b,0,K)
        if k!=len(a)or l!=len(b):raise ValueError("operation fields")
        rows.append(r);maps.append(f)
    raw,i=readatom(cp,i);r,j=_readlookup(raw,0,A)
    if j!=len(raw)or max(r)>=D:raise ValueError("lookup")
    t=[]
    for _ in range(K):
        raw,i=readatom(cp,i);a,j=_readrow(raw,0,A)
        if j!=len(raw):raise ValueError("tilt")
        t.append(a)
    M=Residual(t,F(g,d),p,tuple(rows[x]for x in r),tuple(maps[x]for x in r))
    if i!=len(cp)or pack(M)!=cp:raise ValueError("canonical")
    return M

def TV(a,b):return sum(abs(x-y)for x,y in zip(a,b))/2

def round_p(p,D):
    if type(D)!=int or D<1:raise ValueError("posterior ticket total")
    p=tuple(p);v=[x*D for x in p];q=[x.numerator//x.denominator for x in v]
    rem=D-sum(q)
    for i in sorted(range(len(p)),key=lambda i:(-(v[i]-q[i]),i))[:rem]:q[i]+=1
    z=tuple(F(x,D)for x in q);return z,TV(z,p)

def bounded_step(M,b,p,e,x,D,error_bits=None):
    """Rounded posterior with exact TV and likelihood-ratio interval.
    No exact shadow. Caller may refine/replay exact on ambiguity."""
    r=M.ratio(b,x);lo,hi=min(r),max(r);a=sum(q*y for q,y in zip(p,r));dr=(hi-lo)*e
    l=max(lo,a-dr);u=min(hi,a+dr)
    z,q=M.step(b,p,x);p2,rnd=round_p(q,D)
    e2=min(F(1),M.gamma*(hi/lo)*e+rnd)
    if error_bits is not None:
        if type(error_bits)!=int or error_bits<0:raise ValueError("error bits")
        E=1<<error_bits;v=e2*E;e2=F(-((-v.numerator)//v.denominator),E)
    return (l,u),p2,e2

def bounded_score(M,T,D):
    lo=hi=F(1);maxe=F(0);maxstate=0
    for b,y in T.docs:
        p,e=round_p(M.initial,D)
        for s,x in zip(b,y):
            (l,u),p,e=bounded_step(M,T.base[s],p,e,x,D);lo*=l;hi*=u
            maxe=max(maxe,e);maxstate=max(maxstate,max(a.denominator.bit_length()for a in p))
    return {"lower":lo,"upper":hi,"max_error":maxe,"max_state_denominator_bits":maxstate}

def neutral_weights(M,T):
    """Exact pre-byte latent marginals under neutral emissions, grouped
    by causal base row and actual target. No target-dependent current key."""
    W=defaultdict(F);U=defaultdict(F)
    for b,y in T.docs:
        p=M.initial
        for s,x in zip(b,y):
            for z,a in enumerate(p):
                if a:W[z,s,x]+=a;U[z,s]+=a
            p=M.transition(p,x)
    return W,U

def jensen_rational(M,T,default):
    """Rigorous paid lower from log(1+v/d) Taylor lower and logZ<=mean.
    default[z] is positive integer neutral tilt reference gauge; must
    satisfy max |a/d-1|<1. All operations rational except final display.
    """
    default=tuple(F(d)for d in default)
    if len(default)!=M.K or any(d<=0 for d in default):raise ValueError("tilt gauge")
    W,U=neutral_weights(M,T);G=F(0);Q=F(0);r=F(0)
    v=tuple(tuple(F(a)/d-1 for a in t)for t,d in zip(M.tilt,default))
    r=max(abs(x)for a in v for x in a)
    if r>=1:return {"status":"no_quadratic_certificate"}
    for (z,b,x),w in W.items():
        a=v[z][x];G+=w*a;Q+=w*a*a
    for (z,b),w in U.items():G-=w*sum(a*x for a,x in zip(v[z],T.base[b]))
    L=G-Q/(2*(1-r)**2)
    # ln2<7/10: 2*(1/3+ (1/3)^3/3)+tail bound <.7.
    # Conservative rational actual wire fee, no floating acceptance.
    fee=F(7,10)*(8*len(pack(M)))
    return {"status":"certified_paid"if L>fee else"not_certified","gradient":G,"quadratic":Q,"radius":r,"lower_nat":L,"wire_bytes":len(pack(M)),"fee_upper_nat":fee}

def trace_birth_gradient(T,u,v,gamma):
    """Two-state neutral embedding k_x=(1+u_x)/2 (|u|<=1),
    initial1/2, identity retention. Opposite tilt directions +/-v.
    Exact first derivative expressed by implicit residual moment."""
    if any(abs(x)>1 for x in u):raise ValueError("embedding range")
    gamma=F(gamma);C=Moment(T,gamma).apply(v)
    return (1-gamma)*sum(x*y for x,y in zip(u,C))

def neutral_gradient(M,T,dir):
    W,U=neutral_weights(M,T);g=sum(w*dir[z][x]for(z,b,x),w in W.items())
    g-=sum(w*sum(x*y for x,y in zip(dir[z],T.base[b]))for(z,b),w in U.items())
    return g

def dyadic_round(q,bits,up):
    """Positive rational -> normalized bits-bit dyadic (m,e); exact
    directed, exponent kept separately; no full growing score fraction."""
    q=F(q)
    if q<=0 or type(bits)!=int or bits<2:raise ValueError("positive dyadic")
    a,b=q.numerator,q.denominator;k=a.bit_length()-b.bit_length()
    if k>=0:
        if a<b<<k:k-=1
    elif a<<(-k)<b:k-=1
    e=k-bits+1
    z=F(a,b<<e)if e>=0 else F(a<<(-e),b)
    m=(-((-z.numerator)//z.denominator))if up else(z.numerator//z.denominator)
    if m==1<<bits:m>>=1;e+=1
    assert m.bit_length()==bits
    return m,e

def dyadic_mul(z,q,bits,up):
    a,e=z;m,b=dyadic_round(F(a)*q,bits,up);return m,e+b

def dyadic_cmp(a,b):
    """Exact order of positive dyadic pair, no enormous shift."""
    x,e=a;y,f=b;u=x.bit_length()+e;v=y.bit_length()+f
    if u!=v:return 1 if u>v else -1
    # Equal top exponent means shift gap bounded by mantissa widths.
    if e>=f:x<<=e-f
    else:y<<=f-e
    return (x>y)-(x<y)

def bounded_dyadic_score(M,T,D,score_bits,error_bits):
    z=dyadic_round(1,score_bits,False);lo=hi=z;maxe=F(0)
    for b,y in T.docs:
        p,e=round_p(M.initial,D)
        E=1<<error_bits;v=e*E;e=F(-((-v.numerator)//v.denominator),E)
        for s,x in zip(b,y):
            (l,u),p,e=bounded_step(M,T.base[s],p,e,x,D,error_bits)
            lo=dyadic_mul(lo,l,score_bits,False);hi=dyadic_mul(hi,u,score_bits,True)
            maxe=max(maxe,e)
    return {"lower":lo,"upper":hi,"max_error":maxe,"posterior_total":D,"score_bits":score_bits,"error_bits":error_bits}

def paid_decision(M,T,D,score_bits,error_bits,*,extra_wire=None,exact_fallback=False):
    z=bounded_dyadic_score(M,T,D,score_bits,error_bits)
    n=len(pack(M))if extra_wire is None else extra_wire
    if type(n)!=int or n<0:raise ValueError("wire")
    threshold=(1,8*n)
    if dyadic_cmp(z["lower"],threshold)>0:return z|{"status":"certified_paid"}
    if dyadic_cmp(z["upper"],threshold)<=0:return z|{"status":"certified_not_paid"}
    if exact_fallback:
        q=M.score(T)
        # Exact direct fallback deliberately charged separately.
        s=(q>1<<(8*n))
        return z|{"status":"exact_paid"if s else"exact_not_paid"}
    return z|{"status":"unresolved"}

def uniform_contractivity(M,T):
    R=max(max(M.ratio(b,x))/min(M.ratio(b,x))for b in T.base for x in range(T.A))
    return {"ratio":R,"kappa":M.gamma*R}

def binary_model(u,v,gamma,default,delta=1):
    """Two-state spectral birth offer, arbitrary raw alphabet. Both
    signs and ternary tilt may be learned; actual canonical integer wire."""
    u=tuple(u);v=tuple(v);A=len(u)
    if len(v)!=A or any(x not in(-1,1)for x in u)or any(x not in(-1,0,1)for x in v)or type(default)!=int or type(delta)!=int or not 0<delta<default:raise ValueError("binary proposal")
    rows=[tuple(default+s*delta*x for x in v)for s in(-1,1)];g=tuple(gcd(*a)for a in rows);rows=tuple(tuple(x//d for x in a)for a,d in zip(rows,g))
    reset=tuple((F(1),F(0))if x<0 else(F(0),F(1))for x in u);ops=((0,1),)*A
    M=Residual(rows,gamma,(F(1,2),F(1,2)),reset,ops)
    return M,tuple(F(default,d)for d in g)

def fixed_binary_gradient(T,u,v,gamma,D):
    """Constant-width neutral trace m in [-1,1], exact rational
    grouped gradient and conservative TV/absolute error without long
    rational latent state. Does not certify spectral proposal ranking."""
    gamma=F(gamma)
    if not 0<=gamma<1 or type(D)!=int or D<1:raise ValueError("neutral resource")
    if len(u)!=T.A or len(v)!=T.A or any(x not in(-1,1)for x in u)or any(x not in(-1,0,1)for x in v):raise ValueError("binary tilt")
    W=[0]*len(T.base);obs=Q=0
    a,b=gamma.numerator,gamma.denominator
    for st,y in T.docs:
        m=0
        for s,x in zip(st,y):
            obs+=m*v[x];W[s]+=m;Q+=v[x]*v[x]
            # nearest integer with deterministic floor tie, exact
            num=a*m+(b-a)*D*u[x]
            m=(2*num+b)//(2*b)
            assert -D<=m<=D
    G=(F(obs)-sum(w*sum(x*y for x,y in zip(a,v))for a,w in zip(T.base,W)))/D
    er=F(T.N*(max(v)-min(v)),2*D)/(1-gamma)
    return {"center":G,"error":er,"lower":G-er,"upper":G+er,"quadratic":Q,"state_ticket_total":D}

def binary_paid_certificate(T,u,v,gamma,default,delta,D):
    M,gauge=binary_model(u,v,gamma,default,delta)
    a=F(delta,default);z=fixed_binary_gradient(T,u,v,gamma,D);r=a*max(abs(x)for x in v)
    L=a*z["lower"]-a*a*z["quadratic"]/(2*(1-r)**2)
    fee=F(7,10)*8*len(pack(M))
    return z|{"status":"certified_paid"if L>fee else"not_certified","lower_nat":L,"fee_upper_nat":fee,"wire_bytes":len(pack(M)),"model":M}

def full_moment_float(T,gamma):
    """Proposal dense matrix O(N*A+S*A), O(A²+S*A) float storage.
    Reverse vector trace adds only one input-symbol row per byte.
    Choose this over matrix-free power when small raw alphabet admits it."""
    import numpy as np
    B=np.asarray(T.base,dtype=np.float64);A=T.A;C=np.zeros((A,A),dtype=np.float64);g=float(gamma)
    for b,y in T.docs:
        q=np.zeros(A,dtype=np.float64)
        for s,x in zip(reversed(b),reversed(y)):
            C[x]+=q;q*=g;q-=B[s];q[x]+=1.
    return C

def stable_default(gamma):
    """Minimal integer default for one unit signed tilt with global
    contraction at most (1+gamma)/2, i.e. at most 1 extra rounding bit
    versus neutral steady-state error amplification. For gamma0 d>=2."""
    gamma=F(gamma)
    if not 0<=gamma<1:raise ValueError("retention")
    def good(d):return gamma*(d+1)**2<=(1+gamma)/2*(d-1)**2
    lo=1;hi=2
    while not good(hi):hi*=2
    while hi-lo>1:
        m=(hi+lo)//2
        if good(m):hi=m
        else:lo=m
    return hi

def precision_plan(M,T,log_width):
    """Sufficient bounded state/score precision from actual model table
    and requested log-width margin. No universal resource optimum."""
    tau=F(log_width)
    if tau<=0:raise ValueError("positive requested width")
    z=uniform_contractivity(M,T);R=z["ratio"];k=z["kappa"]
    if not T.N:return z|{"status":"empty_trace"}
    # Half interval width assigned posterior, half product rounding.
    # This is an explicit sufficient allocation, not optimum.
    if R==1:
        D=1;eb=0;state="state_independent_output"
    elif k>=1:return z|{"status":"no_uniform_contraction_certificate"}
    else:
        target=tau/(4*T.N*(R-1));budget=(1-k)*target
        D=1
        while F(M.K,2*D)>budget/2:D*=2
        eb=0
        while F(1,1<<eb)>budget/2:eb+=1
        state="contractive"
    p=2
    while True:
        u=F(1,1<<(p-1))
        if 2*T.N*u/(1-u)<=tau/2:break
        p+=1
    return z|{"status":state,"posterior_total":D,"error_bits":eb,"score_bits":p,"requested_log_width":tau}

def proposal_default(G,Q,dmin):
    """Measured-relaxed unpriced Jensen optimum on reciprocal integer
    amplitudes 1/d, d>=dmin. FP proposal only; actual code and certificate later."""
    G,Q=F(G),F(Q)
    if G<=0 or Q<=0:return dmin
    def positive(d):return Q*d*d>G*(d-1)**3
    if not positive(dmin):return dmin
    a=dmin;b=dmin+1
    while positive(b):b*=2
    while b-a>1:
        d=(a+b)//2
        if positive(d):a=d
        else:b=d
    return max((a,b),key=lambda d:(G/d-Q/(2*(d-1)**2),-d))

def propose_binary(T,gamma,wire_cap,sweep_cap):
    """Single measured spectral proposal + finite paid coordinate polish.
    NO exact accept, NO global optimum/exclusion. Actual raw preflight
    must run fixed-point/full likelihood certificates and baseline.
    """
    import numpy as np
    gamma=F(gamma)
    if type(wire_cap)!=int or wire_cap<0 or type(sweep_cap)!=int or sweep_cap<0:raise ValueError("resources")
    C=full_moment_float(T,gamma)*(1-float(gamma));A=T.A
    U,s,V=np.linalg.svd(C,full_matrices=False)
    if not len(s)or not s[0]:return {"status":"zero_measured_first_order"}
    u=np.where(U[:,0]>=0,1,-1).astype(np.int64);v=np.where(V[0]>=0,1,-1).astype(np.int64)
    if u[0]<0:u=-u;v=-v
    count=np.zeros(A,dtype=np.int64)
    for _,y in T.docs:
        for x in y:count[x]+=1
    dmin=stable_default(gamma)
    G=float(u@C@v);Q=int(count@(v*v))
    if G<0:v=-v;G=-G
    d=proposal_default(G,Q,dmin)
    if d.bit_length()>8*max(1,wire_cap):return {"status":"proposal_denominator_resource_deferred","default_bits":d.bit_length()}
    h=C.T@u;gain=np.abs(h)/d-count/(2*(d-1)**2)
    order=sorted((i for i in range(A)if gain[i]>0),key=lambda i:(-gain[i],i))
    calls=0
    def score(u,v,d):
        nonlocal calls
        if not np.any(v):return 0.,0
        M,_=binary_model(tuple(map(int,u)),tuple(map(int,v)),gamma,d);n=len(pack(M));calls+=1
        if n>wire_cap:return -float("inf"),n
        G=float(u@C@v);Q=int(count@(v*v))
        return G/d-Q/(2*(d-1)**2)-.7*8*n,n
    # Prefix proposal over positive unpriced coordinate gains, actual
    # physical code tested. Not exhaustive over all subsets.
    v=np.zeros(A,dtype=np.int64);best=v.copy();bestscore=0.;bestbytes=0
    for i in order:
        v[i]=1 if h[i]>=0 else -1
        z,n=score(u,v,d)
        if z>bestscore:bestscore=z;best=v.copy();bestbytes=n
    v=best
    if not np.any(v):return {"status":"no_positive_measured_paid_proposal","singular":float(s[0]),"pack_trials":calls,"default":d}
    sweeps=0
    for _ in range(sweep_cap):
        changed=False;sweeps+=1
        for i in range(A):
            u[i]*=-1;z,n=score(u,v,d)
            if z>bestscore:bestscore=z;bestbytes=n;changed=True
            else:u[i]*=-1
        for i in range(A):
            old=int(v[i]);bestv=old
            for a in(-1,0,1):
                if a==old:continue
                v[i]=a;z,n=score(u,v,d)
                if z>bestscore:bestscore=z;bestbytes=n;bestv=a
            v[i]=bestv
            if bestv!=old:changed=True
        nd=proposal_default(float(u@C@v),int(count@(v*v)),dmin)
        if nd.bit_length()>8*max(1,wire_cap):nd=d
        z,n=score(u,v,nd)
        if z>bestscore:d=nd;bestscore=z;bestbytes=n;changed=True
        if not changed:break
    M,_=binary_model(tuple(map(int,u)),tuple(map(int,v)),gamma,d)
    return {"status":"candidate_only","model":M,"u":tuple(map(int,u)),"v":tuple(map(int,v)),"gamma":gamma,"default":d,"measured_paid_lower_proxy":bestscore,"wire_bytes":bestbytes,"pack_trials":calls,"sweeps":sweeps,"singular":float(s[0])}

def static_model(w):
    w=tuple(w)
    if not w or any(type(x)!=int or x<=0 for x in w):raise ValueError("static tickets")
    g=gcd(*w);w=tuple(x//g for x in w)
    return Residual((w,),F(0),(F(1),),((F(1),),)*len(w),((0,),)*len(w))

def static_counts(T):
    a=[0]*T.A;b=[0]*len(T.base)
    for st,y in T.docs:
        for s,x in zip(st,y):a[x]+=1;b[s]+=1
    return tuple(a),tuple(b)

def static_factors(T,w,x,q1,q2,counts=None):
    """Exact likelihood ratio of two values of one static tilt weight.
    Others fixed; canonical row rescaling does not change law."""
    a,b=static_counts(T)if counts is None else counts
    z=[]
    if a[x]:z.append((F(q2,q1),a[x]))
    for row,n in zip(T.base,b):
        if n:
            c=sum(row[j]*w[j]for j in range(T.A)if j!=x)
            z.append(((c+row[x]*q1)/(c+row[x]*q2),n))
    return tuple(z)

def dyadic_pair_mul(a,b,bits,up):
    m,e=dyadic_round(F(a[0]*b[0]),bits,up)
    return m,e+a[1]+b[1]

def factor_bounds(factors,bits):
    out=[]
    for up in(False,True):
        z=dyadic_round(1,bits,up)
        for q,n in factors:
            if n<0 or type(n)!=int:raise ValueError("factor multiplicity")
            a=dyadic_round(q,bits,up)
            while n:
                if n&1:z=dyadic_pair_mul(z,a,bits,up)
                n>>=1
                if n:a=dyadic_pair_mul(a,a,bits,up)
        out.append(z)
    return tuple(out)

def factor_paid_sign(factors,cost_bits,bits,*,exact_fallback=False):
    lo,hi=factor_bounds(factors,bits);d=(1,cost_bits)
    if dyadic_cmp(lo,d)>0:return 1
    if dyadic_cmp(hi,d)<0:return -1
    if dyadic_cmp(lo,d)==0 and dyadic_cmp(hi,d)==0:return 0
    if not exact_fallback:return None
    q=F(1)
    for a,n in factors:q*=a**n
    d=F(2)**cost_bits;return(q>d)-(q<d)

def static_coordinate(T,w,x,values,wire_cap,bits,*,exact_fallback=False):
    """Exact best offered weight for this one coordinate when every
    comparison resolved, actual full RLS1 code. Safe partial if capped."""
    w=tuple(w);q=w[x];counts=static_counts(T);best=q
    def wire(a):
        z=list(w);z[x]=a
        return len(pack(static_model(z)))
    bestbytes=wire(q);checks=0;unresolved=0
    if bestbytes>wire_cap:return {"status":"incumbent_outside_cap"}
    for a in sorted(set(values)|{q}):
        if type(a)!=int or a<1:raise ValueError("offered ticket")
        if a==best:continue
        n=wire(a)
        if n>wire_cap:continue
        checks+=1
        z=factor_paid_sign(static_factors(T,w,x,best,a,counts),8*(n-bestbytes),bits,exact_fallback=exact_fallback)
        if z is None:unresolved+=1
        elif z>0:best=a;bestbytes=n
    z=list(w);z[x]=best
    return {"status":"complete_coordinate"if not unresolved else"partial_coordinate","model":static_model(z),"weight":best,"bytes":bestbytes,"checks":checks,"unresolved":unresolved}
