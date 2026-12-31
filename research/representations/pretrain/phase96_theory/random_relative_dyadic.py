"""Exact sparse dyadic arithmetic for fixed-dimensional positive
bridges. No giant alignment shift or retained random U. Rounded
positive matrix powers provide an explicit exact rejection law."""
from fractions import Fraction as F
from math import lcm
from dataclasses import dataclass
class Refused(Exception):pass
def uv(n):
    if type(n)!=int or n<0:raise ValueError("unsigned")
    b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def zint(n):return 2*n if n>=0 else -2*n-1
def qwire(q):
    q=F(q);return uv(zint(q.numerator))+uv(q.denominator)
# A sparse binary exact nonnegative value is disjoint mantissa blocks
# (integer positive m, signed shift e), sorted least to most significant.
# Gap information is in e, not zero-filled limbs.
def blocks(V):
    S=[]
    for a,e in sorted(((a,e)for a,e in V if a),key=lambda z:z[1]):
        if a<0:raise ValueError("positive dyadic lane")
        if S and e<=S[-1][1]+S[-1][0].bit_length():
            b,d=S.pop();a=b+(a<<(e-d));e=d
        S.append((a,e))
    return tuple(S)
def top(S):return S[-1][1]+S[-1][0].bit_length()-1 if S else None
def floor_shift(S,e):
    # Return floor(S/2^e), and whether any strictly positive remainder
    # remains. Caller chooses e guaranteeing the returned integer small.
    n=0;rem=False
    for a,b in S:
        d=b-e
        if d>=0:n+=a<<d
        elif -d>=a.bit_length():rem=True
        else:n+=a>>(-d);rem|=bool(a-((a>>(-d))<<(-d)))
    return n,rem
def round_up(V,D,p):
    S=blocks(tuple(V))
    if not S:return (0,0)
    h=top(S);e=h-D.bit_length()-p+1;n,rem=floor_shift(S,e);a,b=divmod(n,D);a+=int(bool(b)or rem)
    # (1+2^(1-p)) relative, at most p+2 mantissa bits.
    return a,e
def product(a,b):return a[0]*b[0],a[1]+b[1]
def scaled(q):
    q=F(q)
    if q<0:raise ValueError("positive scaled rational")
    return q.numerator,q.denominator,0
def rational_times(q,x):
    q=F(q);return q.numerator*x[0],q.denominator,x[1]
def ratmul(a,b):return a[0]*b[0],a[1]*b[1],a[2]+b[2]
def divide(a,b):
    if not b[0]:raise ZeroDivisionError()
    return a[0]*b[1],a[1]*b[0],a[2]-b[2]
def cmp(a,b):
    # Exact two scaled positive rationals using cross-products and
    # top bit comparison; only align if equal top, hence small shift.
    x,y=a[0]*b[1],b[0]*a[1]
    if not x or not y:return (x>y)-(x<y)
    u,v=x.bit_length()+a[2],y.bit_length()+b[2]
    if u!=v:return (u>v)-(u<v)
    d=a[2]-b[2]
    if d>=0:x<<=d
    else:y<<=-d
    return (x>y)-(x<y)
class Entropy:
    stats=frozenset(("bits","integer_trials","row_draws","max_fractional_depth","max_integer_bits","max_block_bits","max_blocks","max_exponent_bits"))
    def __setattr__(self,k,v):
        object.__setattr__(self,k,0 if k in self.stats and not getattr(self,'instrument',False)else v)
    def __init__(self,source,instrument=False):self.instrument=bool(instrument);self.source=source;self.bits=self.integer_trials=self.row_draws=self.max_fractional_depth=self.max_integer_bits=self.max_block_bits=self.max_blocks=self.max_exponent_bits=0
    def bit(self):
        b=self.source()
        if type(b)!=int or b not in(0,1):raise ValueError("fresh fair bit")
        self.bits+=1;return b
    def integer(self,n):
        if n<1:raise ValueError("empty uniform integer")
        k=(n-1).bit_length();self.max_integer_bits=max(self.max_integer_bits,k)
        while True:
            z=0;self.integer_trials+=1
            for _ in range(k):z=(z<<1)|self.bit()
            if z<n:return z
    def coin(self,a):
        # Use exact subprob CDF with two outcomes, avoiding huge
        # dyadic exponents and arbitrary precision uniform prefixes.
        return self.subprob((a,))==0
    def subprob(self,V):
        V=tuple(V);m=len(V);D=lcm(*(d for a,d,e in V)) if V else 1
        if any(a<0 or d<=0 for a,d,e in V):raise ValueError("positive scaled probability")
        # CDF numerators over common bounded integer denominator D.
        C=[];Q=[]
        for a,d,e in V:
            if a:Q.append((a*(D//d),e))
            S=blocks(Q);C.append(S)
            self.max_blocks=max(self.max_blocks,len(S));self.max_block_bits=max(self.max_block_bits,max((a.bit_length()for a,e in S),default=0));self.max_exponent_bits=max(self.max_exponent_bits,max((abs(e).bit_length()for a,e in S),default=0))
        if C:
            # For a promised subprobability row, top≤log D plus
            # at most equality; verify BEFORE any large integer shift.
            S=C[-1];h=top(S)
            if h is not None and h>=D.bit_length():raise ValueError("row sum exceeds one")
            n,r=floor_shift(S,0)
            if n>D or n==D and r:raise ValueError("row sum exceeds one")
        z=self.integer(D);self.row_draws+=1
        # Compare z+U against thresholds in exact lexicographic bits.
        # flags: negative means below boundary, positive above/equal;
        # unresolved only if integer parts and seen fractional bits tie.
        V0=[];maxd=0
        for S in C:
            n,rem=floor_shift(S,0)
            s=-1 if z<n else 1 if z>n or not rem else 0
            V0.append(s);maxd=max(maxd,max((-e for a,e in S),default=0))
        t=0
        while 0 in V0:
            if t>=maxd:
                # All thresholds are dyadic grid endpoints; equality
                # at the cell lower edge belongs to the right interval.
                V0=[q or 1 for q in V0];break
            t+=1;b=self.bit()
            for j,S in enumerate(C):
                if V0[j]:continue
                e=-t;c=0
                for a,d in S:
                    k=e-d
                    if 0<=k<a.bit_length():c=(a>>k)&1;break
                if b!=c:V0[j]=-1 if b<c else 1
            self.max_fractional_depth=max(self.max_fractional_depth,t)
        return next((j for j,v in enumerate(V0)if v<0),None)
    def categorical(self,W):
        W=tuple(W);at=None
        for j,w in enumerate(W):
            if w[0]and(at is None or cmp(w,W[at])>0):at=j
        if at is None:raise ValueError("empty positive categorical")
        # Uniform proposal and exact ratio coin. No sum of widely
        # separated weights; expected proposals <= number of lanes.
        while True:
            j=self.integer(len(W))
            if self.coin(divide(W[j],W[at])):return j
    def report(self):return {k:v for k,v in vars(self).items()if type(v)==int}
class Bridge:
    """Fixed nonnegative rational matrix M. Exact endpoint-conditioned
    length-n path via dyadic upward rounding, hard O(log n) mathematical
    bits at fixed dimension and O(n log n) scalar work per trial.
    """
    stats=frozenset(("mul_count","entry_sums","power_calls","leaf_checks","midpoints","trials","failures","max_p","max_mantissa","max_exp_bits","max_stack","max_pow_entries","max_named_matrix_payload"))
    def __setattr__(self,k,v):
        object.__setattr__(self,k,0 if k in self.stats and not getattr(self,'instrument',False)else v)
    def __init__(self,M,instrument=False):
        self.instrument=bool(instrument);self.M=tuple(tuple(map(F,r))for r in M);self.d=len(self.M)
        if not self.d or any(len(r)!=self.d or min(r)<0 for r in self.M):raise ValueError("nonnegative matrix")
        self.mul_count=self.entry_sums=self.power_calls=self.leaf_checks=self.midpoints=self.trials=self.failures=self.max_p=self.max_mantissa=self.max_exp_bits=self.max_stack=self.max_pow_entries=self.max_named_matrix_payload=0
    def precision(self,n):
        if n<1:raise ValueError("positive bridge length")
        # relative eta=2^(1-p), at most 2n-1 roundings on a path:
        # ((1+eta)^m <= 1/(1-m eta)); choose m eta<=1/2.
        return 1+(4*n-1).bit_length()
    def record(self,A):
        for r in A:
            for m,e in r:self.max_mantissa=max(self.max_mantissa,m.bit_length());self.max_exp_bits=max(self.max_exp_bits,abs(e).bit_length())
        return A
    def base(self,p):return self.record(tuple(tuple(round_up(((a.numerator,0),),a.denominator,p)for a in r)for r in self.M))
    def ident(self):return tuple(tuple((int(i==j),0)for j in range(self.d))for i in range(self.d))
    def mm(self,A,B,p):
        self.mul_count+=1;d=self.d;self.entry_sums+=d*d
        V=tuple(tuple((j,x)for j,x in enumerate(r)if x[0])for r in B);C=[]
        for r in A:
            Z=[[]for _ in range(d)]
            for k,x in enumerate(r):
                if x[0]:
                    for j,y in V[k]:Z[j].append(product(x,y))
            C.append(tuple(round_up(v,1,p)for v in Z))
        return self.record(tuple(C))
    def pair(self,n,p):
        self.power_calls+=1;self.max_p=max(self.max_p,p)
        # Compute fixed balanced rounded powers n,n+1 by scanning
        # binary prefix; retain at most 4 matrices of fixed dimension.
        if n==0:return self.ident(),self.base(p)
        A=self.base(p);B=self.mm(A,A,p)
        for x in bin(n)[3:]:
            C=self.mm(A,B,p)
            if x=='0':B=C;A=self.mm(A,A,p)
            else:A=C;B=self.mm(B,B,p)
        self.max_pow_entries=max(self.max_pow_entries,4*self.d*self.d)
        self.max_named_matrix_payload=max(self.max_named_matrix_payload,sum(len(uv(m))+len(uv(zint(e)))for H in(A,B)for r in H for m,e in r))
        return A,B
    def upper(self,n,p):return self.pair(n,p)[0]
    def trial(self,i,j,n,p,E):
        # Only need first intermediate vertex. DFS stack retains
        # endpoint indices and left/right bits, NOT lengths or matrices.
        # Length is reconstructed from known root n and path side bits.
        if n==0:return (i==j,None)
        self.trials+=1;H=0;depth=0;first=None;u,v=i,j;bits=max(1,(self.d-1).bit_length());width=3*bits+1;mask=(1<<bits)-1
        while True:
            k=n
            for z in range(depth-1,-1,-1):
                side=(H>>(z*width))&1;k=k-k//2 if side else k//2
            if k<=0:raise RuntimeError("bridge DFS length")
            if k==1:
                q=self.base(p)[u][v];self.leaf_checks+=1
                if not q[0]or not E.coin(divide(scaled(self.M[u][v]),(q[0],1,q[1]))):
                    self.failures+=1;return False,None
                if first is None:first=v
                while depth and H&1:H>>=width;depth-=1
                if not depth:return True,first
                H|=1;v=(H>>1)&mask;u=(H>>(1+bits))&mask;continue
            a=k//2;b=k-a;A,B0=self.pair(a,p);B=A if a==b else B0;C=self.mm(A,B,p);q=C[u][v]
            if not q[0]:self.failures+=1;return False,None
            V=[]
            for x in range(self.d):
                m,e=product(A[u][x],B[x][v]);V.append((m,q[0],e-q[1]))
            self.midpoints+=1;x=E.subprob(V)
            if x is None:self.failures+=1;return False,None
            H=(H<<width)|((((u<<bits)|x)<<bits|v)<<1);depth+=1;self.max_stack=max(self.max_stack,depth);u,v=u,x
    def first(self,i,j,n,E):
        p=self.precision(n)
        if not self.upper(n,p)[i][j][0]:raise ValueError("zero endpoint bridge")
        while True:
            ok,x=self.trial(i,j,n,p,E)
            if ok:return x
    def accept(self,i,j,n,p,E):
        if n==0:return i==j
        return self.trial(i,j,n,p,E)[0]
    def report(self):return {k:v for k,v in vars(self).items()if type(v)==int}
