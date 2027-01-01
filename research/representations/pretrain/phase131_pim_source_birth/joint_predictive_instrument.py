"""Typed rational predictive instruments with joint proper probability/update.

Known instrument/HQMM semantic class. Exact integer tight-frame bank,
rational row rotations, neutral dimension birth, positive base-shadow
posterior, cold Loewner witnesses and complete/finite-order source
coefficient evaluation. No raw loader, no data, no GPU, no learned
population claim. Actual operator payload, not complete old-model CP.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd,lcm
from functools import reduce
from collections import defaultdict
from types import MappingProxyType
from causal_native_package import u,blob,Reader as Code,finish
from signed_sequence_model import vector_wire,vector_read,zz
from predictive_state_operations import ticks,Refused

def frac(x):
    if isinstance(x,bool)or not isinstance(x,(int,F)):raise ValueError("exact rational instrument value")
    return F(x)
def charge(W,n=1,r=0,k="joint predictive instrument"):
    if W is not None:W.charge(n,r,kind=k)
def mat(A):
    R=tuple(tuple(map(frac,r))for r in A)
    if not R or not R[0]or any(len(r)!=len(R[0])for r in R):raise ValueError("actual nonempty matrix")
    return R
def zeros(n,m=None):
    m=n if m is None else m
    return tuple((F(0),)*m for _ in range(n))
def eye(n):return tuple(tuple(F(i==j)for j in range(n))for i in range(n))
def tr(A):
    if len(A)!=len(A[0]):raise ValueError("actual square trace")
    return sum((A[i][i]for i in range(len(A))),F(0))
def transpose(A):return tuple(zip(*A))
def sc(A,x):return tuple(tuple(v*x for v in r)for r in A)
def plus(A,B):
    if len(A)!=len(B)or len(A[0])!=len(B[0]):raise ValueError("actual matrix sum shape")
    return tuple(tuple(a+b for a,b in zip(r,s))for r,s in zip(A,B))
def sub(A,B):return plus(A,sc(B,-1))
def mul(A,B,W=None):
    if len(A[0])!=len(B):raise ValueError("actual product shape")
    C=transpose(B);charge(W,len(A)*len(B)*len(C),len(A)*len(C),"actual rational instrument matmul")
    return tuple(tuple(sum((x*y for x,y in zip(r,c)),F(0))for c in C)for r in A)
def outer(v):return tuple(tuple(a*b for b in v)for a in v)
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def qform(A,v):return sum((x*dot(r,v)for x,r in zip(v,A)),F(0))
def gram(A,W=None):return mul(transpose(A),A,W)
def traceprod(A,B):
    if len(A)!=len(B[0])or len(B)!=len(A[0]):raise ValueError("actual paired trace shape")
    return sum((x*y for r,s in zip(A,transpose(B))for x,y in zip(r,s)),F(0))

def negative_witness(A,W=None):
    """Exact rational PSD certificate: None iff symmetric A PSD;
    otherwise actual v^T A v < 0. No floating eigenthreshold."""
    A=mat(A);n=len(A)
    if len(A[0])!=n or A!=transpose(A):raise ValueError("actual symmetric matrix")
    def go(M):
        n=len(M);charge(W,n*n,n*n,"actual PSD pivot")
        for i in range(n):
            if M[i][i]<0:return tuple(F(j==i)for j in range(n))
        for i in range(n):
            if not M[i][i]:
                j=next((j for j in range(n)if M[i][j]),None)
                if j is not None:
                    a=M[i][j];b=M[j][j]
                    t=-F(1 if a>0 else -1)*min(F(1),abs(a)/(b+1))
                    return tuple(F(1)if k==i else t if k==j else F(0)for k in range(n))
        p=next((i for i in range(n)if M[i][i]>0),None)
        if p is None or n==1:return None
        J=tuple(i for i in range(n)if i!=p);a=M[p][p];v=tuple(M[p][i]for i in J)
        B=tuple(tuple(M[i][j]-M[i][p]*M[p][j]/a for j in J)for i in J)
        x=go(B)
        if x is None:return None
        z=[F(0)]*n
        for i,y in zip(J,x):z[i]=y
        z[p]=-dot(v,x)/a;return tuple(z)
    v=go(A)
    if v is not None and not qform(A,v)<0:raise AssertionError("actual negative quadratic witness")
    return v

def psd_factors(A,W=None):
    """Exact rational weighted Gram factorization via positive pivot.
    A=Σ w vv^T with w>0; no irrational square root; at most rank terms."""
    A=mat(A);n=len(A)
    if len(A[0])!=n or A!=transpose(A):raise ValueError("actual symmetric density")
    R=[];M=A
    while any(x for r in M for x in r):
        charge(W,n*n,n*n+len(R)*n,"actual density positive pivot")
        if any(M[i][i]<0 for i in range(n)):raise ValueError("non-PSD state")
        p=next((i for i in range(n)if M[i][i]>0),None)
        if p is None:raise ValueError("non-PSD zero diagonal")
        w=M[p][p];v=tuple(r[p]/w for r in M)
        R.append((w,v));M=sub(M,sc(outer(v),w))
    return tuple(R)
def factor_matrix(R,n):
    A=zeros(n)
    for w,v in R:
        if frac(w)<=0 or len(v)!=n:raise ValueError("actual positive weighted Gram")
        A=plus(A,sc(outer(tuple(map(frac,v))),F(w)))
    return A
def density_from_vector(v):
    v=tuple(map(frac,v));z=dot(v,v)
    if not z:raise ValueError("nonzero actual state")
    return sc(outer(v),1/z)
def rational_wire(x):
    x=frac(x);return zz(x.numerator)+u(x.denominator)
def density_payload(X,W=None):
    """Actual encoded normalized rational state menu, not machine
    memory/cycle claim. Dense symmetric always available; optional
    rank-adaptive exact weighted Gram route when factorization fits."""
    X=mat(X);n=len(X);a=tr(X)
    if a<=0 or X!=transpose(X):raise ValueError("actual nonzero symmetric state")
    X=sc(X,1/a)
    D=b'\0'+u(n)+b''.join(rational_wire(X[i][j])for i in range(n)for j in range(i,n))
    try:
        R=psd_factors(X,W)
        Q=b'\1'+u(n)+u(len(R))+b''.join(rational_wire(w)+b''.join(rational_wire(x)for x in v)for w,v in R)
        return min((D,Q),key=lambda z:(len(z),z)),len(R)
    except (Refused,MemoryError):return D,None # trusted actual PSD caller

@dataclass(frozen=True)
class Mode:
    n:int
    routes:tuple # sparse (raw byte,destination type), omitted self
    outputs:tuple # (raw byte, tuple integer rectangular Kraus matrices)
    scale:int
    def __post_init__(self):
        if type(self.n)is not int or self.n<1 or type(self.scale)is not int or self.scale<1:raise ValueError("actual integer tight frame")
        if self.routes!=tuple(sorted(set(self.routes)))or len({c for c,t in self.routes})!=len(self.routes)or any(type(c)is not int or not 0<=c<256 or type(t)is not int or t<0 for c,t in self.routes):raise ValueError("actual typed route table")
        if tuple(c for c,A in self.outputs)!=tuple(sorted(set(c for c,A in self.outputs))):raise ValueError("actual instrument outcome order")
        V=zeros(self.n);g=0
        for c,A in self.outputs:
            if type(c)is not int or not 0<=c<256 or not A or A!=tuple(sorted(A)):raise ValueError("actual canonical outcome blocks")
            for B in A:
                if type(B)is not tuple or not B or any(type(r)is not tuple or len(r)!=self.n or any(type(x)is not int for x in r)for r in B):raise ValueError("actual rectangular integer Kraus")
                z=next((x for r in B for x in r if x),None)
                if z is None or z<0:raise ValueError("actual canonical nonzero block")
                for r in B:
                    for x in r:g=gcd(g,abs(x))
                V=plus(V,gram(B))
        if g!=1 or V!=sc(eye(self.n),self.scale):raise ValueError("incomplete actual tight instrument")
        object.__setattr__(self,"D",MappingProxyType(dict(self.outputs)));object.__setattr__(self,"R",MappingProxyType(dict(self.routes)))
    @classmethod
    def build(cls,n,routes,outputs,W=None):
        A=[];d=1
        for c,blocks in outputs.items():
            if type(c)is not int or not 0<=c<256:raise ValueError("actual byte outcome")
            for B in blocks:
                B=mat(B)
                if len(B[0])!=n:raise ValueError("actual Kraus input width")
                if not any(x for r in B for x in r):continue
                for r in B:
                    for x in r:d=lcm(d,x.denominator)
                A.append((c,B))
        if not A:raise ValueError("empty improper instrument")
        P=[];g=0
        for c,B in A:
            Z=tuple(tuple(int(x*d)for x in r)for r in B)
            if next(x for r in Z for x in r if x)<0:Z=tuple(tuple(-x for x in r)for r in Z)
            for r in Z:
                for x in r:g=gcd(g,abs(x))
            P.append((c,Z))
        D=defaultdict(list);Q=zeros(n)
        for c,B in P:
            B=tuple(tuple(x//g for x in r)for r in B);D[c].append(B);Q=plus(Q,gram(B,W))
        z=Q[0][0]
        if z.denominator!=1 or z<=0 or Q!=sc(eye(n),z):raise ValueError("non-tight actual rational instrument")
        return cls(n,tuple(sorted(routes)),tuple((c,tuple(sorted(A)))for c,A in sorted(D.items())),int(z))
    def effect(self,y,W=None):
        Z=zeros(self.n)
        for A in self.D.get(y,()):Z=plus(Z,gram(A,W))
        return sc(Z,F(1,self.scale))
    def apply(self,y,X,out,W=None):
        """Linear map, also for signed Taylor coefficient matrices."""
        if len(X)!=self.n or len(X[0])!=self.n:raise ValueError("actual instrument input state")
        Z=zeros(out)
        for B in self.D.get(y,()):
            if len(B)!=out:raise ValueError("actual typed output width")
            Z=plus(Z,mul(mul(B,X,W),transpose(B),W))
        return sc(Z,F(1,self.scale))
    def wire(self):
        return (u(self.n)+u(len(self.routes))+b''.join(bytes([c])+u(t)for c,t in self.routes)+u(len(self.outputs))+
          b''.join(bytes([c])+u(len(A))+b''.join(u(len(B))+b''.join(vector_wire(r)for r in B)for B in A)for c,A in self.outputs))
    @classmethod
    def read(cls,w):
        R=Code(w);n=R.uint();routes=tuple((R.raw(1)[0],R.uint())for _ in range(R.uint()));D={}
        for _ in range(R.uint()):
            c=R.raw(1)[0]
            if c in D:raise ValueError("duplicate instrument outcome")
            D[c]=tuple(tuple(vector_read(R,n)for _ in range(R.uint()))for _ in range(R.uint()))
        A=cls.build(n,routes,D);finish(R,A.wire());return A
    def rotate(self,i,j,p,q,W=None,zero=None):
        """Actual rational scalar-row orthogonal edit, preserving
        global completeness. Optional transient zero Kraus block
        (byte,destination width) opens new support; final canonical
        payload drops all-zero blocks. Every use of this Mode tied."""
        if any(type(x)is not int for x in(i,j,p,q))or i==j or p<=0 or gcd(p,abs(q))!=1:raise ValueError("actual primitive rational plane rotation")
        A=[(c,[list(r)for r in B])for c,V in self.outputs for B in V]
        if zero is not None:
            c,k=zero
            if type(c)is not int or not 0<=c<256 or type(k)is not int or k<1:raise ValueError("actual zero Kraus support offer")
            A.append((c,[[0]*self.n for _ in range(k)]))
        D=tuple((a,r)for a,(c,B)in enumerate(A)for r in range(len(B)))
        if min(i,j)<0 or max(i,j)>=len(D):raise ValueError("actual scalar row rotation positions")
        a,b=D[i];c,d=D[j];v=tuple(A[a][1][b]);z=tuple(A[c][1][d])
        den=p*p+q*q;x=p*p-q*q;y=2*p*q
        for _,B in A:
            for h in range(len(B)):B[h]=[den*t for t in B[h]]
        A[a][1][b]=[x*r+y*s for r,s in zip(v,z)]
        A[c][1][d]=[-y*r+x*s for r,s in zip(v,z)]
        E=defaultdict(list)
        for c,B in A:E[c].append(B)
        charge(W,len(D)*self.n,len(D)*self.n,"actual complete rational row edit")
        return Mode.build(self.n,self.routes,E,W)

    def reflect(self,v,W=None):
        """Exact rational Householder on the entire scalar row
        stack, O(rows*input width), no dense orthogonal matrix.
        Rational reflection generation is complete on fixed
        equal-Gram frames (unlike assuming plane decomposition
        over Q with unsupported square roots)."""
        A=[(c,[list(r)for r in B])for c,V in self.outputs for B in V]
        D=tuple((a,r)for a,(c,B)in enumerate(A)for r in range(len(B)))
        v=tuple(v)
        if len(v)!=len(D)or any(type(x)is not int for x in v)or not any(v):raise ValueError("actual nonzero integer reflection")
        n=sum(x*x for x in v);z=[0]*self.n
        for x,(a,r)in zip(v,D):
            for j,t in enumerate(A[a][1][r]):z[j]+=x*t
        for x,(a,r)in zip(v,D):
            A[a][1][r]=[n*t-2*x*y for t,y in zip(A[a][1][r],z)]
        E=defaultdict(list)
        for c,B in A:E[c].append(B)
        charge(W,2*len(D)*self.n,len(D)*self.n,"actual exact Householder row effect")
        return Mode.build(self.n,self.routes,E,W)

@dataclass(frozen=True)
class Bank:
    dims:tuple
    modes:tuple
    def __post_init__(self):
        object.__setattr__(self,"dims",tuple(self.dims));object.__setattr__(self,"modes",tuple(self.modes))
        if not self.dims or len(self.dims)!=len(self.modes)or any(type(d)is not int or d<1 for d in self.dims):raise ValueError("actual typed state dimensions")
        for t,(n,M) in enumerate(zip(self.dims,self.modes)):
            if M.n!=n or any(k==t or not 0<=k<len(self.dims)for c,k in M.routes):raise ValueError("actual canonical mode route")
            for c,A in M.outputs:
                m=self.dims[M.R.get(c,t)]
                if any(len(B)!=m for B in A):raise ValueError("actual rectangular typed outcome")
    def dest(self,t,y):
        if type(t)is not int or not 0<=t<len(self.dims)or type(y)is not int or not 0<=y<256:raise ValueError("actual causal typed byte event")
        return self.modes[t].R.get(y,t)
    def apply(self,t,y,X,W=None):return self.modes[t].apply(y,X,self.dims[self.dest(t,y)],W)
    def wire(self):
        return u(len(self.dims))+b''.join(u(d)for d in self.dims)+b''.join(blob(M.wire())for M in self.modes)
    @classmethod
    def read(cls,w):
        R=Code(w);D=tuple(R.uint()for _ in range(R.uint()));A=cls(D,tuple(Mode.read(R.blob())for _ in D));finish(R,A.wire());return A
    def grow(self,D,W=None,refill=None):
        """Neutral typed width expansion. Reuse the old actual frame
        column as a sum-of-squares C certificate for each added input
        coordinate; no guessed normalization or square-root oracle."""
        D=tuple(D)
        if len(D)!=len(self.dims)or any(type(n)is not int or n<m for n,m in zip(D,self.dims)):raise ValueError("actual nondecreasing mode widths")
        if refill is not None and len(refill)!=len(D):raise ValueError("actual refill outcome menu")
        M=[]
        for t,A in enumerate(self.modes):
            E=defaultdict(list);n=self.dims[t];p=D[t];coeff=[]
            for c,V in A.outputs:
                k=self.dest(t,c);m=D[k]
                for B in V:
                    coeff.extend(r[0]for r in B if r[0])
                    Z=tuple(tuple(r)+(0,)*(p-n)for r in B)+tuple((0,)*p for _ in range(m-len(B)))
                    E[c].append(Z)
            if sum(x*x for x in coeff)!=A.scale:raise AssertionError("actual old completeness column")
            y=A.outputs[0][0]if refill is None else refill[t];k=D[self.dest(t,y)]
            for j in range(n,p):
                for a in coeff:
                    Z=tuple(tuple(a if i==0 and l==j else 0 for l in range(p))for i in range(k))
                    E[y].append(Z);charge(W,k*p,k*p*len(E[y]),"actual neutral new coordinate channel")
            M.append(Mode.build(p,A.routes,E,W))
        return Bank(D,tuple(M))

@dataclass(frozen=True)
class Channel:
    """Actual trace-preserving shadow or postmeasurement channel.
    A single complete Kraus outcome, possibly rectangular."""
    mode:Mode
    out:int
    def __post_init__(self):
        if type(self.out)is not int or self.out<1 or self.mode.routes or tuple(c for c,A in self.mode.outputs)!=(0,)or any(len(B)!=self.out for B in self.mode.D[0]):raise ValueError("actual trace-preserving shadow map")
    @classmethod
    def build(cls,n,out,blocks,W=None):return cls(Mode.build(n,(),{0:blocks},W),out)
    def apply(self,X,W=None):return self.mode.apply(0,X,self.out,W)

    def grow(self,n,out,W=None):
        """Same old-subspace trace-preserving map under enlarged
        domain/codomain; exact column-certificate complement."""
        m=self.mode.n
        if type(n)is not int or type(out)is not int or n<m or out<self.out:raise ValueError("actual channel dimension birth")
        A=[];z=[]
        for B in self.mode.D[0]:
            z.extend(r[0]for r in B if r[0])
            A.append(tuple(tuple(r)+(0,)*(n-m)for r in B)+tuple((0,)*n for _ in range(out-self.out)))
        if sum(x*x for x in z)!=self.mode.scale:raise AssertionError("actual shadow frame column")
        for j in range(m,n):
            for x in z:
                A.append(tuple(tuple(x if i==0 and k==j else 0 for k in range(n))for i in range(out)))
                charge(W,out*n,len(A)*out*n,"actual neutral shadow complement")
        return Channel.build(n,out,A,W)

def identity_channel(n):return Channel.build(n,n,(eye(n),))
def valid_shadow(B,t,y,U):
    if not isinstance(U,Channel)or U.mode.n!=B.dims[t]or U.out!=B.dims[B.dest(t,y)]:raise ValueError("actual matching typed shadow")

class Online:
    """Positive reference-reserve proper marginal; no sampled hidden
    branch. Authorized old-law observer supplies actual prefix B.
    Typed mode transition determined by actual observed raw byte."""
    def __init__(self,B,t,X,alpha,W=None):
        self.B=B;self.t=t;self.W=W;self.alpha=frac(alpha);X=mat(X)
        if not 0<=self.alpha<1 or not 0<=t<len(B.dims)or len(X)!=B.dims[t]or len(X[0])!=B.dims[t]or tr(X)<=0 or negative_witness(X,W)is not None:raise ValueError("actual positive proper initial state/reserve")
        self.X=sc(X,1/tr(X));self.mass=F(1)
    def native(self,y):
        self.B.dest(self.t,y);return traceprod(self.B.modes[self.t].effect(y,self.W),self.X)
    def probability(self,y,p,enabled=True):
        p=frac(p)
        if not 0<p<=1:raise ValueError("actual positive base target")
        if type(enabled)is not bool:raise ValueError("actual causal prebyte gate availability")
        return (1-self.alpha)*p+self.alpha*self.native(y)if enabled else p
    def law(self,P,enabled=True):
        P=tuple(map(frac,P))
        if len(P)!=256 or min(P)<=0 or sum(P)!=1:raise ValueError("actual positive full base law")
        return tuple(self.probability(y,p,enabled)for y,p in enumerate(P))
    def observe(self,y,p,U,enabled=True):
        p=frac(p);valid_shadow(self.B,self.t,y,U)
        if not 0<p<=1:raise ValueError("actual positive base target")
        if type(enabled)is not bool:raise ValueError("actual causal prebyte gate availability")
        A=U.apply(self.X,self.W)
        if enabled:
            J=self.B.apply(self.t,y,self.X,self.W);Y=plus(sc(A,(1-self.alpha)*p),sc(J,self.alpha))
        else:Y=sc(A,p)
        q=tr(Y)
        if not 0<q<=1:raise AssertionError("actual positive proper instrument marginal")
        R=q/p;X=sc(Y,1/q);t=self.B.dest(self.t,y);mass=self.mass*R
        # Compute complete immutable next state/mass before commit.
        self.X,self.t,self.mass=X,t,mass
        return q,R

def use_row(x):
    x=tuple(x)
    if len(x)==3:return (*x,True)
    if len(x)==4 and type(x[3])is bool:return x
    raise ValueError("actual causal shadow use/availability")
def source_coefficients(B,t,X,uses,order,W=None,bernstein=False):
    """Exact order-k initial relative likelihood coefficients from
    fixed causal typed public shadow U_i and true positive base p_i.
    Taylor: (U+α(J−U)); positive count: ((1−α)U+α J).
    One forward sweep, no index-pair expansion, no separate readout.
    Return enabled count and coefficients; optional per-use causal
    prebyte availability bool (must NOT depend on current target).
    Each source doc reset independently. No interval midpoint."""
    X=mat(X)
    if type(order)is not int or order<0 or not 0<=t<len(B.dims)or len(X)!=B.dims[t]or len(X[0])!=B.dims[t]or tr(X)<=0 or negative_witness(X,W)is not None:raise ValueError("actual coefficient initial state/order")
    X=sc(X,1/tr(X));Z=[X]+[zeros(B.dims[t])for _ in range(order)];N=0
    for use in uses:
        y,p,U,enabled=use_row(use);p=frac(p);valid_shadow(B,t,y,U)
        if not 0<p<=1:raise ValueError("actual exact base target")
        nxt=B.dest(t,y);M=[U.apply(x,W)for x in Z]
        if enabled:
            A=[M[0]]
            for j in range(1,order+1):
                target=sc(B.apply(t,y,Z[j-1],W),1/p)
                A.append(plus(M[j],target if bernstein else sub(target,M[j-1])))
            Z=A;N+=1
        else:Z=M
        t=nxt
    return N,tuple(tr(x)for x in Z)

def finite_score(B,t,X,uses,alpha,bits,W=None):
    R=Online(B,t,X,alpha,W);a=b=0
    for use in uses:
        y,p,U,enabled=use_row(use);_,q=R.observe(y,p,U,enabled);l,h=ticks(q,bits);a+=l;b+=h
    return a,b

def bernstein_lower(N,C,alpha):
    a=frac(alpha)
    if not 0<=a<1 or type(N)is not int or N<0 or len(C)>N+1 or any(x<0 for x in C):raise ValueError("actual positive coefficient enclosure")
    return sum((x*a**k*(1-a)**(N-k)for k,x in enumerate(C)),F(0))

def reflection_path(A,B,W=None):
    """Constructive exact rational equal-Gram row-frame transport
    on one FIXED labelled transient stack. No canonical sorting or
    zero-block deletion between these reflections; compile after the
    entire fixed-shape path. At most input column count reflections."""
    A=mat(A);B=mat(B)
    if len(A)!=len(B)or len(A[0])!=len(B[0])or gram(A,W)!=gram(B,W):raise ValueError("actual equal-Gram row frames")
    M=A;R=[]
    for j in range(len(A[0])):
        v=tuple(a[j]-b[j]for a,b in zip(M,B))
        if not any(v):continue
        z=dot(v,v);w=tuple(sum(v[i]*M[i][k]for i in range(len(M)))for k in range(len(M[0])))
        M=tuple(tuple(x-2*v[i]*w[k]/z for k,x in enumerate(r))for i,r in enumerate(M))
        d=1
        for x in v:d=lcm(d,x.denominator)
        v=tuple(int(x*d)for x in v);g=reduce(gcd,(abs(x)for x in v));v=tuple(x//g for x in v)
        R.append(v);charge(W,len(M)*len(M[0]),len(M)*len(M[0])+len(R)*len(M),"actual equal-Gram rational reflection path")
        if any(M[i][k]!=B[i][k]for i in range(len(M))for k in range(j+1)):raise AssertionError("actual fixed labelled column transport")
    if M!=B:raise AssertionError("actual exact frame transport")
    return tuple(R)

def first_native_gate(M,C1_lower,bits):
    """One strictly improving finite rational positive gate from an
    actual directed first-launch coefficient, irrespective later
    posterior interactions. Positive Bernstein truncation lower.
    M counts causal pre-observation enabled events (resets allowed).
    Absence of this certificate is NOT a finite-gate exclusion."""
    if type(M)is not int or M<1 or type(bits)is not int or bits<2:raise ValueError("actual enabled opportunities and precision")
    c=frac(C1_lower);D=c-M
    if D<=0:return None
    b=c-1;v=2*((M-1)+b*b)
    a=min(F(1,2),D/(2*v));assert 0<a<1
    # L >= (1-a)^(M-1) [1+a(C1_lower-1)]. Directed actual
    # log lower; avoid materializing huge exact powers.
    l=(M-1)*ticks(1-a,bits)[0]+ticks(1+a*b,bits)[0]
    z=a*D-a*a*v;assert z>0
    return dict(alpha=a,raw_lower_ticks=max(l,fl_ticks(z,bits)),analytic_nats_lower=z,
                first_coefficient_lower=c,enabled=M)
def fl_ticks(x,bits):return (x.numerator*(1<<bits))//x.denominator

def projector(v):
    v=tuple(map(frac,v));z=dot(v,v)
    if not z:raise ValueError("actual nonzero projector direction")
    return sc(outer(v),1/z)

@dataclass(frozen=True)
class ColdOffer:
    symbol:int
    static_symbol:int
    vector:tuple
    mode:Mode
    derivative_lower:F
    point_split_derivative_lower:F
    static_best_derivative_upper:F
    dynamic_over_static_lower:F

class Cold:
    """Actual neutral shadow PSD state moments. Loewner interval
    (not componentwise signed matrix interval) from positive old
    target p endpoints. Reference state must actually be the
    fixed-alpha=0 trace for the proposed shadow, before target."""
    def __init__(self,n,W=None):
        if type(n)is not int or n<1:raise ValueError("actual positive mode width")
        self.n=n;self.W=W;self.G={};self.N=0
    def add(self,y,X,p,multiplicity=1,verify_psd=True):
        if type(y)is not int or not 0<=y<256 or type(multiplicity)is not int or multiplicity<1:raise ValueError("actual raw cold moment use")
        X=mat(X);z=tr(X)
        if len(X)!=self.n or len(X[0])!=self.n or z<=0 or verify_psd and negative_witness(X,self.W)is not None:raise ValueError("actual nonzero PSD shadow state")
        a,b=(frac(p),frac(p))if isinstance(p,(int,F))else tuple(map(frac,p))
        if not 0<a<=b<=1:raise ValueError("actual directed positive base target")
        L,U=self.G.get(y,(zeros(self.n),zeros(self.n)))
        charge(self.W,self.n*self.n,len(self.G)*2*self.n*self.n+2*self.n*self.n,"actual Loewner cold moment")
        L=plus(L,sc(X,F(multiplicity)/(b*z)));U=plus(U,sc(X,F(multiplicity)/(a*z)))
        self.G[y]=(L,U);self.N+=multiplicity
    def get(self,y):return self.G.get(y,(zeros(self.n),zeros(self.n)))
    def static(self):
        # All other byte vertices have zero moment, never better
        # than a positive observed symbol on a nonempty source.
        A=self.G or {0:(zeros(self.n),zeros(self.n))};c=max(A,key=lambda y:(tr(A[y][0]),-y))
        return c,tr(A[c][0])-self.N,max(tr(M[1])for M in A.values())-self.N
    def dual(self,extra=()):
        """Exact rational feasible dual bound for ANY complete effect
        bank, ignoring physical price. Sum of upper PSD moments and
        a shifted observed point effect are generic feasible choices.
        Other actual rational SDP dual proposals accepted only if
        exact PSD dominance is verified."""
        c,_,_=self.static();_,Z=self.get(c);S=zeros(self.n);d=F(0)
        for y,(L,U) in self.G.items():
            S=plus(S,U);A=sub(U,Z)
            # Gershgorin upper on λ_max(A), exact rational.
            d=max(d,max(A[i][i]+sum(abs(A[i][j])for j in range(self.n)if j!=i)for i in range(self.n)))
        A=[S,plus(Z,sc(eye(self.n),d))]
        A.extend(mat(x)for x in extra)
        best=None;chosen=None
        for T in A:
            if len(T)!=self.n or len(T[0])!=self.n or negative_witness(T,self.W)is not None:continue
            if any(negative_witness(sub(T,U),self.W)is not None for L,U in self.G.values()):continue
            z=tr(T)-self.N
            if best is None or z<best:best=z;chosen=T
        if chosen is None:raise AssertionError("actual sum PSD dual feasible")
        return best,chosen
    def point_optimal(self,y0=None):
        """Exact if equal endpoint moments; robust sufficient when
        intervals nontrivial. Point lower dominates every upper PSD
        moment. All byte outcomes, including zero-support, covered."""
        y0=self.static()[0]if y0 is None else y0;L,_=self.get(y0)
        return all(negative_witness(sub(L,U),self.W)is None
                   for y,(a,U)in self.G.items()if y!=y0)
    def offers(self):
        """Rank-one projective effect birth from actual moment
        contrasts. No predefined output symbols/target labels.
        When exact and the best point isn't optimal, at least one
        strict rational projector split is returned. Interval case:
        only robust separation, other directions unresolved."""
        y0,_,U0=self.static();L0,H0=self.get(y0);I=eye(self.n)
        for y,(L,H)in sorted(self.G.items()):
            if y==y0:continue
            v=negative_witness(sub(H0,L),self.W)
            if v is None:continue
            P=projector(v);Q=sub(I,P)
            z=traceprod(P,L)+traceprod(Q,L0)-self.N
            # Actual single-Kraus complete update, not an unrelated
            # fitted output distribution. Omitted outcomes zero in
            # this native arm; positive old shadow retains support.
            M=Mode.build(self.n,(),{y:(P,),y0:(Q,)},self.W)
            yield ColdOffer(y,y0,v,M,z,qform(sub(L,H0),v)/dot(v,v),U0,z-U0)

def effect_equal(A,B,W=None):
    """Full same-source effect operators (not just current scalar
    emission odds). Needed to isolate poststate terms at order two."""
    if A.dims!=B.dims:return False
    for t,(M,N)in enumerate(zip(A.modes,B.modes)):
        if M.routes!=N.routes:return False
        for y in sorted(set(M.D)|set(N.D)):
            if M.effect(y,W)!=N.effect(y,W):return False
    return True

def pure_update_constraint(A,blocks,W=None):
    """Optional exact check for a given rational A of rank>=2:
    every Kraus block B is proportional to A. This gives the
    expected ray-update/norm-effect compatible implementation.
    The theorem's converse requires agreement of deterministic
    pure projective updates on a nonempty open input domain."""
    A=mat(A)
    z=next(((i,j)for i,r in enumerate(A)for j,x in enumerate(r)if x),None)
    if z is None:raise ValueError("actual nonzero ray map")
    i,j=z
    if all(A[k][l]*A[i][j]==A[k][j]*A[i][l]for k in range(len(A))for l in range(len(A[0]))):raise ValueError("rank-one map outside proportionality necessity")
    coef=[]
    for B in blocks:
        B=mat(B)
        if len(B)!=len(A)or len(B[0])!=len(A[0]):raise ValueError("actual comparable ray map")
        c=B[i][j]/A[i][j]
        charge(W,len(A)*len(A[0]),kind="actual ray proportionality")
        if B!=sc(A,c):return None
        coef.append(c)
    return tuple(coef)
