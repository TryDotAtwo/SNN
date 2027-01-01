"""Low-bit positive posterior state with exact projective certificate.

For positive p on actual common support and m-bit floating mantissas,
round each g*p_i upward to smallest positive dyadic float. After one
common normalization, projective spread is max(w_i/p_i)/min(w_i/p_i)
<=1+2^(1-m), independent of smallest p_i. The encoded exponents are
relative, variable-length, and fully charged. This is a proper
DIFFERENT posterior law, not exact rounding of the original model.

Optional exact gauge search minimizes projective spread over ALL
m-bit dyadic positive representatives with independent exponents.
Any optimum has common min ratio lambda in [1,2) after power-of-two
scaling; upward rounding at lambda*p leaves one coordinate exact and
can only reduce the spread. Sweep actual coordinate breakpoints.
No search convergence guarantee within a finite work/limb cap.

One-cut simultaneous density domination applies to any common
subsequent causal kernel. Hilbert/Birkhoff contraction additionally
controls local conditional predictive error for actual common
positive instruments on full common-support beliefs. Product metrics
add, copyless consume/output has one descendant. No claim for
different support representatives, approximate state-dependent
kernel choices, or arbitrary signed moment rounding.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from heapq import heapify,heappop,heappush
from causal_native_package import u,Reader as Code,finish
from bayesian_marked_forest import guard,pbytes
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import ticks

def f(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual exact posterior coordinate")
def _log2_floor(x):
    if x<=0:raise ValueError("actual positive coordinate")
    n,d=x.numerator,x.denominator;e=n.bit_length()-d.bit_length()
    if e>=0:
        if n<d<<e:e-=1
    elif n<<(-e)<d:e-=1
    return e
def _shift(x,e,L):
    if L.bits is not None and max(x.numerator.bit_length()+max(e,0),x.denominator.bit_length()+max(-e,0))>L.bits:raise Refused("actual dyadic scale limbs")
    z=x*(1<<e)if e>=0 else x/(1<<(-e));guard(L,z);return z
def _up(x,m,L):
    if type(m)is not int or m<1 or L.bits is not None and m>L.bits:raise Refused("actual positive mantissa width")
    e=_log2_floor(x)-(m-1);z=_shift(x,-e,L);a=-((-z.numerator)//z.denominator)
    if a==1<<m:a>>=1;e+=1
    if not 1<<(m-1)<=a<1<<m:raise ArithmeticError("actual canonical positive floating mantissa")
    return a,e
def _next(a,e,m):
    a+=1
    return (a>>1,e+1)if a==1<<m else(a,e)
def _ratio(a,e,p,L):
    z=_shift(F(a),e,L)/p;guard(L,z);return z

@dataclass(frozen=True)
class State:
    size:int
    mantissa_bits:int
    rows:tuple # sorted (actual type-state ID, mantissa, relative exponent<=0)
    def __post_init__(self):
        m=self.mantissa_bits;R=self.rows
        if type(self.size)is not int or self.size<1 or type(m)is not int or m<1 or type(R)is not tuple or not R:raise ValueError("actual positive finite simplex state")
        if tuple(i for i,a,e in R)!=tuple(sorted({i for i,a,e in R}))or any(type(i)is not int or not 0<=i<self.size or type(a)is not int or a.bit_length()!=m or type(e)is not int or e>0 for i,a,e in R)or max(e for i,a,e in R)!=0:raise ValueError("actual primitive relative floating representation")
    @classmethod
    def make(cls,n,m,R):
        z=max(e for i,a,e in R);return cls(n,m,tuple((i,a,e-z)for i,a,e in R))
    def bits(self):return 3*8+sum(1 for _ in self.rows)*(self.mantissa_bits-1) # lower proxy only, NOT physical tariff
    def wire(self,L):
        A=Arena(L);W=[];m=self.mantissa_bits-1
        def put(z):L.charge(len(z));A.add(len(z));W.append(z)
        try:
            put(b"PFS1"+u(self.size)+u(self.mantissa_bits)+u(len(self.rows)))
            last=-1
            for i,a,e in self.rows:put(u(i-last-1)+u(-e));last=i
            n=(len(self.rows)*m+7)//8;A.add(n);L.charge(n);v=bytearray(n);b=0
            # Stream individual bits; no giant K*m packed integer.
            for i,a,e in self.rows:
                x=a-(1<<m)
                for j in range(m):
                    if x>>j&1:v[b>>3]|=1<<(b&7)
                    b+=1;L.charge()
            put(bytes(v));A.add(A.n);return b"".join(W)
        finally:A.close()
    @classmethod
    def read(cls,w,L):
        R=Code(w)
        if R.raw(4)!=b"PFS1":raise ValueError("actual positive floating simplex state")
        n,m,k=R.uint(),R.uint(),R.uint()
        if not 1<=k<=n or m<1 or L.bits is not None and m>L.bits:raise Refused("actual finite floating state dimensions")
        A=Arena(L);V=[];i=-1
        try:
            A.add(4*k)
            for j in range(k):
                i+=1+R.uint();e=-R.uint();V.append((i,e))
            m0=m-1;n0=(k*m0+7)//8;A.add(n0);L.charge(n0);p=R.raw(n0);B=[];b=0
            for i,e in V:
                a=1<<m0
                for j in range(m0):
                    if p[b>>3]>>(b&7)&1:a|=1<<j
                    b+=1;L.charge()
                B.append((i,a,e))
            S=cls(n,m,tuple(B));finish(R,S.wire(L));return S
        finally:A.close()
    def probabilities(self,L):
        """Exact rational fallback when actual exponent span admits
        integer expansion. State code itself need not expand that span."""
        e=min(e for i,a,e in self.rows);A=Arena(L);V=[]
        try:
            for i,a,d in self.rows:
                b=a.bit_length()+d-e
                if L.bits is not None and b>L.bits:raise Refused("actual exact floating simplex expansion")
                A.add(2+(b+7)//8);L.charge();V.append((i,a<<(d-e)))
            z=sum(a for i,a in V);guard(L,F(z));Q=tuple((i,F(a,z))for i,a in V);guard(L,*(p for i,p in Q));return Q
        finally:A.close()

def _support(size,p):
    P=tuple((i,f(x))for i,x in p)
    if type(size)is not int or size<1 or not P or tuple(i for i,x in P)!=tuple(sorted({i for i,x in P}))or any(type(i)is not int or not 0<=i<size or x<=0 for i,x in P)or sum(x for i,x in P)!=1:raise ValueError("actual positive normalized support, zeros omitted")
    return P

@dataclass(frozen=True)
class Quantization:
    state:State
    spread:F # exact max/min of raw coordinate ratios
    lower:F # certified normalized q_i/p_i >= lower
    upper:F # certified normalized q_i/p_i <= upper
    optimal:bool # completed all m-bit projective gauges, NOT min wire
    visits:int

def quantize(size,p,m,L,*,optimal=False,exact_density=False):
    P=_support(size,p);A=Arena(L);B0=Arena(L);W=[];R=[];n=len(P);steps=0;complete=False
    def cell(a,e,v):return 5+pbytes((v,v))+(a.bit_length()+e.bit_length()+7)//8
    try:
        for i,x in P:
            guard(L,x);a,e=_up(x,m,L);v=_ratio(a,e,x,L);L.charge();A.add(cell(a,e,v));W.append((i,a,e));R.append(v)
        lo,hi=min(R),max(R);bestR=hi/lo;guard(L,bestR)
        B0.add(sum(cell(a,e,v)for (i,a,e),v in zip(W,R)));best=tuple(W);bestv=tuple(R)
        if optimal:
            # One event per coordinate value crossing. Both min and
            # max raw ratios nondecreasing; common scale by 2 invariant.
            try:
                A.add(3*n+sum(pbytes((v,v))for v in R));H=[(v,i)for i,v in enumerate(R)];heapify(H)
                while H and H[0][0]<2:
                    l=H[0][0];q=hi/l;guard(L,q);L.charge();steps+=1
                    if q<bestR:
                        A0=Arena(L)
                        try:
                            A0.add(sum(cell(a,e,v)for (i,a,e),v in zip(W,R)));B=tuple(W);V=tuple(R)
                            best,bestv,bestR=B,V,q
                            B0.close();B0=A0;A0=None
                        finally:
                            if A0 is not None:A0.close()
                    # At exact breakpoint w remains current; advance
                    # ALL equal min ratios only for subsequent cells.
                    while H and H[0][0]==l:
                        v,j=heappop(H);i,a,e=W[j];old=cell(a,e,v)+pbytes((v,v));a,e=_next(a,e,m);z=_ratio(a,e,P[j][1],L);L.charge()
                        d=cell(a,e,z)+pbytes((z,z))-old;A.add(max(0,d))
                        W[j]=(i,a,e);R[j]=z;heappush(H,(z,j));hi=max(hi,z)
                        if d<0:A.drop(-d)
                complete=True
            except (Refused,MemoryError):pass # retain prior verified incumbent
        state=State.make(size,m,best);low=1/bestR;high=bestR
        if exact_density:
            # Actual raw ratios and normalized p give exact common
            # gauge; optional tighter dominance, independent of state
            # integer-expansion route.
            try:
                L.charge(n);z=F(0)
                for (i,x),v in zip(P,bestv):
                    z+=x*v;guard(L,z)
                a=min(bestv)/z;b=max(bestv)/z;guard(L,a,b);low,high=a,b
            except (Refused,MemoryError):pass
        return Quantization(state,bestR,low,high,complete,steps)
    finally:B0.close();A.close()

def guaranteed_mantissa(max_spread,L):
    """Least width guaranteed by upward relative rounding bound.
    No training-data precision threshold or minimum posterior mass."""
    r=f(max_spread)
    if r<=1:raise ValueError("strict allowed projective spread")
    m=1
    while F(1,1<<(m-1))>r-1:
        L.charge();m+=1
        if L.bits is not None and m>L.bits:raise Refused("actual admissible mantissa width")
    return m

def birkhoff_bound(rows,L,*,refine=False):
    """Actual positive joint observed kernel matrix on common
    input/output support. Zero entries (within union output support)
    use safe coefficient1. No invented mixing constant.
    """
    A=tuple(tuple(map(f,r))for r in rows)
    if not A or not A[0]or any(len(r)!=len(A[0])or min(r)<0 for r in A)or any(not sum(r)for r in A):raise ValueError("actual nonnegative nonzero observed instrument rows")
    J=tuple(j for j in range(len(A[0]))if any(r[j]for r in A));lo=min(r[j]for r in A for j in J);hi=max(r[j]for r in A for j in J);L.charge(len(A)*len(A[0]))
    if not lo:return F(1)
    if len(J)==1 or len(A)==1:return F(0)
    v=hi/lo;guard(L,v);t=(v-1)/(v+1)
    if not refine:return t
    # Same exact cross-ratio via min/max pairwise row ratios;
    # optional refine never weakens earlier valid bound.
    try:
        K=F(1)
        for i,r in enumerate(A):
            for j0 in range(i):
                s=A[j0]
                X=tuple(r[j]/s[j]for j in J);guard(L,*X);L.charge(len(J));K=max(K,max(X)/min(X))
        # sqrt(n/d)=sqrt(n*d)/d. Integer ceil gives valid
        # rational upper (not exact irrational coefficient).
        n,d=K.numerator,K.denominator
        if L.bits is not None and n.bit_length()+d.bit_length()>L.bits:return t
        z=n*d;q=isqrt(z);q+=q*q<z;h=F(q,d);guard(L,h)
        return min(t,(h-1)/(h+1))
    except (Refused,MemoryError):return t

class CopylessError:
    """Actual common-kernel projective local-error certificate.
    All retained full-domain block pairs use common support; exact
    product belief and one selected joint output. No dependency split,
    no approximate-kernel policy changes. Quantizations are causal
    same-support replacements of the approximate exact posterior.
    """
    def __init__(self,L,blocks=(),bits=35,*,owner_certified=False):
        if owner_certified is not True or type(bits)is not int or bits<1:raise ValueError("actual same all-history typed instrument/control certificate")
        self.L=L;self.bits=bits;self.R={};self.A=Arena(L);self.lo=self.hi=0;self.events=self.rounds=0;self.closed=False
        try:
            for i in blocks:self.birth(i)
        except BaseException:self.close();raise
    def close(self):
        if not self.closed:self.closed=True;self.A.close();self.R.clear()
    def _put(self,i,r):
        if self.closed or type(i)is not int or i<0 or i in self.R or r<1:raise ValueError("actual fresh physical error block")
        n=2+pbytes((r,r));self.A.add(n)
        try:self.R[i]=r
        except BaseException:self.A.drop(n);self.close();raise
    def birth(self,i):self._put(i,F(1))
    def retire(self,i):
        r=self.R.pop(i);self.A.drop(2+pbytes((r,r)))
    def transition(self,ports,new,tau,*,owner_certified=False):
        if self.closed or not owner_certified:raise ValueError("actual common selected proper instrument and contraction certificate")
        P=tuple(ports);t=f(tau)
        if len(set(P))!=len(P)or any(i not in self.R for i in P)or type(new)is not int or new<0 or new in self.R or not 0<=t<=1:raise ValueError("actual distinct copyless consumed blocks and fresh result")
        r=F(1)
        for i in P:r*=self.R[i];guard(self.L,r);self.L.charge()
        # Hilbert log distance d_out<=tau log(r). Concavity
        # r^tau<=1+tau*(r-1) gives wholly rational upper.
        z=1+t*(r-1);guard(self.L,z);self._put(new,z)
        for i in P:self.retire(i)
        self.events+=1
        return r # pre-observation likelihood ratio in [1/r,r]
    def round(self,i,Q,*,owner_certified=False):
        if self.closed or not owner_certified or not isinstance(Q,Quantization)or i not in self.R or not 0<Q.lower<=1<=Q.upper or Q.spread<1:raise ValueError("actual certified causal same-support quantization")
        a=self.R[i];b=a*Q.spread;guard(self.L,b)
        dl,dh=ticks(Q.lower,self.bits)[0],ticks(Q.upper,self.bits)[1]
        d=pbytes((b,b))-pbytes((a,a));self.A.add(max(0,d));self.R[i]=b
        if d<0:self.A.drop(-d)
        self.lo+=dl;self.hi+=dh;self.rounds+=1
    def whole_relative_ticks(self):
        """Pointwise whole future raw log ratio of actual quantized
        causal model to same model without rounding. Hybrid switch
        proof; no per-symbol error sum double-counted."""
        return self.lo,self.hi
