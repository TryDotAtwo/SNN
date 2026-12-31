"""Horizon-independent finite-grid approximation of a proper signed
Lorentz predictor under an explicit **complete stopped raw law TV**
contract. This does NOT certify arbitrarily rare next-prefix conditional
laws or unbounded streaming. No hidden exact shadow state."""
from fractions import Fraction as F
from math import isqrt,prod,lcm
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_signed_cone_deploy_20261231 as D
import pretrain_native_relative_kernel_20261231 as W

def two(k):return F(2)**k
def ceil_log2(x):
    if x<=0:raise ValueError('positive magnitude')
    n,d=x.numerator,x.denominator;k=n.bit_length()-d.bit_length()
    return k+int(x>two(k))
def sqrt_up(x):
    if x<0:raise ValueError('nonnegative squared norm')
    if not x:return F(0)
    a,b=isqrt(x.numerator),isqrt(x.denominator)
    if a*a==x.numerator and b*b==x.denominator:return F(a,b)
    return two((ceil_log2(x)+1)//2)
def sqrt_floor(x):
    if x<0:raise ValueError('nonnegative squared magnitude')
    return isqrt(x.numerator//x.denominator)
def nearest(x):
    n,d=x.numerator,x.denominator;a,b=divmod(n,d)
    return a+int(2*b>=d)
def dyadic_exponent(z):
    p=0
    for x in z:
        d=x.denominator
        if d&(d-1):return None
        p=max(p,d.bit_length()-1)
    # Nonnegative exponent sufficient, not claimed exact coarsest for
    # integers (p=0 may be stronger than needed).
    return p

class Profile:
    """One certified dyadic grid, physical fixed-width bit lanes or
    mixed radix chosen by actual whole-byte payload. Exact quantizer
    tries nearest first; inward shrink fallback always valid."""
    def __init__(self,cone,delta,alpha,H,E,p_min=None):
        self.cone=cone;self.delta=C.f(delta);n=cone.d-1
        if not 0<self.delta<=1 or H<1 or E<0 or self.delta*E>=1:raise ValueError('grid drift parameters')
        self.H=H;self.E=E;self.drift=1-self.delta*E;self.steps=H/self.drift
        self.grid_sum=sum((abs(x) for row in cone.G for x in row),F(0))
        p=0 if not n else (ceil_log2(self.grid_sum/(self.delta*self.delta*cone.H))+1)//2
        if p_min is not None:p=max(p,p_min)
        self.p=p;self.q=two(-p)
        if self.q*self.q*self.grid_sum>self.delta*self.delta*cone.H:raise ArithmeticError('grid precision certificate')
        self.M=tuple(sqrt_floor(cone.H*cone.GI[i][i]/(self.q*self.q)) for i in range(n))
        self.radix=tuple(2*m+1 for m in self.M);self.width=tuple((z-1).bit_length() for z in self.radix)
        self.fixed_bits=sum(self.width);self.mixed_bits=(prod(self.radix)-1).bit_length()
        fb=(self.fixed_bits+7)//8;mb=(self.mixed_bits+7)//8
        self.mode='mixed_radix' if mb<fb else 'bit_lanes'
        self.bits=self.mixed_bits if self.mode=='mixed_radix' else self.fixed_bits;self.bytes=(self.bits+7)//8
        self.initial=self.quantize(alpha[1:]);qz=tuple(x*self.q for x in self.initial)
        self.initial_error2=C.qform(cone.G,C.sub(qz,alpha[1:]))/cone.H
        self.initial_error=min(self.delta,sqrt_up(self.initial_error2))
        self.TV=(self.initial_error+self.delta*(self.steps-1))/2
    def quantize(self,z):
        cone=self.cone;z=C.vec(z)
        if not cone.contains((F(1),)+z):raise ValueError('input normalized cone state')
        x=tuple(nearest(v/self.q) for v in z)
        def y(x):return tuple(v*self.q for v in x)
        if not cone.contains((F(1),)+y(x)):
            x=tuple(nearest((1-self.delta/2)*v/self.q) for v in z)
        if not cone.contains((F(1),)+y(x)) or C.qform(cone.G,C.sub(y(x),z))>self.delta*self.delta*cone.H or any(abs(v)>m for v,m in zip(x,self.M)):raise ArithmeticError('inward grid projection certificate')
        return x
    def encode(self,x):
        if len(x)!=len(self.M) or any(type(v)is not int or abs(v)>m for v,m in zip(x,self.M)):raise ValueError('grid indices')
        z=0;stride=1
        for v,m,r,b in zip(x,self.M,self.radix,self.width):
            z+=(v+m)*stride;stride*=r if self.mode=='mixed_radix' else 1<<b
        return z.to_bytes(self.bytes,'little')
    def decode(self,w):
        if len(w)!=self.bytes:raise ValueError('grid payload width')
        z=int.from_bytes(w,'little');x=[]
        for m,r,b in zip(self.M,self.radix,self.width):
            stride=r if self.mode=='mixed_radix' else 1<<b
            z,v=divmod(z,stride)
            if v>=r:raise ValueError('unused grid code')
            x.append(v-m)
        if z or not self.cone.contains((F(1),)+tuple(v*self.q for v in x)):raise ValueError('grid state outside cone')
        return tuple(x)
    def report(self):return dict(delta=self.delta,grid_exponent=self.p,grid_spacing=self.q,component_max_indices=self.M,
        lane_bits=self.width,fixed_lane_bits=self.fixed_bits,mixed_radix_bits=self.mixed_bits,encoding=self.mode,payload_bits=self.bits,payload_bytes=self.bytes,
        drift=self.drift,expected_steps_upper=self.steps,initial_error2=self.initial_error2,initial_error_upper=self.initial_error,
        complete_law_TV_upper=self.TV)

class Plan:
    """Explicit requested whole-output TV. Analytic candidate from
    uniform initial rounding and a matched stronger exact-initial
    dyadic branch when representable; compare actual payload bytes.
    No arbitrary tested horizon or empirical error threshold."""
    def __init__(self,M,cert,epsilon):
        t=perf_counter()
        if cert.M is not M or not cert.ok:raise ValueError('proper cone certificate')
        eps=C.f(epsilon)
        if not 0<eps<1:raise ValueError('explicit positive TV <1; use exact reader for zero')
        self.M=M;self.cert=cert;self.eps=eps;cone=M.C
        h=cert.h if cert.h is not None else C.scale(cone.xi,1/cert.margin)
        if not M.validate_potential(h):raise ArithmeticError('proper drift witness')
        # Only spatial, mass-zero quantization errors can affect h.
        E=sqrt_up(cone.H*C.qform(cone.GI,h[1:]));H=h[0]+E
        self.h=h;self.H=H;self.E=E
        d=min(F(1),2*eps/(H+2*eps*E))
        V=[('generic_initial',Profile(cone,d,M.alpha,H,E))]
        # If alpha has dyadic spatial coordinates, a grid with p>=p_init
        # has exact initial state. Conservative rational sufficient root
        # of d*(H−1+d E)/(1−d E) <= 2 eps, use d²<=d.
        p0=dyadic_exponent(M.alpha[1:])
        if p0 is not None:
            den=H-1+(1+2*eps)*E
            e=min(F(1),2*eps/den) if den else F(1)
            V.append(('exact_initial',Profile(cone,e,M.alpha,H,E,p0)))
        if any(q.TV>eps for _,q in V):raise ArithmeticError('global complete-law TV certificate')
        self.candidates=tuple(V);self.route,self.profile=min(V,key=lambda z:(z[1].bytes,z[1].bits,z[1].TV,z[0]))
        self.seconds=perf_counter()-t
    def report(self):
        return dict(requested_TV=self.eps,proper_potential=self.h,normalized_potential_upper=self.H,mass_zero_error_sensitivity_upper=self.E,
            route=self.route,selected=self.profile.report(),candidates=tuple((k,q.report()) for k,q in self.candidates),seconds=self.seconds)

class Reader:
    """Physical predictive state is fixed grid-code bytes; every raw
    decision uses exact rational probabilities at that stored state.
    Finite rounded model itself is proper by drift, but not exact old law."""
    def __init__(self,P):
        self.P=P;self.M=P.M;self.S=P.profile;self.T=tuple(D.integer_operator(T) for T in self.M.T)
        self.state=self.S.encode(self.S.initial);self.t=0;self.multiplies=0;self.adds=0;self.read_ops=0;self.quantizations=0;self.peak_temp_bits=0
    def reset(self):self.state=self.S.encode(self.S.initial);self.t=0
    def x(self):
        v=self.S.decode(self.state);q=self.S.q
        return (q.denominator,)+tuple(a*q.numerator for a in v)
    def law(self):
        x=self.x();p=tuple(c*F(sum(v*r[0] for v,r in zip(x,A)),x[0]) for A,c in self.T)
        self.read_ops+=2*len(x)*len(p);a=p+(1-sum(p,F(0)),)
        if any(v<0 for v in a):raise ArithmeticError('certificate violation')
        return a
    def step(self,b):
        i=self.M.at[b];A,c=self.T[i];x=self.x();y=D.mul(x,A)
        self.multiplies+=len(x)**2;self.adds+=len(x)**2
        p=c*F(y[0],x[0])
        if p<=0:raise ValueError('zero probability')
        self.peak_temp_bits=max(self.peak_temp_bits,sum(abs(v).bit_length()+int(v<0) for v in y))
        z=tuple(F(v,y[0]) for v in y[1:]);self.state=self.S.encode(self.S.quantize(z));self.quantizations+=1;self.t+=1
        return p
    def draw(self,randbelow):
        # Caller supplies an unbiased uniform integer in [0,N).
        p=self.law();d=lcm(*(v.denominator for v in p));r=randbelow(d)
        if type(r)is not int or not 0<=r<d:raise ValueError('unbiased integer sampler ABI')
        for i,v in enumerate(p):
            n=int(v*d)
            if r<n:
                if i==len(self.M.A):return None
                b=self.M.A[i];self.step(b);return b
            r-=n
        raise ArithmeticError('normalized categorical tickets')
    def complete(self,w):
        self.reset();v=F(1)
        for b in w:v*=self.step(b)
        return v*self.law()[-1]
    def restore(self,w):
        self.S.decode(w);self.state=w
    def report(self):
        q=self.S.q;x=(q.denominator,)+tuple(m*q.numerator for m in self.S.M)
        self.max_matvec_bits=max((sum(max(1,sum(abs(A[i][j])*u for i,u in enumerate(x)).bit_length())+1 for j in range(len(x))) for A,c in self.T),default=0)
        return dict(state_payload_bytes=len(self.state),state_payload_bits=self.S.bits,ticks_since_reset=self.t,
            named_integer_multiply=self.multiplies,named_integer_add=self.adds,read_integer_ops=self.read_ops,
            quantizations=self.quantizations,peak_completed_integer_matvec_bits=self.peak_temp_bits,all_grid_completed_matvec_bits_upper=self.max_matvec_bits)

def pack(P):
    w=D.pack(P.M,P.cert)
    return b'SGQ1'+W.uint(len(w))+w+D.rat(P.eps)
def unpack(w):
    r=W.Reader(w)
    if r.get(4)!=b'SGQ1':raise ValueError('wire')
    M,cert=D.unpack(r.get(r.u()));eps=D.read_rat(r);P=Plan(M,cert,eps)
    if r.i!=len(w) or pack(P)!=w:raise ValueError('canonical')
    return P
