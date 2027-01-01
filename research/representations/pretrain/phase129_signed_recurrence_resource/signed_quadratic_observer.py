"""Exact signed deterministic operation state with proper quadratic readout.

No quantum hardware, no raw/corpus, no new model checkpoint tag.
This is a pure typed operation/readout reference; installed complete
CP must pay actual parameter cells, program, formats, allocator and
state ABI. Existing general causal compiler is the update authority.
All-use readout-only edit uses exact square expansion and directed
old-probability endpoints, not a gradient or latent output cursor.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from numbers import Rational
from math import gcd,lcm
from types import MappingProxyType
from causal_native_package import u
from causal_partial_action import vw
from predictive_state_operations import Refused,ticks
from role_binder_fit import _bounds

def charge(W,n=1,r=0,k='signed_operation'):
    if W is not None:W.charge(n,r,k)

def exact(x):
    if isinstance(x,bool)or not isinstance(x,Rational):raise ValueError('actual exact rational')
    return F(x)

def canonical(x,W=None):
    """Primitive signed integer projective representative, including
    explicit zero. Rational homogeneous scalings are free only in
    this normalized readout/linear-state interface."""
    a=tuple(x)
    if any(type(v)is not int for v in a):raise ValueError('actual signed integer state')
    g=0
    for v in a:
        charge(W,1,len(a),'actual_projective_gcd');g=gcd(g,abs(v))
    if not g:return a
    if next(v for v in a if v)<0:g=-g
    return tuple(v//g for v in a)

def rational_vector(x,W=None):
    a=tuple(map(exact,x));d=1
    for v in a:
        charge(W,1,len(a),'actual_projective_denominator');d=lcm(d,v.denominator)
    return canonical(tuple(v.numerator*(d//v.denominator)for v in a),W)

def _row(a,n):
    z=tuple((i,v)for i,v in a)
    if any(type(i)is not int or not 0<=i<n or type(v)is not int or not v for i,v in z)or tuple(i for i,v in z)!=tuple(sorted(set(i for i,v in z))):raise ValueError('actual canonical signed sparse row')
    return z

def dot(row,x,W=None):
    z=0
    for i,v in row:charge(W,1,len(row),'actual_signed_dot');z+=v*x[i]
    return z

def dense(row,n):
    D=dict(row);return tuple(F(D.get(i,0))for i in range(n))

@dataclass(frozen=True)
class Op:
    """One actual homogeneous sparse integer map. Scaling all rows by
    the same nonzero integer is projectively neutral. Clearing one
    common denominator, NOT independently each row, is legal.
    """
    n:int
    rows:tuple
    def __post_init__(self):
        if type(self.n)is not int or self.n<1:raise ValueError('actual state width')
        R=tuple(_row(a,self.n)for a in self.rows)
        if len(R)!=self.n:raise ValueError('actual endomorphism')
        object.__setattr__(self,'rows',R)
    @classmethod
    def from_rational(cls,R,W=None):
        R=tuple(tuple(map(exact,a))for a in R);n=len(R)
        if not n or any(len(a)!=n for a in R):raise ValueError('actual homogeneous operation')
        d=1
        for a in R:
            for v in a:charge(W,1,n*n,'actual_operator_common_denominator');d=lcm(d,v.denominator)
        z=canonical(tuple(v.numerator*(d//v.denominator)for a in R for v in a),W)
        return cls(n,tuple(tuple((j,z[i*n+j])for j in range(n)if z[i*n+j])for i in range(n)))
    def apply(self,x,W=None,bit_cap=None):
        if len(x)!=self.n or any(type(v)is not int for v in x):raise ValueError('actual signed state')
        y=canonical(tuple(dot(a,x,W)for a in self.rows),W)
        if bit_cap is not None and sum(1+abs(v).bit_length()for v in y)>bit_cap:raise Refused('actual exact projective state bit cap')
        return y
    def then(self,B,W=None):
        """Actual chronological composition, potentially densifying.
        Compile only when full cost pays; direct sequence exact fallback."""
        if B.n!=self.n:raise ValueError('actual same state ABI')
        R=[]
        for b in B.rows:
            C={}
            for j,y in b:
                for i,x in self.rows[j]:
                    charge(W,1,len(C)+sum(map(len,R)),'actual_signed_operator_compose')
                    C[i]=C.get(i,0)+x*y
            R.append(tuple((i,x)for i,x in sorted(C.items())if x))
        # Global scalar content normalization without dense temporary.
        g=0;first=0
        for a in R:
            for i,v in a:
                if not first:first=v
                g=gcd(g,abs(v));charge(W,1,sum(map(len,R)),'actual_signed_operator_content')
        if first<0:g=-g
        if g and g!=1:R=[tuple((i,v//g)for i,v in a)for a in R]
        return Op(self.n,tuple(R))
    def parameter_payload(self):
        """Existing canonical vector payload codec (not full CP)."""
        return u(self.n)+b''.join(vw(dense(a,self.n))for a in self.rows)

@dataclass(frozen=True)
class Readout:
    """Sparse actual signed linear factors per emitted byte. Squares
    form nonnegative tickets; normalization is by all actual output
    tickets. Homogeneous state scale cancels. All-zero -> old law."""
    n:int
    rows:tuple # (actual output index, tuple of signed sparse row factors)
    alphabet:int=256
    def __post_init__(self):
        if type(self.n)is not int or self.n<1 or type(self.alphabet)is not int or self.alphabet<2:raise ValueError('actual readout ABI')
        R=tuple((c,tuple(_row(x,self.n)for x in A))for c,A in self.rows)
        if any(type(c)is not int or not 0<=c<self.alphabet or not A for c,A in R)or tuple(c for c,A in R)!=tuple(sorted(set(c for c,A in R))):raise ValueError('actual canonical output factor bank')
        object.__setattr__(self,'rows',R)
    def tickets(self,x,W=None):
        if len(x)!=self.n or any(type(v)is not int for v in x):raise ValueError('actual signed state')
        V={}
        for c,A in self.rows:
            z=0
            for a in A:
                q=dot(a,x,W);charge(W,1,len(V),'actual_signed_square');z+=q*q
            if z:V[c]=z
        return V,sum(V.values())
    def parameter_payload(self):
        return u(self.n)+u(self.alphabet)+u(len(self.rows))+b''.join(u(c)+u(len(A))+b''.join(vw(dense(a,self.n))for a in A)for c,A in self.rows)
    def law(self,x,base,alpha,W=None):
        B=tuple(map(exact,base));a=exact(alpha)
        if len(B)!=self.alphabet or any(p<=0 for p in B)or sum(B)!=1 or not 0<=a<1:raise ValueError('actual positive proper reserve')
        if not a:return B
        V,Z=self.tickets(x,W)
        if not Z:return B
        return tuple((1-a)*p+a*F(V.get(c,0),Z)for c,p in enumerate(B))

@dataclass(frozen=True)
class Algebra:
    """Pure causal finite offered operation bank; action dispatch
    already observed externally, not inferred from actual target.
    Every state continues, output is a proper full byte law.
    """
    initial:tuple
    ops:tuple # actual (label,Op)
    readout:Readout
    def __post_init__(self):
        x=canonical(self.initial);A=tuple(self.ops);n=len(x)
        if not isinstance(self.readout,Readout)or self.readout.n!=n or any(type(k)is not bytes or not isinstance(T,Op)or T.n!=n for k,T in A)or tuple(k for k,T in A)!=tuple(sorted(set(k for k,T in A))):raise ValueError('actual signed causal algebra')
        object.__setattr__(self,'initial',x);object.__setattr__(self,'ops',A);object.__setattr__(self,'_D',MappingProxyType(dict(A)))
    def step(self,x,label,W=None,bit_cap=None):
        # Actual undeclared action interface defined as identity,
        # not an unpriced prediction or latent branch.
        if type(label)is not bytes or len(x)!=self.readout.n or any(type(v)is not int for v in x):raise ValueError('actual signed operation argument')
        T=self._D.get(label)
        if T is not None:return T.apply(x,W,bit_cap)
        y=canonical(x,W)
        if bit_cap is not None and sum(1+abs(v).bit_length()for v in y)>bit_cap:raise Refused('actual exact projective state bit cap')
        return y
    def law(self,x,base,alpha,W=None):return self.readout.law(x,base,alpha,W)

def delta_ticket(amplitude,feature,delta):
    """One actual tied coefficient replacement by old+delta."""
    if any(type(x)is not int for x in(amplitude,feature,delta)):raise ValueError('actual signed coefficients/state')
    d=delta*feature
    return 2*amplitude*d+d*d

def _affine(y,Z,alpha):
    if type(y)is not int or type(Z)is not int or not 0<=y<=Z:raise ValueError('actual nonnegative target/total tickets')
    return (F(1),F(0))if Z==0 else(1-alpha,alpha*F(y,Z))

def ratio_interval(p,old_y,old_Z,new_y,new_Z,alpha):
    """Actual old/new proper law ratio for SAME base target with
    outward positive endpoints. Positive linear fractional function
    is monotone or constant, so endpoint extrema are exact.
    """
    a=exact(alpha)
    if not 0<=a<1:raise ValueError('actual reserve gate')
    l,h=_bounds(p);c,d=_affine(old_y,old_Z,a);e,f=_affine(new_y,new_Z,a)
    A=(e*l+f)/(c*l+d);B=(e*h+f)/(c*h+d)
    return min(A,B),max(A,B)

@dataclass(frozen=True)
class EditUse:
    p:object # actual frozen old BASE target p or directed packet key
    target:int
    numerator:int # actual old algebraic ticket for observed target
    total:int # sum over every actual output
    amplitude:int # actual selected factor dot from old readout
    feature:int # actual signed selected coordinate
    count:int=1

def edit_score(uses,c,delta,alpha,bits,W=None):
    """Streaming exact all-use score of one TIED signed readout
    coefficient change, conditional on same causal state trajectory.
    Inputs are actual read-only state-dependent sufficient records.
    If update/dispatch depends on readout, use general causal replay.
    No optimized parameter selection or stochastic innovation scan.
    """
    if type(c)is not int or c<0 or type(delta)is not int or type(bits)is not int or bits<2:raise ValueError('actual edit score geometry')
    lo=hi=0
    for u0 in uses:
        if not isinstance(u0,EditUse)or type(u0.count)is not int or u0.count<1:raise ValueError('actual all-use records')
        charge(W,1,0,'actual_signed_tied_readout_edit')
        d=delta_ticket(u0.amplitude,u0.feature,delta);z=u0.total+d;y=u0.numerator+(d if c==u0.target else 0)
        l,h=ratio_interval(u0.p,u0.numerator,u0.total,y,z,alpha)
        lo+=u0.count*ticks(l,bits)[0];hi+=u0.count*ticks(h,bits)[1]
    return lo,hi
