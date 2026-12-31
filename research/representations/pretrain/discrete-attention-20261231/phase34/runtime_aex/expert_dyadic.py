"""Outward positive floating intervals, bounded mantissa with explicit exponent.
No transcendental or host floating-point correctness dependency.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import Counter

@dataclass(frozen=True)
class D:
    m:int
    e:int
    def __post_init__(self):assert self.m>=0
    def cmp(self,v):
        if not self.m:return 0 if not v.m else -1
        if not v.m:return 1
        a=self.m.bit_length()+self.e;b=v.m.bit_length()+v.e
        if a!=b:return 1 if a>b else -1
        # With equal top-bit exponents the shift is bounded by mantissa widths.
        e=min(self.e,v.e);u=self.m<<(self.e-e);w=v.m<<(v.e-e)
        return (u>w)-(u<w)
    def __lt__(self,v):return self.cmp(v)<0
    def __le__(self,v):return self.cmp(v)<=0
    def __gt__(self,v):return self.cmp(v)>0
    def __ge__(self,v):return self.cmp(v)>=0
    def __eq__(self,v):return isinstance(v,D)and self.cmp(v)==0
    def value(self):
        """Small verification only; not used on huge exponents in hot path."""
        return F(self.m)*F(2)**self.e
    def __hash__(self):
        # Unique odd-mantissa representative.
        if not self.m:return hash((0,0))
        s=(self.m&-self.m).bit_length()-1
        return hash((self.m>>s,self.e+s))
Z=D(0,0);O=D(1,0)
@dataclass(frozen=True)
class Box:
    lo:D
    hi:D
    def __post_init__(self):assert self.lo<=self.hi
    def point(self):return self.lo==self.hi
    def contains(self,x):
        """Control helper; materializes exact endpoints."""
        return self.lo.value()<=x<=self.hi.value()

def shift_round(m,k,up):
    assert m>=0 and k>=0
    if not k:return m
    if k>=m.bit_length():return int(up and bool(m))
    a=m>>k
    return a+int(up and (a<<k)!=m)

def norm(m,e,p,up):
    assert p>=2 and m>=0
    if not m:return Z
    k=m.bit_length()-p
    if k>0:
        m=shift_round(m,k,up);e+=k
        if m.bit_length()>p:m>>=1;e+=1
    elif k<0:m<<=-k;e+=k
    assert m.bit_length()==p
    return D(m,e)

def fraction_endpoint(x,p,up):
    x=F(x);assert x>=0
    if not x:return Z
    n,d=x.numerator,x.denominator
    k=n.bit_length()-d.bit_length()
    if k>=0:
        if n < (d<<k):k-=1
    else:
        if (n<<(-k))<d:k-=1
    e=k-p+1
    if e<0:n<<=-e
    elif e>0:d<<=e
    m,r=divmod(n,d);m+=int(up and r!=0)
    return norm(m,e,p,up)

def add_end(a,b,p,up):
    if not a.m:return norm(b.m,b.e,p,up)
    if not b.m:return norm(a.m,a.e,p,up)
    # Inputs may have different mantissa widths. First safely round to p.
    a=norm(a.m,a.e,p,up);b=norm(b.m,b.e,p,up)
    e=max(a.e,b.e)
    m=shift_round(a.m,e-a.e,up)+shift_round(b.m,e-b.e,up)
    return norm(m,e,p,up)
def mul_end(a,b,p,up):
    a=norm(a.m,a.e,p,up);b=norm(b.m,b.e,p,up)
    return norm(a.m*b.m,a.e+b.e,p,up)
def div_end(a,b,p,up):
    assert b.m>0
    if not a.m:return Z
    # Endpoint rounding of exact small mantissa ratio, exponent separate.
    v=fraction_endpoint(F(a.m,b.m),p,up)
    return D(v.m,v.e+a.e-b.e)
class Limit(Exception):pass
class Arithmetic:
    def __init__(self,p,bitwork_cap=None):
        assert isinstance(p,int)and p>=2
        self.p=p;self.cap=bitwork_cap;self.log=Counter()
        self.zero=Box(Z,Z);self.one=Box(O,O)
    def charge(self,key,n=1):
        # Abstract schoolbook-width operation count; not physical timing.
        w=n*self.p*self.p
        if self.cap is not None and self.log['bitwork']+w>self.cap:
            self.log['refused_bitwork']+=w;raise Limit
        self.log['bitwork']+=w;self.log[key]+=n
    def exact(self,x):
        self.charge('rational_conversions');x=F(x)
        self.log['largest_input_bits']=max(self.log['largest_input_bits'],x.numerator.bit_length(),x.denominator.bit_length())
        return Box(fraction_endpoint(x,self.p,False),fraction_endpoint(x,self.p,True))
    def cast(self,v):
        return Box(norm(v.lo.m,v.lo.e,self.p,False),norm(v.hi.m,v.hi.e,self.p,True))
    def add(self,a,b):
        self.charge('positive_additions')
        return Box(add_end(a.lo,b.lo,self.p,False),add_end(a.hi,b.hi,self.p,True))
    def mul(self,a,b):
        self.charge('positive_products')
        return Box(mul_end(a.lo,b.lo,self.p,False),mul_end(a.hi,b.hi,self.p,True))
    def div(self,a,b):
        assert b.lo.m>0
        self.charge('positive_divisions')
        return Box(div_end(a.lo,b.hi,self.p,False),div_end(a.hi,b.lo,self.p,True))
    def power(self,a,n):
        assert isinstance(n,int)and n>=0
        z=self.one
        while n:
            if n&1:z=self.mul(z,a)
            n>>=1
            if n:a=self.mul(a,a)
        return z
    def sum(self,S):
        z=self.zero
        for v in S:z=self.add(z,v)
        return z
    def product(self,S):
        z=self.one
        for v in S:z=self.mul(z,v)
        return z
    def width(self,a):
        if not a.lo.m:return None
        return self.div(Box(a.hi,a.hi),Box(a.lo,a.lo)).hi

def intersection(a,b):
    return Box(max(a.lo,b.lo),min(a.hi,b.hi))

def compare_positive(a,b):
    """Strict signed comparison; None unresolved (not a false tie)."""
    if a.lo>b.hi:return 1
    if a.hi<b.lo:return -1
    if a.point()and b.point()and a.lo==b.lo:return 0
    return None

