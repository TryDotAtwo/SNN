"""Exact proper BOP1 old-law nesting and immutable same-mask source
view. No relabeling bare DGR scores as corrected. Actual original
reader advances once, public event/leaf semantics unchanged.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from struct import Struct
from predictive_state_operations import Refused,ticks
from causal_native_package import index
from role_old_law import old_definition,dyadic
from broad_public_odds_pair import PairLeafModel

def pair(x):
    a,b=x
    a=dyadic(a)if isinstance(a,tuple)else F(a);b=dyadic(b)if isinstance(b,tuple)else F(b)
    if not 0<=a<=min(F(1),b):raise ValueError("actual directed nonnegative old mass")
    return a,min(F(1),b)
def corrected_mass(q,r):
    """Exact monotone directed odds correction for same actual set."""
    a,b=map(F,q);r=F(r)
    if not 0<=a<=b<=1 or r<=0:raise ValueError("actual old set mass/positive odds")
    def f(x):return r*x/(1+(r-1)*x)
    return f(a),f(b)
def ratio_bounds(q,r,inside):
    a,b=map(F,q);r=F(r)
    if not 0<=a<=b<=1 or r<=0:raise ValueError("actual old group odds")
    c=r if inside else F(1);x=c/(1+(r-1)*a);y=c/(1+(r-1)*b)
    return min(x,y),max(x,y)

@dataclass(frozen=True)
class Definition:
    cp:bytes
    inner:object
    model:PairLeafModel
    kind:str="bop"
    @property
    def public(self):return self.inner.public
    @property
    def base_cp(self):return self.inner.base_cp
    def reader(self,resources=None):return Reader(self,resources)

def definition(cp):
    if cp.startswith(b'ROP1'):
        from remote_odds_model import RemoteOdds
        M=RemoteOdds.read(cp);kind='rop'
    else:M=PairLeafModel.read(cp);kind='bop'
    D=old_definition(M.old)
    if M.base.cp!=D.base_cp or M.wire()!=cp:raise ValueError("actual nested old proper odds CP identity")
    return Definition(cp,D,M,kind)

class Reader:
    """Exact generic full-row route, or directed full-row enclosure.
    Native aggregate set query is optional future acceleration; no
    claim of 256-free actual old mass in this fallback. Public old
    predictor and BOP local clock committed once per observed byte.
    """
    def __init__(self,D,resources=None):
        self.D=D;self.inner=D.inner.reader(resources);self.control=D.model.reader();self.exact=self.inner.exact
        self.mask=D.model.mask;self.members=tuple(y for y in range(256)if self.mask>>y&1);self.other=tuple(y for y in range(256)if not self.mask>>y&1)
        self.cap=getattr(resources,"bit_cap",None)
        if self.cap is None and resources is not None:self.cap=8*resources.memory
        if self.cap is not None and (type(self.cap)is not int or self.cap<1):self.inner.close();raise ValueError("actual positive odds rational cap")
        self.max_bits=0;self.reset()
    def reset(self):
        self.inner.reset();self.control.reset();self.cache=None;self.failed=False
    def check(self):
        if self.failed:raise RuntimeError("actual nested BOP observer invalid, reset/replay")
    def checked(self,x):
        x=F(x);k=max(abs(x.numerator).bit_length(),x.denominator.bit_length())
        if self.cap is not None and k>self.cap:raise Refused("actual nested odds rational limb cap")
        self.max_bits=max(self.max_bits,k);return x
    def imul(self,a,b):
        if self.cap is not None and a and b and abs(a).bit_length()+abs(b).bit_length()>self.cap+1:raise Refused("actual nested odds product limb cap")
        x=a*b
        if self.cap is not None and abs(x).bit_length()>self.cap:raise Refused("actual nested odds integer cap")
        return x
    def add(self,a,b):
        a,b=self.checked(a),self.checked(b);g=gcd(a.denominator,b.denominator)
        n=self.imul(a.numerator,b.denominator//g)+self.imul(b.numerator,a.denominator//g)
        if self.cap is not None and abs(n).bit_length()>self.cap:raise Refused("actual nested odds sum limb cap")
        return self.checked(F(n,self.imul(a.denominator,b.denominator//g)))
    def mul(self,a,b):
        a,b=self.checked(a),self.checked(b);g=gcd(abs(a.numerator),b.denominator);h=gcd(abs(b.numerator),a.denominator)
        return self.checked(F(self.imul(a.numerator//g,b.numerator//h),self.imul(a.denominator//h,b.denominator//g)))
    def div(self,a,b):
        b=self.checked(b)
        if not b:raise ValueError("actual positive odds denominator")
        return self.mul(a,F(b.denominator,b.numerator))
    def total(self,X):
        a=F(0)
        for x in X:a=self.add(a,x)
        return a
    def prefix(self):self.check();return self.inner.prefix()
    def event(self,y):self.check();return self.inner.event(y)
    def rate(self):
        c=self.control
        return self.checked(c.rate() if self.D.kind=='rop'else self.D.model.rate(c.history,c.depth,c.prev))
    def ratios(self,q,r):
        a,b=q;k=self.add(r,-1);x=self.add(1,self.mul(k,a));y=self.add(1,self.mul(k,b))
        lo,hi=min(x,y),max(x,y)
        if lo<=0:raise AssertionError("actual positive proper odds normalizer")
        return ((self.div(1,hi),self.div(1,lo)),(self.div(r,hi),self.div(r,lo)))
    def weights(self):
        self.check()
        if self.cache is not None:return self.cache
        r=self.rate();B=tuple(tuple(map(self.checked,p))for p in self.inner.weights())
        if len(B)!=256 or any(not 0<a<=b<=1 for a,b in B):raise Refused("actual positive nested base row unavailable")
        if r==1:self.cache=B;return B
        a=max(F(0),self.total(B[y][0]for y in self.members),self.add(1,-self.total(B[y][1]for y in self.other)))
        b=min(F(1),self.total(B[y][1]for y in self.members),self.add(1,-self.total(B[y][0]for y in self.other)))
        if a>b:raise ValueError("actual inconsistent old group mass enclosure")
        R=self.ratios((a,b),r);Q=[]
        for y,(l,h)in enumerate(B):
            x,z=R[(self.mask>>y)&1];Q.append((self.mul(l,x),min(F(1),self.mul(h,z))))
        self.cache=tuple(Q);return self.cache
    def p(self,y):
        index(y,256);self.check()
        if self.rate()==1 and self.cache is None:return self.inner.p(y)
        return self.weights()[y]
    def observe(self,y):
        index(y,256);self.check()
        try:
            q=self.p(y);self.inner.observe(y);self.control.observe(y);self.cache=None;return q
        except BaseException:self.failed=True;raise
    def close(self):self.inner.close()

class Source:
    """Same immutable public raw/event source plus actual bound mass
    packet. Required mass ABI cp==BOP.inner CP, mask, raw same object,
    offsets/O, N, pair(t) directed R32/Fractions or read-only\n    packed .masses 32*N little-endian QqQq. Caller binds the
    packet to the actual verified old source manifest before use.
    No additional old probability traversal.
    """
    def __init__(self,S,cp,mass):
        D=definition(cp);M=D.model
        if D.kind!='bop':raise ValueError('actual paired BOP source; use remote rate source adapter')
        O=tuple(S.O);raw=getattr(S.tape,"raw",getattr(getattr(S,"packet",None),"raw",None))
        if callable(getattr(mass,"require_complete",None)):mass.require_complete()
        if callable(getattr(mass,"bind",None)):mass.bind(M.old,raw,O)
        if S.old_cp!=M.old or S.tape.base!=D.base_cp or mass.cp!=M.old or mass.mask!=M.mask or mass.N!=S.N or tuple(getattr(mass,"offsets",getattr(mass,"O",())))!=O or not isinstance(raw,bytes)or mass.raw is not raw:raise ValueError("actual same old/source/mask mass provenance")
        self.S=S;self.definition=D;self.old_cp=cp;self.M=D.public;self.tape=S.tape;self.raw=S.raw;self.O=O;self.N=S.N;self.bits=S.bits;self.scale=1<<self.bits;self.W=S.W;self.phys=S.phys;self.fixed=S.fixed;self.mass=mass;self.mask=M.mask;self.pairs=M.compiled_pairs()
        self._mass_pair=getattr(mass,"pair",None);self._mass_view=None;self._closed=False
        if not callable(self._mass_pair):
            v=memoryview(mass.masses)
            if not v.readonly or not v.c_contiguous or v.nbytes!=32*self.N:raise ValueError("actual immutable packed old set-mass extent")
            self._mass_view=v.cast("B");self._r32=Struct("<QqQq")
        self.max_extra=0
        for p in self.pairs:
            for r in p:
                a,b=ticks(r,self.bits);self.max_extra=max(self.max_extra,b,-a)
        self.raw_upper=S.raw_upper+self.N*self.max_extra
    def check(self):
        if self._closed:raise RuntimeError("actual corrected source view closed")
    def locate(self,t):self.check();return self.S.locate(t)
    def event(self,t):self.check();return self.S.event(t)
    def rate(self,t):
        d,i=self.locate(t);M=self.definition.model
        if i<M.warmup:return F(1)
        l,y=self.tape.docs[d][i];p=self.raw[d][i-1]
        return self.pairs[l][(self.mask>>p)&1]
    def close(self):
        if self._mass_view is not None:self._mass_view.release();self._mass_view=None
        self._closed=True
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def bare_mass(self,t):
        self.check()
        if type(t)is not int or not 0<=t<self.N:raise IndexError(t)
        if self._mass_view is None:return pair(self._mass_pair(t))
        a,b,c,d=self._r32.unpack_from(self._mass_view,32*t);return pair(((a,b),(c,d)))
    def group_mass(self,t,mask=None):
        if mask is not None and mask!=self.mask:raise Refused("actual different group needs its joint old masses")
        return corrected_mass(self.bare_mass(t),self.rate(t))
    def interval(self,d,i):
        if type(d)is not int or type(i)is not int or not 0<=d<len(self.raw)or not 0<=i<len(self.raw[d]):raise IndexError("actual corrected source target")
        t=self.O[d]+i;a,b=self.S.interval(d,i);r=self.rate(t)
        if r==1:return a,b
        q=self.bare_mass(t);x,z=ratio_bounds(q,r,bool(self.mask>>self.raw[d][i]&1));return a*x,min(F(1),b*z)
    def upper(self,d,i,j):
        self.check()
        if not 0<=i<=j<=len(self.raw[d]):raise IndexError("actual corrected source range")
        return self.S.upper(d,i,j)+(j-i)*self.max_extra

