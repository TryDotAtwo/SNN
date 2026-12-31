"""Proper stopped signed rational oscillator and constructive finite
nonnegative approximations. No fit or corpus. RSO1 weights-only unary ABI."""
from fractions import Fraction as F
from math import gcd

def put(n):
    assert n>=0;out=bytearray()
    while n>=128:out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)
def get(cp,i):
    j=i;v=s=0
    while True:
        if i>=len(cp):raise ValueError('truncated varint')
        b=cp[i];i+=1;v|=(b&127)<<s
        if b<128:
            assert cp[j:i]==put(v);return v,i
        s+=7
def zig(n):return 2*n if n>=0 else -2*n-1
def unzig(n):return n//2 if not n&1 else -(n//2)-1

def cmul(z,w):return z[0]*w[0]-z[1]*w[1],z[0]*w[1]+z[1]*w[0]
def cpow(z,n):
    assert n>=0;r=(1,0)
    while n:
        if n&1:r=cmul(r,z)
        n>>=1
        if n:z=cmul(z,z)
    return r
def cinv(z):
    t=z[0]*z[0]+z[1]*z[1]
    assert t;return z[0]/t,-z[1]/t

class Oscillator:
    def __init__(self,a,b,D,rho,symbol=97):
        assert isinstance(a,int) and isinstance(b,int) and isinstance(D,int) and D>0 and a*a+b*b==D*D
        g=gcd(a,b,D);self.a=a//g;self.b=b//g;self.D=D//g
        assert (2*self.a)%self.D!=0, 'nonintegral rational trace certifies nonroot'
        self.rho=F(rho);assert 0<self.rho<1 and 0<=symbol<=255
        self.symbol=symbol;self.z=F(self.a,self.D),F(self.b,self.D)
        self.inv=cinv((1-self.rho*self.z[0],-self.rho*self.z[1]))
        self.Z=1/(1-self.rho)+self.inv[0];assert self.Z>0
        self.reset()
    def reset(self):self.A,self.B,self.d=1,0,1
    def update(self):
        self.A,self.B=cmul((self.A,self.B),(self.a,self.b));self.d*=self.D
        # exact optional common projective reduction. No fixed-bit guarantee.
        g=gcd(self.A,self.B,self.d)
        if g>1:self.A//=g;self.B//=g;self.d//=g
    def hazard(self):
        x=F(self.A,self.d);y=F(self.B,self.d)
        tail=1/(1-self.rho)+self.inv[0]*x-self.inv[1]*y
        h=(1+x)/tail;assert 0<h<1;return h
    def law(self):
        """(STOP probability, probability of declared a); all other bytes0."""
        h=self.hazard();return h,1-h
    def observe(self,x):
        assert x==self.symbol
        p=1-self.hazard();self.update();return p
    def payload_bits(self):
        # Signed magnitude payload bound only; interpreter and integer headers extra.
        return max(1,abs(self.A).bit_length())+1+max(1,abs(self.B).bit_length())+1+self.d.bit_length()
    def phase(self,n):
        a,b=cpow((self.a,self.b),n);d=self.D**n;return F(a,d),F(b,d)
    def mass(self,n):
        x,y=self.phase(n);return self.rho**n*(1+x)/self.Z
    def tail(self,n):
        x,y=self.phase(n)
        return self.rho**n*(1/(1-self.rho)+self.inv[0]*x-self.inv[1]*y)/self.Z
    def expected_length(self):
        z=(self.rho*self.z[0],self.rho*self.z[1])
        return (self.rho/(1-self.rho)**2+cmul(z,cmul(self.inv,self.inv))[0])/self.Z
    def root_rank_minor(self):
        p=[self.mass(n) for n in range(5)]
        # 3x3 Hankel determinant exact.
        return p[0]*(p[2]*p[4]-p[3]*p[3])-p[1]*(p[1]*p[4]-p[2]*p[3])+p[2]*(p[1]*p[3]-p[2]*p[2])
    def pack(self):
        return b'RSO1'+bytes([self.symbol])+b''.join(put(v) for v in
            (zig(self.a),zig(self.b),self.D,self.rho.numerator,self.rho.denominator))
    @classmethod
    def unpack(cls,cp):
        assert cp[:4]==b'RSO1' and len(cp)>=5;i=5;v=[]
        for _ in range(5):a,i=get(cp,i);v.append(a)
        assert i==len(cp)
        m=cls(unzig(v[0]),unzig(v[1]),v[2],F(v[3],v[4]),cp[4]);assert m.pack()==cp;return m
    def finite(self,N,envelope=False):
        """Nonnegative N+1 state finite approximation. Matched tail preserves
        prefix exact mass. Envelope normalizes an everywhere dominant measure."""
        assert N>=0
        tail=self.tail(N);extra=2*self.rho**N/(self.Z*(1-self.rho))-tail
        if envelope:remain=1+extra
        else:remain=F(1)
        h=[]
        for n in range(N):
            p=self.mass(n);h.append(p/remain);remain-=p
        assert remain==(tail+extra if envelope else tail)
        return FiniteUnary(self.symbol,h,1-self.rho),((1+extra) if envelope else F(1))

class FiniteUnary:
    """Proper deterministic finite prefix phase chain + geometric tail."""
    def __init__(self,symbol,h,tail_h):
        self.symbol=symbol;self.h=tuple(map(F,h));self.tail_h=F(tail_h)
        assert all(0<x<1 for x in self.h+(self.tail_h,));self.reset()
    def reset(self):self.n=0
    @property
    def states(self):return len(self.h)+1
    def law(self):
        h=self.h[self.n] if self.n<len(self.h) else self.tail_h
        return h,1-h
    def observe(self,x):
        assert x==self.symbol;p=self.law()[1];self.n=min(self.n+1,len(self.h));return p
    def mass(self,n):
        p=F(1);m=len(self.h)
        for j in range(min(n,m)):p*=1-self.h[j]
        if n<m:return p*self.h[n]
        return p*(1-self.tail_h)**(n-m)*self.tail_h
