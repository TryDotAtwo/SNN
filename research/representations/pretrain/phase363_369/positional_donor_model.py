"""Shared discrete relative-age score operation over the actual LDJ1 prior
rooted and detached donor occurrences, same raw renderer, one physical
positive rate shared across all occurrences and both prior banks.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import Reader,u,blob,finish
from local_donor_joint_reader import Model as LDJ

@dataclass(frozen=True)
class Guard:
    op:int
    age:int
    def __post_init__(self):
        if type(self.op)is not int or self.op not in (0,1,2)or type(self.age)is not int or self.age<0:raise ValueError('actual shared relative age comparison')
    def __call__(self,x):return x==self.age if self.op==0 else x<=self.age if self.op==1 else x>=self.age
    def wire(self):return bytes((self.op,))+u(self.age)

@dataclass(frozen=True)
class Model:
    old:bytes
    guard:Guard
    rate:F
    def __post_init__(self):
        LDJ.read(self.old)
        if not isinstance(self.guard,Guard)or not 0<self.rate<1:raise ValueError('actual positive shared relative score')
    def params(self):return self.guard.wire()+u(self.rate.numerator)+u(self.rate.denominator)
    def wire(self):return b'LDP1'+blob(self.old)+self.params()
    def trained(self,old):return b'LPT1'+blob(old)+self.params()
    @classmethod
    def read(cls,w):
        R=Reader(w)
        if R.raw(4)!=b'LDP1':raise ValueError('actual LDP1')
        M=cls(R.blob(),Guard(R.raw(1)[0],R.uint()),F(R.uint(),R.uint()));finish(R,M.wire());return M

def row(B,Q):
    T=[]
    for N,H,n,h in Q:
        if not N or H*n==h*N:T.append(None)
        else:T.append(((F(H),F(h)),(F(N),F(n)),F(H,N),1))
    return B,tuple(T)

def ratio(row,rates,x):
    B,Q=row;d=F(0)
    for a,t in zip(rates,Q):
        if t is None:continue
        H,N,p,_=t;v=(1-x)*N[0]+x*N[1];u=(1-x)*H[0]+x*H[1];d+=a*(u/v-p)
    return 1+d/(B[1]if d>0 else B[0]),1+d/(B[0]if d>0 else B[1])
