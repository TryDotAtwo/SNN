"""Universal exact online properizer by independent finite-mean horizon.
No data. HZN1 stores an explicit rational expected-length cap M.
The wrapper uses only the base next law at the observed prefix.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
import json,time

def base_survival(n):
    if type(n)!=int or n<0:raise ValueError("length")
    if n==0:return F(1)
    k=n.bit_length()-1
    return F(2,(1<<k)*(k+1)*(k+2))

def uv(x):
    if type(x)!=int or x<0:raise ValueError("uint")
    z=bytearray()
    while x>=128:z.append((x&127)|128);x>>=7
    z.append(x);return bytes(z)

def readuv(b,i):
    start=i;x=0;s=0
    while i<len(b):
        a=b[i];i+=1;x|=(a&127)<<s
        if not a&128:
            if b[start:i]!=uv(x):raise ValueError("noncanonical")
            return x,i
        s+=7
    raise ValueError("truncated")

class Horizon:
    def __init__(self,M):
        M=F(M)
        if M<=0:raise ValueError("positive expected-length cap")
        self.M=M
        if M<2:self.shift=0;self.frac=F(0);self.active=M/2
        else:
            L=(M-2).__floor__()
            self.shift=L;self.frac=M-2-L;self.active=F(1)
    def survival(self,n):
        if type(n)!=int or n<0:raise ValueError("length")
        if not n:return F(1)
        if self.shift>=n:return self.active
        k=n-self.shift
        return self.active*((1-self.frac)*base_survival(k)+self.frac*base_survival(max(0,k-1)))
    def continuation(self,t):
        return self.survival(t+1)/self.survival(t)
    def wrap(self,Q,t,stop=0):
        q=tuple(map(F,Q))
        if not q or any(x<0 for x in q) or sum(q)!=1 or not 0<=stop<len(q):raise ValueError("normalized causal row")
        s=self.continuation(t)
        out=[x*s for x in q];out[stop]+=1-s
        return tuple(out)
    def complete_ratio(self,n,pstop):
        p=F(pstop)
        if not 0<p<=1:raise ValueError("old complete path must have positive STOP mass")
        s=self.continuation(n)
        return self.survival(n)*(s+(1-s)/p)
    def batch_ratio(self,complete,censored=()):
        # complete records given raw length and OLD final STOP conditional;
        # all nonSTOP factors telescope independent of actual word spelling.
        return prod((self.complete_ratio(n,p)for n,p in complete),start=F(1))*prod((self.survival(n)for n in censored),start=F(1))
    def pack(self):
        return b'HZN1'+uv(self.M.numerator)+uv(self.M.denominator)
    @classmethod
    def unpack(cls,b):
        if b[:4]!=b'HZN1':raise ValueError("HZN1")
        n,i=readuv(b,4);d,i=readuv(b,i);h=cls(F(n,d))
        if i!=len(b)or h.pack()!=b:raise ValueError("noncanonical HZN1")
        return h

def base(x):
    # A strictly positive history-dependent source (no training).
    a=1+x.count(1);b=1+x.count(2);c=1+len(x)%3
    z=a+b+c
    return (F(c,z),F(a,z),F(b,z))

def raw_prob(Q,x,h=None):
    p=F(1);u=()
    for t in x:
        q=Q(u);q=q if h is None else h.wrap(q,len(u))
        p*=q[t];u+=(t,)
    q=Q(u);q=q if h is None else h.wrap(q,len(u))
    return p,p*q[0]

def control():
    t0=time.perf_counter();checks=0;records=[]
    # Infinite properizer theorem, finite rational partial-sum formula.
    for K in range(1,400):
        s=sum((1<<k)*base_survival(1<<k)for k in range(K))
        assert s==2*(1-F(1,K+1));checks+=1
    for k in range(1,257):
        t=(1<<k)-1
        assert base_survival(t+1)/base_survival(t)==F(k,2*(k+2));checks+=1
    for M in (F(1,3),F(2),F(5,2),F(11,3),F(20),F(1000)):
        h=Horizon(M);assert Horizon.unpack(h.pack()).M==M;checks+=1
        # Explicit mixture resource identity.
        assert h.active*(h.shift+2+h.frac)==M;checks+=1
        old=F(1);P=F(1)
        for n in range(0,150):
            s=h.survival(n);assert 0<s<=old
            if n:
                P*=h.continuation(n-1);assert P==s
            old=s;checks+=2
        pairs=[];cens=[];bb=F(1)
        for n in range(9):
            for x in product((1,2),repeat=n):
                u,p=raw_prob(base,x);v,q=raw_prob(base,x,h)
                assert v==u*h.survival(n)
                assert q/p==h.complete_ratio(n,base(x)[0])
                assert q>=p*h.survival(n)
                c=h.wrap(base(x),n)
                assert sum(c)==1 and c[0]>=base(x)[0]
                checks+=5
                if x==x[::-1]:
                    pairs.append((n,base(x)[0]));cens.append(n)
                    bb*=q/p*v/u
        assert h.batch_ratio(pairs,cens)==bb;checks+=1
        # Prefix survival for deterministic no-STOP base is exactly S_n.
        z=(F(0),F(1))
        for n in (0,1,2,3,7,31,256,(1<<120)-1,1<<120):
            q=h.wrap(z,n)
            assert q==(1-h.continuation(n),h.continuation(n));checks+=1
        records.append(dict(M=str(M),wire=len(h.pack()),
                      shift=h.shift,fraction=str(h.frac),active=str(h.active)))
    return dict(cases=records,exact_checks=checks,
                seconds=time.perf_counter()-t0,
                scope="constructed source-only exact controls; no corpus/fitting")
if __name__=="__main__":print(json.dumps(control()))
