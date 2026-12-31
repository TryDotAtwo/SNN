"""Bytewise prefix marginal in log domain, no known latent future.
Every background byte remains possible through finite nonzero base gate.
"""
import math
import numpy as np
from mixed_native_deploy import unpack,probs
def lse(xs):
    xs=list(xs)
    if not xs:return -math.inf
    m=max(xs)
    if m==-math.inf:return m
    return m+math.log(math.fsum(math.exp(x-m) for x in xs))
class Model:
    def __init__(self,w):
        assert w[:4]==b'MNL2'
        B,self.a,self.b,self.order,self.A,self.O=unpack(b'MNL1'+w[4:])
        assert len(B)==1
        self.B=B[0];self.reset()
    def reset(self):
        self.h=self.k=0;self.boundary=0.;self.open=[]
        if self.A:self.A.reset()
        if self.O:self.O.reset()
        self.ao=None;self.bo=self.O.offer() if self.O else None
    def next(self):
        # pending atoms: (log-weight, remaining bytes, marker subset or None)
        v=self.boundary;A=self.ao;O=self.bo
        aa=A[1]*self.a/256 if A and A[0] else 0.
        bb=O[1]/256*self.b/256 if O and O[0] is not None else 0.
        out=self.open.copy()
        if aa:out.append((v+math.log(aa)+(math.log1p(-bb) if self.order else 0.),A[0],None))
        if bb:out.append((v+math.log(bb)+(math.log1p(-aa) if not self.order else 0.),O[0],tuple(O[2])))
        return v+math.log1p(-aa)+math.log1p(-bb),out
    def base(self,y):return probs(self.B,self.h,self.k,y)
    def logp(self,y):
        b,O=self.next();p=math.log(self.base(y));z=[b+p]
        for w,s,S in O:
            if s and s[0]==y:z.append(w)
            elif not s and S and y in S:z.append(w+p-math.log(math.fsum(self.base(c) for c in S)))
        return lse(z)
    def p(self,y):return math.exp(self.logp(y))
    def observe(self,y):
        b,O=self.next();p=math.log(self.base(y));boundary=[b+p];new=[]
        for w,s,S in O:
            if s:
                if s[0]!=y:continue
                if len(s)==1 and S is None:boundary.append(w)
                else:new.append((w,s[1:],S))
            elif S and y in S:boundary.append(w+p-math.log(math.fsum(self.base(c) for c in S)))
        boundary=lse(boundary);z=lse([boundary]+[w for w,s,S in new])
        self.boundary=boundary-z;self.open=[(w-z,s,S) for w,s,S in new]
        self.h=((self.h<<8)|y)&((1<<32)-1);self.k=min(4,self.k+1)
        self.ao=self.A.step(y) if self.A else None
        if self.O:
            self.O.observe(y);self.bo=self.O.offer() if y in self.O.delimiters else None
        return z
    def vec(self):return np.array([self.p(y) for y in range(256)])
