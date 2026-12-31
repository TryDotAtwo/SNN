"""Power-product exact comparison backend for mixture_global/gates optional backend.
Existing qrnn.Score/cmp: directed logarithm intervals + exact integer fallback.
No giant aggregate likelihood Fraction unless explicitly using verification fraction().
"""
from fractions import Fraction as F
from collections import Counter
import qrnn as Q
class Power:
    def __init__(self,s):self.s=s
    def cmp(self,b):
        assert isinstance(b,Power)
        if self.s is None:return 0 if b.s is None else -1
        if b.s is None:return 1
        return Q.cmp(self.s,b.s)
    def __lt__(self,b):return self.cmp(b)<0
    def __eq__(self,b):return isinstance(b,Power)and self.cmp(b)==0
    def __gt__(self,b):return self.cmp(b)>0
    def __le__(self,b):return self.cmp(b)<=0
    def __ge__(self,b):return self.cmp(b)>=0
    def with_bits(self,bits):
        if self.s is None:return self
        t=Q.Score();t.N=0;t.S=self.s.S-int(bits);t.Z=Counter(self.s.Z)
        return Power(t)
    def fraction(self):
        """Small differential controls only. May form huge exact integer product."""
        if self.s is None:return F(0)
        v=F(2)**self.s.S
        for z,w in self.s.Z.items():v*=F(z)**(-w)
        return v
    def ledger(self):
        if self.s is None:return dict(zero=True)
        return dict(factor_count=sum(n!=0 for n in self.s.Z.values()),
                    exponent_bits=abs(self.s.S).bit_length(),
                    max_factor_bits=max((z.bit_length()for z,n in self.s.Z.items()if n),default=0))
def zero():return Power(None)
def product(terms,bits):
    s=Q.Score();s.N=0;s.S=-int(bits)
    for r,w in terms:
        r=F(r);assert isinstance(w,int)and w>=0 and r>=0
        if not w:continue
        if not r:return zero()
        if r.numerator!=1:s.Z[r.numerator]-=w
        if r.denominator!=1:s.Z[r.denominator]+=w
    return Power(s)
def envelope(P,m,W,bits):
    # Compare probability upper to one exactly without constructing product.
    a=product(tuple(P)+((m,W),),0);b=product((),0)
    return (a if a<=b else b).with_bits(bits)

