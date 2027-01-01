"""Exact proper common-prefix STOP operation code RHV1. The hazard is
a causal function of already emitted raw bytes, shared across all live
start pointers. Forced donor boundary termination remains distinct.
"""
from fractions import Fraction as F
from causal_native_package import Reader,blob,finish
from recovered_source_base import u

class Hazard:
 def __init__(self,z,default):
  self.default=F(default);assert 0<self.default<1;R=Reader(z);assert R.raw(4)==b'RHV1';flag=R.raw(1)[0];assert flag in(0,1);self.start=F(R.uint(),R.uint())if flag else None;assert self.start is None or 0<=self.start<=1;self.rows={}
  for _ in range(R.uint()):
   k=R.blob();a,b=R.uint(),R.uint();assert k and k not in self.rows and 0<=a<=b and b;self.rows[k]=F(a,b)
  finish(R,self.wire());self.depth=max(map(len,self.rows),default=0)
 def wire(self):
  b=b'RHV1'+bytes((self.start is not None,));b+=u(self.start.numerator)+u(self.start.denominator)if self.start is not None else b'';b+=u(len(self.rows))+b''.join(blob(k)+u(v.numerator)+u(v.denominator)for k,v in self.rows.items());return b
 def rate(self,w):
  if not w and self.start is not None:return self.start
  for n in range(min(len(w),self.depth),0,-1):
   k=w[-n:]
   if k in self.rows:return self.rows[k]
  return self.default
 def survival(self,w):
  p=F(1)
  for j in range(len(w)):p*=1-self.rate(w[:j])
  return p
 def mass(self,w,prior,hits):
  N=sum(len(s)+1 for s in prior);assert N>0
  t=sum(p+len(w)==len(prior[f])for f,p in hits);a=len(hits)-t
  return self.survival(w)*(self.rate(w)*a+t)/N
