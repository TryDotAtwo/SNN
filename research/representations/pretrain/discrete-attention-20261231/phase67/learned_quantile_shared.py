"""Exact source-equivalence parameter intervals, share quantile slots
only when observed laws admit it. Arbitrary feature values/positions.
No target arithmetic, no test access."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import floor
from raw_lexical_odds import put,get
from learned_quantile_encoding import quantile,fracwire,readfrac,simplest,Feature,Model
@dataclass(frozen=True)
class Interval:
 lo:F
 hi:F
 lc:bool
 hc:bool
 def intersect(self,q):
  lo=max(self.lo,q.lo);hi=min(self.hi,q.hi);lc=(self.lc if lo==self.lo else True)and(q.lc if lo==q.lo else True);hc=(self.hc if hi==self.hi else True)and(q.hc if hi==q.hi else True)
  if lo>hi or lo==hi and not(lc and hc):return None
  return Interval(lo,hi,lc,hc)
 def as_json(self):return dict(lo=str(self.lo),hi=str(self.hi),lo_closed=self.lc,hi_closed=self.hc)
 def choose(self):return simplest(self.lo,self.hi,self.lc,self.hc)
def feature_region(n,r,upper):
 assert 0<=r<len(n)and n[r]>0
 N=sum(n);a=F(sum(n[:r]),N);b=F(sum(n[:r+1]),N);first=r==next(i for i,x in enumerate(n)if x);last=r==max(i for i,x in enumerate(n)if x)
 return Interval(a,b,upper or first,not upper or last)
def source_interval(profiles,V,upper):
 I=Interval(F(0),F(1),True,True)
 for n,r in zip(profiles,V):
  I=I.intersect(feature_region(n,r,upper))
  if I is None:return None
 return I
@dataclass(frozen=True)
class Shared:
 C:int
 p:F
 upper_a:bool
 upper_b:bool
 w:F
 bias:F
 def wire(self):
  assert self.C>0 and 0<=self.p<=1 and 0<=self.w<=1
  return b'NQT1'+put(self.C)+bytes([int(self.upper_a)+2*int(self.upper_b)])+fracwire(self.p)+fracwire(self.w)+fracwire(self.bias)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NQT1';C,k=get(z,4);f=z[k];assert f<4;p,k=readfrac(z,k+1);w,k=readfrac(z,k);b,k=readfrac(z,k);m=cls(C,p,bool(f&1),bool(f&2),w,b);assert k==len(z)and m.wire()==z;return m
 def predict(self,n):
  a=quantile(n,self.p,self.upper_a);b=quantile(n,self.p,self.upper_b);return min(self.C-1,max(0,floor(self.w*a+(1-self.w)*b+self.bias)))
def share(M,rows):
 P=[n for n,y in rows];A=[M.a.value(n)for n in P];B=[M.b.value(n)for n in P];X=[source_interval(P,A,u)for u in (False,True)];Y=[source_interval(P,B,u)for u in (False,True)];R=[];J=[]
 for u,x in enumerate(X):
  if x is None:continue
  for v,y in enumerate(Y):
   if y is None:continue
   z=x.intersect(y)
   if z is None:continue
   p=z.choose();m=Shared(M.C,p,bool(u),bool(v),M.w,M.bias);assert all(m.predict(n)==t for n,t in rows);assert Shared.read(m.wire()).wire()==m.wire();R.append(m);J.append(dict(upper_a=bool(u),upper_b=bool(v),interval=z.as_json(),p=str(p),bytes=len(m.wire())))
 R.sort(key=lambda q:(len(q.wire()),q.wire()));return R,dict(scope='exact source-equivalent same-location structural sharing across both tie modes; readout unchanged',a=[x.as_json()if x else None for x in X],b=[x.as_json()if x else None for x in Y],shared=J)
if __name__=='__main__':
 from itertools import product
 # All observed ordinal profiles, arbitrary threshold 1/3, no corpus.
 P=[p for p in product(range(3),repeat=3)if sum(p)];m=Model(3,Feature(F(1,3),False),Feature(F(1,3),True),F(2,3),F(0));R=[(p,m.predict(p))for p in P];O,j=share(m,R);assert O and all(z.predict(p)==y for z in O for p,y in R);print('PASS shared exact version-space interval controls',j)
