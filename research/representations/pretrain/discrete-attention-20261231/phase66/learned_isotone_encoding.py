"""Monotone unknown ordinal reducer from opaque label order and empirical
argument distributions. No specific arithmetic. Exact identified
interval under declared first-order stochastic monotonicity.
"""
from dataclasses import dataclass
from functools import reduce
from math import gcd
from fractions import Fraction as F
from raw_lexical_odds import put,get

def profile(C,X):
 a=[0]*C
 for x in X:
  if not 0<=x<C:raise ValueError('ordinal label')
  a[x]+=1
 g=reduce(gcd,a)
 if not g:raise ValueError('nonempty arguments')
 return tuple(x//g for x in a)

def dominates(x,y):
 """x <=st y: empirical CDF(x)>=CDF(y), exact cross-products."""
 a=b=0;nx=sum(x);ny=sum(y)
 for u,v in zip(x,y):
  a+=u*ny;b+=v*nx
  if a<b:return False
 return True
@dataclass(frozen=True)
class Isotone:
 C:int
 rows:tuple
 def encode(self):
  z=b'NIS1'+put(self.C)+put(len(self.rows))
  for q,y in self.rows:
   r=[(i,n)for i,n in enumerate(q)if n];z+=put(len(r))+b''.join(put(i)+put(n)for i,n in r)+put(y)
  return z
 def interval(self,q):
  l=0;h=self.C-1
  for n,y in self.rows:
   if dominates(n,q):l=max(l,y)
   if dominates(q,n):h=min(h,y)
  assert l<=h;return l,h
 def endpoints(self,L,H):
  # Sound extrema given independently bounded child ranks; dependence
  # can only shrink the feasible input set. Not an exact joint posterior.
  return self.interval(profile(self.C,L))[0],self.interval(profile(self.C,H))[1]
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NIS1';C,k=get(z,4);n,k=get(z,k);R=[]
  for _ in range(n):
   t,k=get(z,k);a=[0]*C;last=-1
   for j in range(t):i,k=get(z,k);v,k=get(z,k);assert last<i<C and v>0;last=i;a[i]=v
   y,k=get(z,k);assert 0<=y<C and reduce(gcd,a)==1;R.append((tuple(a),y))
  m=cls(C,tuple(R));assert k==len(z)and m.encode()==z and consistent(m.rows);return m

def consistent(R):return all(not dominates(x,y)or a<=b for x,a in R for y,b in R)
def learn(C,obs):
 R=tuple(sorted(set((profile(C,X),y)for X,y in obs)))
 assert all(0<=y<C for q,y in R)
 if not consistent(R):return None
 return Isotone(C,R)
if __name__=='__main__':
 M=learn(4,[((0,1),1),((2,3),2)]);assert M and M.interval(profile(4,(1,2)))==(1,2);assert Isotone.read(M.encode())==M
 assert learn(4,[((0,),2),((3,),1)])is None
 print('PASS isotope intervals')
