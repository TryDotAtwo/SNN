"""Portable shared algebraic coordinate reducer learned from opaque
symbols. Cyclic group + selective order + arbitrary quantile-feature
readout; all mode choices derived from source evidence, no names. The
wire stores a learned permutation once rather than repeated embeddings.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from math import factorial
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from learned_quantile_encoding import Model as QModel

def prank(p):
 Q=list(range(len(p)));r=0
 for x in p:j=Q.index(x);r=r*len(Q)+j;Q.pop(j)
 return r

def punrank(C,r):
 assert 0<=r<factorial(C);D=[]
 for k in range(1,C+1):r,j=divmod(r,k);D.append(j)
 A=list(range(C));return tuple(A.pop(j)for j in reversed(D))

def permwire(V):
 assert set(V)==set(range(len(V)))
 a=b'\x00'+b''.join(put(x)for x in V);b=b'\x01'+put(prank(V));return min((a,b),key=lambda z:(len(z),z))
@dataclass
class Joint:
 base:bytes
 parser:bytes
 suffix:bytes
 atoms_bank:tuple
 ops:tuple
 ranks:tuple
 shift:int
 modes:tuple # 0 unknown,1 cyclic,2 min-like,3 max-like,4 learned quantile features
 quantile:object
 gate:tuple
 def words(self):return tuple(a+self.suffix for a in self.atoms_bank)
 def wire(self):
  C=len(self.atoms_bank);assert C>0 and self.atoms_bank==tuple(sorted(set(self.atoms_bank)))and self.ops==tuple(sorted(set(self.ops)))and len(self.ranks)==C and 0<=self.shift<C and len(self.modes)==len(self.ops)and all(x in range(5)for x in self.modes)and (4 in self.modes)==(self.quantile is not None)and (self.quantile is None or self.quantile.C==C)
  z=b'NJQ1'+field(self.base)+field(self.parser)+field(self.suffix)+put(C)+b''.join(field(a)for a in self.atoms_bank)+put(len(self.ops))+b''.join(field(o)for o in self.ops)+field(permwire(self.ranks))+put(self.shift)+bytes(self.modes)+field(self.quantile.wire()if self.quantile else b'')+put(self.gate[0])+put(self.gate[1]);return z
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NJQ1';p=4;B,p=readfield(z,p);P,p=readfield(z,p);s,p=readfield(z,p);C,p=get(z,p);A=[]
  for _ in range(C):a,p=readfield(z,p);A.append(a)
  n,p=get(z,p);O=[]
  for _ in range(n):a,p=readfield(z,p);O.append(a)
  q,p=readfield(z,p);k=1
  if q[0]==0:
   V=[]
   for _ in range(C):a,k=get(q,k);V.append(a)
  else:assert q[0]==1;r,k=get(q,k);V=punrank(C,r)
  assert k==len(q);d,p=get(z,p);M=tuple(z[p:p+n]);p+=n;v,p=readfield(z,p);Q=QModel.read(v)if v else None;a,p=get(z,p);b,p=get(z,p);assert a>0 and b>0
  r=cls(B,P,s,tuple(A),tuple(O),tuple(V),d,M,Q,(a,b));assert p==len(z)and r.wire()==z;return r
 def laws(self,trees):
  C=len(self.ranks);A=dict(zip(self.atoms_bank,self.ranks));B=dict(zip(self.ops,self.modes));I=tuple(self.ranks.index(x)for x in range(C));Q=self.quantile
  @lru_cache(None)
  def pred(x):
   if isinstance(x,bytes):return A.get(x)
   p,H=x;k=B.get(p,0);V=[pred(y)for y in H]
   if not k or None in V or not V:return None
   if k==1:return (sum(V)-(len(V)-1)*self.shift)%C
   if k==2:return min(V)
   if k==3:return max(V)
   n=[0]*C
   for y in V:n[y]+=1
   return Q.predict(tuple(n))
  S=[pred(x)for x in trees];base=tuple(F(1,C)for _ in range(C));return [base if y is None else tuple(F(j==I[y])for j in range(C))for y in S]
if __name__=='__main__':
 from itertools import permutations
 for C in range(1,7):
  for p in permutations(range(C)):assert punrank(C,prank(p))==p
 print('PASS permutation code')
