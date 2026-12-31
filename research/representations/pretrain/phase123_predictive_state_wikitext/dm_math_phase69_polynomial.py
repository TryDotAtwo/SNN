"""Learn sparse rational polynomial operation from opaque lexical group
numeric evidence; source only. No named arithmetic primitives.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from itertools import product
from time import perf_counter
from collections import defaultdict
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield

def zig(x):return 2*x if x>=0 else -2*x-1
def zag(x):return x//2 if x%2==0 else -(x//2)-1
def fw(x):return put(zig(x.numerator))+put(x.denominator)
def fr(z,p):a,p=get(z,p);b,p=get(z,p);return F(zag(a),b),p

def powers(D):return tuple((i,d-i)for d in range(D+1)for i in range(d+1))
def row(x,y,E):return tuple((x**a)*(y**b)for a,b in E)
@dataclass(frozen=True)
class Poly:
 terms:tuple # (a,b,F coefficient) sparse
 def wire(self):return b'\x00'+put(len(self.terms))+b''.join(put(a)+put(b)+fw(c)for a,b,c in self.terms)
 def predict(self,x,y):return sum((c*x**a*y**b for a,b,c in self.terms),F(0))
@dataclass(frozen=True)
class Split:
 a:int
 b:int
 threshold:F
 low:object
 high:object
 def wire(self):return b'\x01'+put(zig(self.a))+put(zig(self.b))+fw(self.threshold)+field(self.low.wire())+field(self.high.wire())
 def predict(self,x,y):return (self.low if self.a*x+self.b*y<self.threshold else self.high).predict(x,y)
def read(z):
 k=z[0];p=1
 if k==0:
  n,p=get(z,p);R=[]
  for _ in range(n):a,p=get(z,p);b,p=get(z,p);c,p=fr(z,p);assert c;R.append((a,b,c))
  X=Poly(tuple(R))
 else:
  assert k==1;a,p=get(z,p);b,p=get(z,p);c,p=fr(z,p);l,p=readfield(z,p);h,p=readfield(z,p);X=Split(zag(a),zag(b),c,read(l),read(h))
 assert p==len(z)and X.wire()==z;return X

def linear_fit(R,D):
 E=powers(D);K=len(E);A={};work=0
 # Exact row-reduced pivot system; every subsequent record checked.
 for x,y,z in R:
  q=list(row(x,y,E))+[z];work+=1
  for i,r in sorted(A.items()):
   if q[i]:a=q[i];q=[v-a*w for v,w in zip(q,r)]
  if not any(q[:-1]):
   if q[-1]:return None,dict(status='inconsistent',rank=len(A),checked=work)
   continue
  i=next(i for i,v in enumerate(q[:-1])if v);a=q[i];q=[v/a for v in q]
  # Preserve triangular pivots by eliminating the new pivot from all.
  for j,r in list(A.items()):
   if r[i]:b=r[i];A[j]=[v-b*w for v,w in zip(r,q)]
  A[i]=q
 # Full coefficient identification in declared degree only. Lower-dimensional
 # compatible span is unresolved rather than invented missing coefficients.
 if len(A)!=K:return None,dict(status='underdetermined',rank=len(A),checked=work)
 C=[A[i][-1]for i in range(K)];M=Poly(tuple((a,b,c)for (a,b),c in zip(E,C)if c));assert all(M.predict(x,y)==z for x,y,z in R);return M,dict(status='exact identified polynomial',rank=K,checked=work,degree=D,bytes=len(M.wire()))

def fit_poly(R,deadline,max_degree=2):
 H=[]
 for D in range(max_degree+1):
  if perf_counter()>=deadline:break
  if len(R)<len(powers(D)):continue
  M,j=linear_fit(R,D);H.append(j)
  if M is not None:return M,H
 return None,H

def fit(R,deadline):
 M,H=fit_poly(R,deadline);meta=dict(direct=H,splits=0,status='exact direct'if M else'unresolved');
 if M is not None:return M,meta
 # Source-only unit linear projection directions (small primitive
 # coefficient hypothesis) and all observed threshold cells. Neither
 # particular comparison nor operation name is given.
 best=None
 for a,b in product((-1,0,1),repeat=2):
  if not(a or b):continue
  if perf_counter()>=deadline:break
  G=defaultdict(list)
  for x,y,z in R:G[a*x+b*y].append((x,y,z))
  V=sorted(G);L=[];U=list(R)
  # Start from central rank cuts in source count; all actual cut cells
  # are candidates in finite time. No fixed threshold value supplied.
  cuts=sorted(range(1,len(V)),key=lambda i:(abs(sum(len(G[v])for v in V[:i])*2-len(R)),i));seen=0
  for i in cuts:
   if perf_counter()>=deadline:break
   c=V[i];L=[r for v in V[:i]for r in G[v]];U=[r for v in V[i:]for r in G[v]];m,_=fit_poly(L,deadline);meta['splits']+=1
   if m is None:continue
   n,_=fit_poly(U,deadline)
   if n is None:continue
   # Choose shortest exact rational threshold in (previous,current]
   # with strict low predicate, source equivalence cell.
   lo,hi=V[i-1],V[i];q=hi
   if lo<0<=hi:q=F(0)
   elif lo<1<=hi:q=F(1)
   elif lo<-1<=hi:q=F(-1)
   X=Split(a,b,q,m,n);assert all(X.predict(x,y)==z for x,y,z in R);r=(len(X.wire()),X.wire(),X)
   if best is None or r[:2]<best[:2]:best=r
  if perf_counter()>=deadline:break
 if best is not None:meta['status']='exact split polynomial';return best[-1],meta
 return None,meta
if __name__=='__main__':
 R=[(F(x),F(y),F(3*x*x-2*x*y+7))for x in range(-3,4)for y in range(-3,4)];M,j=fit(R,perf_counter()+3);assert M and all(M.predict(x,y)==z for x,y,z in R)and read(M.wire()).wire()==M.wire();print('PASS exact polynomial control',M.wire().hex())
