"""Learnable latent-state lift of public weighted composition.
Default hidden operations tied by a surjective parent map; latent clones
are proof-preserving until jointly useful sparse overrides pay their code.
Reference exact rational chart, no data or benchmark-specific state."""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
from math import gcd
from functools import reduce
from weighted_composition_chart import Weighted,WeightedRules
from binary_composition_learning import uv,readuv,normalize,reduced

@dataclass
class Lift:
 W:Weighted
 parents:tuple # first C identity states, appended clones
 tickets:tuple # positive splitting tickets per parent class
 rows:dict # (hidden a,b)->(absolute exponent, positive hidden row tickets)
 readout:dict # hidden -> positive or sparse public output tickets
 def C(self):return len(self.W.model.symbols)
 def wire(self):
  C=self.C();H=len(self.parents);assert self.parents[:C]==tuple(range(C))and len(self.tickets)==H and all(0<=c<C for c in self.parents)and min(self.tickets)>0
  w=self.W.wire();z=bytearray(b'LSC1'+uv(len(w))+w+uv(H-C)+b''.join(uv(c)for c in self.parents[C:]))
  T=list(self.tickets)
  for c in range(C):
   ix=[i for i,p in enumerate(self.parents)if p==c];g=reduce(gcd,(T[i]for i in ix))
   for i in ix:T[i]//=g
  z+=b''.join(uv(T[i])for i,p in enumerate(self.parents)if self.parents.count(p)>1)
  z+=uv(len(self.rows))
  for (a,b),(e,R) in sorted(self.rows.items()):
   assert 0<=a<H and 0<=b<H and len(R)==H and min(R)>=0 and sum(R)>0
   Q=reduced(R);z+=uv(a*H+b)+uv(2*e if e>=0 else -2*e-1)+uv(sum(x>0 for x in Q))
   for i,n in enumerate(Q):
    if n:z+=uv(i)+uv(n)
  z+=uv(len(self.readout))
  for i,R in sorted(self.readout.items()):
   assert 0<=i<H and len(R)==C and min(R)>=0 and sum(R)>0
   Q=reduced(R);z+=uv(i)+uv(sum(x>0 for x in Q))
   for j,n in enumerate(Q):
    if n:z+=uv(j)+uv(n)
  return bytes(z)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'LSC1';n,p=readuv(z,4);W=Weighted.read(z[p:p+n]);p+=n;C=len(W.model.symbols);k,p=readuv(z,p);A=list(range(C))
  for _ in range(k):a,p=readuv(z,p);A.append(a)
  H=len(A);T=[1]*H
  for i,a in enumerate(A):
   if A.count(a)>1:T[i],p=readuv(z,p)
  def row(n,p):
   k,p=readuv(z,p);R=[0]*n
   for _ in range(k):j,p=readuv(z,p);v,p=readuv(z,p);assert j<n and not R[j]and v;R[j]=v
   return tuple(R),p
  k,p=readuv(z,p);R={}
  for _ in range(k):
   j,p=readuv(z,p);v,p=readuv(z,p);e=v//2 if v%2==0 else -(v+1)//2;r,p=row(H,p);key=divmod(j,H);assert key not in R;R[key]=(e,r)
  k,p=readuv(z,p);Q={}
  for _ in range(k):j,p=readuv(z,p);r,p=row(C,p);assert j not in Q;Q[j]=r
  L=cls(W,tuple(A),tuple(T),R,Q);assert p==len(z)and L.wire()==z;return L

class LiftChart:
 def __init__(self,L):
  L=Lift.read(L.wire());self.L=L;self.C=L.C();self.H=len(L.parents);self.P=L.parents;S=defaultdict(int)
  for c,n in zip(self.P,L.tickets):S[c]+=n
  self.q=tuple(F(n,S[c])for c,n in zip(self.P,L.tickets))
  self.A=tuple(tuple(F(int(c==a))*q for c,q in zip(self.P,self.q))for a in range(self.C))
  self.R=[normalize(L.readout[i])if i in L.readout else tuple(F(int(c==p))for c in range(self.C))for i,p in enumerate(self.P)]
  self.override=[(a,b,F(2)**e,normalize(r))for (a,b),(e,r)in L.rows.items()]
  self.Q=tuple(tuple(tuple(F(2)**L.W.exponents.get((a,b),0)*p for p in L.W.model.law(a,b))for b in range(self.C))for a in range(self.C))
 def operation(self,A,B):
  C=self.C;H=self.H;U=[F(0)]*C;V=[F(0)]*C
  for i,p in enumerate(self.P):U[p]+=A[i];V[p]+=B[i]
  # Work on parent-pair masses, remove actual hidden exceptions once.
  # Projected default distribution plus hidden override is exact.
  M=[[a*b for b in V]for a in U];z=[F(0)]*H
  for a,b,w,R in self.override:
   n=A[a]*B[b];M[self.P[a]][self.P[b]]-=n
   for c,q in enumerate(R):z[c]+=n*w*q
  Y=[F(0)]*C
  for a in range(C):
   for b in range(C):
    n=M[a][b];assert n>=0
    if n:
     for c,q in enumerate(self.Q[a][b]):Y[c]+=n*q
  for i,c in enumerate(self.P):z[i]+=self.q[i]*Y[c]
  return z
 def word(self,w):
  if not w:raise ValueError('nonempty')
  T={};n=len(w)
  for i,a in enumerate(w):
   T[i,i+1]=list(self.A[a])if 0<=a<self.C else [sum(p*self.A[c][j]for c,p in enumerate(self.L.W.model.base))for j in range(self.H)]
  for k in range(2,n+1):
   for i in range(n-k+1):
    j=i+k;z=[F(0)]*self.H
    for m in range(i+1,j):
     q=self.operation(T[i,m],T[m,j])
     for h,v in enumerate(q):z[h]+=v
    T[i,j]=z
  Y=[F(0)]*self.C
  for h,n in enumerate(T[0,len(w)]):
   for c,q in enumerate(self.R[h]):Y[c]+=n*q
  return tuple(Y)
 def laws(self,D,deadline=float('inf')):
  P={}
  for w in sorted({w for d in D for w,n in d}):
   if perf_counter()>=deadline:return None
   P[w]=self.word(w)
  out={}
  for d in D:
   assert d and len({len(w)for w,n in d})==1 and all(n>0 for w,n in d)
   q=[F(0)]*self.C
   for w,n in d:
    for c,v in enumerate(P[w]):q[c]+=n*v
   out[d]=normalize(q)
  return out

def control():
 from binary_composition_learning import Model,normalize
 from random import Random
 r=Random(8);n=0
 for C in (2,3,4):
  M=Model(tuple(bytes([i])for i in range(C)),normalize(range(1,C+1)),{(0,1):(0,3,(1,5))});W=Weighted(M,{(0,1):2,(1,0):-1});A=Lift(W,tuple(range(C))+(0,1),tuple(range(1,C+3)),{},{});assert Lift.read(A.wire()).wire()==A.wire()
  for k in range(1,6):
   D={((tuple(r.randrange(-1,C)for _ in range(k)),1),):None for j in range(4)}
   assert LiftChart(A).laws(D)==WeightedRules(W).laws(D);n+=len(D)
 # Strict expressive witness: all public length2 laws uniform, but the
 # latent clone records internal role and makes length3 nonuniform.
 M=Model((b'a',b'b'),normalize((1,1)),{});W=Weighted(M,{})
 L=Lift(W,(0,1,1),(1,1,1),{(0,0):(0,(1,0,1)),(1,0):(0,(3,1,0)),(2,0):(0,(1,0,3))},{})
 D={(((a,b),1),):None for a in range(2)for b in range(2)};assert LiftChart(L).laws(D)==WeightedRules(W).laws(D)
 u=LiftChart(L).laws({(((0,0,0),1),):None})[(((0,0,0),1),)]
 assert u!=(F(1,2),F(1,2));print(dict(status='PASS',exact_projection_controls=n,strict_latent_length3=list(map(str,u))))
if __name__=='__main__':control()
