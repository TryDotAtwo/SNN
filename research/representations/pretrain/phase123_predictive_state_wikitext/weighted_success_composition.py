"""Dual normalized proposal/success chart. The full positive latent WCA
law supplies a learned global distribution over all derivations; a learned
local admissibility mask marks success, without discarding failed mass.
No target-specific masks or conditioned-proof probability inflation."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
from weighted_composition_chart import Weighted,WeightedRules
from binary_composition_learning import uv,readuv
from integer_composition_chart import IntegerRules

@dataclass
class WSC:
 W:Weighted
 default:int # 0 fail all; 1 allow all
 masks:dict # pair -> sorted tuple of allowed outputs (actual learned)
 def get(self,p):
  return self.masks.get(p,tuple(range(len(self.W.model.symbols)))if self.default else ())
 def wire(self):
  C=len(self.W.model.symbols);d=tuple(range(C))if self.default else ();assert self.default in(0,1)
  w=self.W.wire();z=bytearray(b'WSC1'+uv(len(w))+w+bytes([self.default])+uv(len(self.masks)))
  for (a,b),R in sorted(self.masks.items()):
   assert 0<=a<C and 0<=b<C and R!=d and tuple(sorted(set(R)))==R and all(0<=c<C for c in R)
   # Canonical choose actual shorter sparse list or fixed bit mask.
   x=b'\0'+uv(len(R))+b''.join(uv(c)for c in R)
   y=b'\1'+sum(1<<c for c in R).to_bytes((C+7)//8,'little')
   z+=uv(a*C+b)+min((x,y),key=lambda v:(len(v),v))
  return bytes(z)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'WSC1';n,p=readuv(z,4);W=Weighted.read(z[p:p+n]);p+=n;C=len(W.model.symbols);d=z[p];p+=1;n,p=readuv(z,p);M={}
  for _ in range(n):
   q,p=readuv(z,p);mode=z[p];p+=1;pair=divmod(q,C);assert pair not in M
   if mode==0:
    k,p=readuv(z,p);R=[]
    for j in range(k):v,p=readuv(z,p);R.append(v)
    R=tuple(R)
   elif mode==1:
    k=(C+7)//8;v=int.from_bytes(z[p:p+k],'little');p+=k;R=tuple(j for j in range(C)if v>>j&1)
   else:raise ValueError('unknown support code')
   M[pair]=R
  X=cls(W,d,M);assert p==len(z)and X.wire()==z;return X

class WSCChart:
 def __init__(self,X):
  X=WSC.read(X.wire());self.X=X;self.full=WeightedRules(X.W);M=X.W.model;R=IntegerRules(M);C=self.C=R.C;self.B=self.full.B;self.d=self.full.d
  # Full and successful charts have identical leaf and internal scale.
  # Untouched pairs all share the default weight (~s0) and output row.
  U=set(M.rows)|set(X.W.exponents)|set(X.masks)
  self.rows=[]
  for a,b in sorted(U):
   s=1<<(X.W.exponents.get((a,b),0)-self.full.lo)
   T=tuple((c,int(R.Q*q)*s)for c,q in enumerate(M.law(a,b))if c in X.get((a,b)))
   self.rows.append((a,b,T))
  self.default=tuple(v*R.G*self.full.s0 for v in R.B)
 def success_product(self,Z,A,B):
  # Positive exact touched/untouched factoring. Default fail removes mass
  # only semantically; full chart still includes the failed derivation.
  m=sum(A)*sum(B) if self.X.default else 0
  for a,b,T in self.rows:
   n=A[a]*B[b]
   if self.X.default:m-=n
   if n:
    for c,q in T:Z[c]+=n*q
  assert m>=0
  for c,q in enumerate(self.default):Z[c]+=m*q
 def word(self,w):
  if not w:raise ValueError('nonempty')
  n=len(w);C=self.C;A={};B={}
  for j,a in enumerate(w):
   x=[self.d*int(a==c)for c in range(C)]if 0<=a<C else list(self.B)
   A[j,j+1]=x;B[j,j+1]=x.copy()
  for k in range(2,n+1):
   for i in range(n-k+1):
    j=i+k;x=[0]*C;y=[0]*C
    for q in range(i+1,j):
     self.full.add_product(x,A[i,q],A[q,j]);self.success_product(y,B[i,q],B[q,j])
    assert all(0<=a<=b for a,b in zip(y,x));A[i,j]=x;B[i,j]=y
  return A[0,n],B[0,n]
 def laws(self,D,deadline=float('inf')):
  P={}
  for w in sorted({w for d in D for w,n in d}):
   if perf_counter()>=deadline:return None
   P[w]=self.word(w)
  out={}
  for d in D:
   if not d or len({len(w)for w,n in d})!=1 or any(not isinstance(n,int)or n<=0 for w,n in d):raise ValueError('same leaf count/positive path multiplicity')
   A=[0]*self.C;B=[0]*self.C
   for w,n in d:
    for c,(x,y) in enumerate(zip(*P[w])):A[c]+=n*x;B[c]+=n*y
   Z=sum(A);assert Z>0 and sum(B)<=Z
   S=tuple(F(v,Z)for v in B);s=sum(S);q=tuple(v+(1-s)*b for v,b in zip(S,self.X.W.model.base));assert sum(q)==1
   out[d]=(q,s,S)
  return out

def control():
 from random import Random
 from functools import lru_cache
 from binary_composition_learning import Model,normalize
 from weighted_composition_chart import slow
 r=Random(5);checks=0
 for C in (2,3,4):
  M=Model(tuple(bytes([c])for c in range(C)),normalize(range(1,C+1)),{(0,1):(0,2,(1,3))});W=Weighted(M,{(0,1):2,(1,0):-1})
  for default in (0,1):
   d0=tuple(range(C))if default else ();K={(a,b):tuple(c for c in range(C)if r.randrange(2))for a in range(C)for b in range(C)};K={p:v for p,v in K.items()if v!=d0}
   X=WSC(W,default,K);assert WSC.read(X.wire()).wire()==X.wire();R=WSCChart(X)
   for n in range(1,6):
    for _ in range(3):
     w=tuple(r.randrange(-1,C)for j in range(n));d=((w,1),);q,s,S=R.laws([d])[d]
     @lru_cache(None)
     def rec(i,j):
      if j==i+1:return tuple(F(int(w[i]==c))for c in range(C))if w[i]>=0 else M.base
      z=[F(0)]*C
      for k in range(i+1,j):
       A,B=rec(i,k),rec(k,j)
       for a,p in enumerate(A):
        for b,t in enumerate(B):
         for c in X.get((a,b)):z[c]+=p*t*F(2)**W.exponents.get((a,b),0)*M.law(a,b)[c]
      return tuple(z)
     v=rec(0,n);den=sum(slow(W,w));u=tuple(x/den for x in v);assert u==S and sum(u)==s
     U=WSCChart(WSC(W,1,{})).laws([d])[d][0];V=WSCChart(WSC(W,0,{})).laws([d])[d][0]
     assert U==normalize(slow(W,w))
     if n>1:assert V==M.base
     checks+=1
 print(dict(status='PASS',exact_dual_chart_controls=checks,scope='constructed rational, no data'))
if __name__=='__main__':control()
