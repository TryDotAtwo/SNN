"""Failure-aware sparse latent composition. Missing pair is FAIL, not an
intermediate uniform/base semantic row. No target-specific proof masks.
All bracket/shortest-path derivations averaged with explicit failed mass;
final prior fallback makes a proper law. Source-only chart/codec."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd,lcm,comb
from functools import reduce
from collections import defaultdict
from binary_composition_learning import uv,readuv,normalize,reduced,layer_dag

@dataclass
class SuccessModel:
 symbols:tuple
 base:tuple
 rows:dict # (a,b)->(fail_ticket,tuple((output,ticket),...)), absent=FAIL
 def wire(self):
  C=len(self.symbols);z=bytearray(b'PSC1'+uv(C))
  for s in self.symbols:z+=uv(len(s))+s
  for n in reduced(self.base):z+=uv(n)
  z+=uv(len(self.rows))
  for (a,b),(f,R) in sorted(self.rows.items()):
   assert 0<=a<C and 0<=b<C and f>=0 and R and len({c for c,t in R})==len(R) and tuple(sorted(R))==R
   assert all(0<=c<C and t>0 for c,t in R);g=reduce(gcd,[f]+[t for c,t in R])
   z+=uv(a*C+b)+uv(f//g)+uv(len(R))
   for c,t in R:z+=uv(c)+uv(t//g)
  return bytes(z)
 @classmethod
 def read(cls,z):
  if z[:4]!=b'PSC1':raise ValueError('magic')
  C,p=readuv(z,4);S=[];B=[];R={}
  for _ in range(C):n,p=readuv(z,p);S.append(z[p:p+n]);p+=n
  for _ in range(C):n,p=readuv(z,p);B.append(n)
  assert C and len(set(S))==C and min(B)>0
  n,p=readuv(z,p)
  for _ in range(n):
   j,p=readuv(z,p);f,p=readuv(z,p);k,p=readuv(z,p);V=[]
   for _ in range(k):c,p=readuv(z,p);t,p=readuv(z,p);V.append((c,t))
   q=divmod(j,C);assert q not in R;R[q]=(f,tuple(V))
  M=cls(tuple(S),normalize(B),R)
  if p!=len(z)or M.wire()!=z:raise ValueError('canonical')
  return M
 def row(self,a,b):
  f,R=self.rows.get((a,b),(1,()))
  D=f+sum(t for c,t in R);return dict((c,F(t,D))for c,t in R)

class SuccessRules:
 def __init__(self,M):
  M=SuccessModel.read(M.wire());self.M=M;self.C=len(M.symbols);self.B=reduced(M.base);self.d=sum(self.B)
  self.D=lcm(*(f+sum(t for c,t in R)for f,R in M.rows.values()))if M.rows else 1
  self.R=tuple((a,b,tuple((c,t*(self.D//(f+sum(t for c,t in R))))for c,t in R))for (a,b),(f,R)in sorted(M.rows.items()))
 def add(self,Z,A,B):
  for a,b,T in self.R:
   w=A[a]*B[b]
   if w:
    for c,t in T:Z[c]+=w*t
 def word(self,w):
  if not w:raise ValueError('nonempty')
  D={};C=self.C
  for j,a in enumerate(w):D[j,j+1]=[self.d*int(a==c)for c in range(C)]if 0<=a<C else list(self.B)
  for k in range(2,len(w)+1):
   for i in range(len(w)-k+1):
    j=i+k;z=[0]*C
    for m in range(i+1,j):self.add(z,D[i,m],D[m,j])
    D[i,j]=z
  return tuple(D[0,len(w)])
 def law(self,d):
  if not d or len({len(w)for w,k in d})!=1:raise ValueError('common leaf count')
  n=len(d[0][0]);Z=[0]*self.C
  for w,k in d:
   if k<=0:raise ValueError('positive path mult')
   for c,t in enumerate(self.word(w)):Z[c]+=k*t
  Cn=comb(2*(n-1),n-1)//n;den=sum(k for w,k in d)*Cn*self.d**n*self.D**(n-1)
  P=tuple(F(x,den)for x in Z);s=sum(P);assert 0<=s<=1
  return tuple(x+(1-s)*b for x,b in zip(P,self.M.base)),s,P
 def graph(self,e,s,t):
  L,E,V=layer_dag(e,s,t);C=self.C
  if L is None or not L:return self.M.base,F(0),(F(0),)*C
  D=defaultdict(lambda:[0]*C);W=defaultdict(int)
  for u,v,a in E:
   z=D[u,v];W[u,v]+=1
   if 0<=a<C:z[a]+=self.d
   else:
    for j,b in enumerate(self.B):z[j]+=b
  for k in range(2,L+1):
   for i in range(L-k+1):
    j=i+k
    for m in range(i+1,j):
     for u in V[i]:
      for v in V[j]:
       for w in V[m]:
        A=D.get((u,w));B=D.get((w,v))
        if A is None or B is None:continue
        self.add(D[u,v],A,B);W[u,v]+=W[u,w]*W[w,v]
  den=W[s,t]*self.d**L*self.D**(L-1);P=tuple(F(x,den)for x in D[s,t]);q=sum(P);assert 0<=q<=1
  return tuple(x+(1-q)*b for x,b in zip(P,self.M.base)),q,P

def check():
 from random import Random
 from functools import lru_cache
 r=Random(32);n=0
 for C in (2,3,4):
  M=SuccessModel(tuple(bytes([j])for j in range(C)),normalize(range(1,C+1)),{(0,1):(0,((0,1),)),(1,0):(1,((1,2),))})
  R=SuccessRules(M)
  for L in range(1,7):
   for _ in range(6):
    w=tuple(r.randrange(-1,C)for _ in range(L))
    @lru_cache(None)
    def ref(i,j):
     if j==i+1:return tuple(F(int(w[i]==c))for c in range(C))if w[i]>=0 else M.base
     z=[F(0)]*C
     for k in range(i+1,j):
      A,B=ref(i,k),ref(k,j)
      for a,p in enumerate(A):
       for b,q in enumerate(B):
        for c,h in M.row(a,b).items():z[c]+=p*q*h
     return tuple(z)
    den=comb(2*(L-1),L-1)//L;P=tuple(x/den for x in ref(0,L));q=sum(P)
    a,s,Z=R.law(((w,1),));assert s==q and tuple(Z)==P and sum(a)==1
    assert R.graph(tuple((j,j+1,x)for j,x in enumerate(w)),0,L)==(a,s,Z);n+=1
 print(dict(status='PASS',exact_failure_mass_and_graph_checks=n))
if __name__=='__main__':check()
