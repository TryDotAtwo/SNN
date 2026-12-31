"""Exact rational relative-shift kernel attention with fixed-dimensional
additive memory, and certified finite-rank polynomial softmax approximation.
"""
from fractions import Fraction as F
from math import comb,factorial
from rational_positional_shift import dot,mv,metric
from signed_hankel_native import mm,tr
from itertools import product

def ceilq(q):
 q=F(q);return -((-q.numerator)//q.denominator)

def poly_degree(R,epsilon):
 """e^(2R) <= 2^ceil(3R), ln2>2/3; relative Taylor tail bound."""
 R=F(R);e=F(epsilon)
 if R<0 or not 0<e<1:raise ValueError('contract')
 p=0;u=F(2)**ceilq(3*R)*R
 while u>e:
  p+=1;u*=R/(p+1)
 return p,u
def feature_dim(d,p):
 return comb(d+p,p)
def poly_exp(x,p):
 q=F(1);s=q
 for k in range(1,p+1):q*=F(x)/k;s+=q
 return s

class LinearAttention:
 """K(q,k,age)=beta+<q,U^age k>_G; V each a probability vector.
 Positivity is a caller-declared norm margin and independently verified
 at append/readout. U is exact rational orthogonal in G.
 """
 def __init__(self,U,G,beta,Q2,K2,vocab):
  self.U=tuple(tuple(map(F,a))for a in U);self.G=tuple(tuple(map(F,a))for a in G);self.beta=F(beta);self.Q2=F(Q2);self.K2=F(K2)
  d=len(G)
  from signed_hankel_native import spd
  if not spd(self.G)or mm(mm(tr(self.U),self.G),self.U)!=self.G:raise ValueError('isometry')
  if beta<=0 or Q2<0 or K2<0 or self.beta*self.beta<=self.Q2*self.K2:raise ValueError('strict kernel margin')
  self.d=d;self.vocab=vocab;self.C=[F(0)]*vocab;self.S=[[F(0)]*vocab for _ in range(d)];self.n=0
 def append(self,k,v):
  k=tuple(map(F,k));v=tuple(map(F,v))
  if len(k)!=self.d or len(v)!=self.vocab or min(v)<0 or sum(v)!=1 or metric(self.G,k,k)>self.K2:raise ValueError('key/value contract')
  self.S=[[a+x*y for a,y in zip(row,v)]for row,x in zip(mm(self.U,self.S),k)]
  self.C=[a+b for a,b in zip(self.C,v)];self.n+=1
 def read(self,q):
  q=tuple(map(F,q))
  if len(q)!=self.d or metric(self.G,q,q)>self.Q2:raise ValueError('query contract')
  if not self.n:return None
  w=mv(self.G,q);z=[self.beta*c+dot(w,a)for c,a in zip(self.C,zip(*self.S))]
  if any(x<0 for x in z)or sum(z)<=0:raise AssertionError('kernel')
  return tuple(a/sum(z)for a in z)

def direct(U,G,beta,H,q):
 if not H:return None
 V=[F(0)]*len(H[0][1])
 for j,(k,v) in enumerate(H):
  for _ in range(len(H)-1-j):k=mv(U,k)
  a=F(beta)+metric(G,q,k);V=[x+a*y for x,y in zip(V,v)]
 return tuple(a/sum(V)for a in V)
def control():
 from random import Random
 r=Random(51);U=((F(3,5),F(-4,5)),(F(4,5),F(3,5)));G=((F(1),F(0)),(F(0),F(1)));B=F(2);A=LinearAttention(U,G,B,1,1,5);H=[];N=0
 for _ in range(45):
  k=tuple(F(r.randrange(-5,6),10)for i in range(2))
  j=r.randrange(5);v=tuple(F(i==j)for i in range(5));A.append(k,v);H.append((k,v))
  q=tuple(F(r.randrange(-5,6),10)for i in range(2))
  assert A.read(q)==direct(U,G,B,H,q);N+=1
 p,e=poly_degree(F(2),F(1,1000))
 return dict(exact_streams=N,degree_R2_eps1e3=p,relative_upper=str(e),feature_dim_d2=feature_dim(2,p))
if __name__=='__main__':print(control())

class ResourceCap(Exception):pass
def multiindices(d,p):
 def exact(n,k):
  if n==1:yield (k,);return
  for i in range(k+1):
   for z in exact(n-1,k-i):yield(i,)+z
 return tuple(a for n in range(p+1)for a in exact(d,n))
def monomial(v,a):
 q=F(1)
 for x,n in zip(v,a):q*=x**n
 return q
def symmetric_shift(U,E,max_edges=None):
 """Sparse rational substitution phi(Uk)=T phi(k), exact degree blocks."""
 d=len(U);z=(0,)*d;I={a:i for i,a in enumerate(E)};R=[];edges=0
 for a in E:
  P={z:F(1)}
  for i,n in enumerate(a):
   for _ in range(n):
    Q={}
    for b,c in P.items():
     for j,u in enumerate(U[i]):
      if u:
       x=b[:j]+(b[j]+1,)+b[j+1:];Q[x]=Q.get(x,F(0))+u*c
    P={b:c for b,c in Q.items()if c}
  R.append(tuple(sorted((I[b],c)for b,c in P.items())));edges+=len(P)
  if max_edges is not None and edges>max_edges:raise ResourceCap('sparse operator capacity')
 return tuple(R)
class PolynomialAttention:
 def __init__(self,U,G,Q2,K2,R,eps,vocab,max_features=None,max_edges=None):
  self.U=tuple(tuple(map(F,a))for a in U);self.G=tuple(tuple(map(F,a))for a in G);self.Q2=F(Q2);self.K2=F(K2)
  self.d=len(G);self.vocab=vocab;R=F(R);self.degree,self.error=poly_degree(R,eps)
  from signed_hankel_native import spd
  if self.d<1 or vocab<1 or self.Q2<0 or self.K2<0 or R*R<self.Q2*self.K2 or not spd(self.G)or mm(mm(tr(self.U),self.G),self.U)!=self.G:raise ValueError('contract')
  n=feature_dim(self.d,self.degree)
  if max_features is not None and n>max_features:raise ResourceCap('feature capacity')
  self.E=multiindices(self.d,self.degree);assert len(self.E)==n
  self.T=symmetric_shift(self.U,self.E,max_edges);self.S=[(F(0),)*vocab for _ in self.E]
  self.den=tuple(prod_int(factorial(x)for x in a)for a in self.E);self.n=0
 def append(self,k,v):
  k=tuple(map(F,k));v=tuple(map(F,v))
  if len(k)!=self.d or len(v)!=self.vocab or min(v)<0 or sum(v)!=1 or metric(self.G,k,k)>self.K2:raise ValueError('key/value')
  S=[];phi=tuple(monomial(k,a)for a in self.E)
  for j,row in enumerate(self.T):
   S.append(tuple(sum(c*self.S[i][h]for i,c in row)+phi[j]*v[h]for h in range(self.vocab)))
  self.S=S;self.n+=1
 def read(self,q):
  q=tuple(map(F,q))
  if len(q)!=self.d or metric(self.G,q,q)>self.Q2:raise ValueError('query')
  if not self.n:return None
  w=mv(self.G,q);p=tuple(monomial(w,a)/b for a,b in zip(self.E,self.den))
  z=tuple(sum(a*self.S[i][j]for i,a in enumerate(p))for j in range(self.vocab))
  assert all(x>=0 for x in z)and sum(z)>0
  return tuple(a/sum(z)for a in z)
def prod_int(x):
 n=1
 for a in x:n*=a
 return n
def direct_polynomial(U,G,H,q,p):
 if not H:return None
 V=[F(0)]*len(H[0][1])
 for j,(k,v) in enumerate(H):
  for _ in range(len(H)-1-j):k=mv(U,k)
  a=poly_exp(metric(G,q,k),p);V=[x+a*y for x,y in zip(V,v)]
 return tuple(a/sum(V)for a in V)
