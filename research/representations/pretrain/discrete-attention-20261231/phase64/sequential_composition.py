"""Proper weighted sequential latent operator route, exact shortest-DAG
forward compiler. A different architecture from all-bracket WCA, not
declared equivalent unless a structural identity proves that.
Rows/weights shared, raw literal/COPY reserve external."""
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
from weighted_composition_chart import Weighted,WeightedRules
from binary_composition_learning import layer_dag,normalize,uv,readuv
class Sequential:
 def __init__(self,W):self.W=W
 def wire(self):
  w=self.W.wire();return b'SQC1'+uv(len(w))+w
 @classmethod
 def read(cls,z):
  assert z[:4]==b'SQC1';n,p=readuv(z,4);W=Weighted.read(z[p:p+n]);p+=n;X=cls(W);assert p==len(z)and X.wire()==z;return X
class SequentialRules:
 def __init__(self,X):self.X=X;self.R=WeightedRules(X.W);self.C=self.R.C
 def leaf(self,a):
  return [self.R.d*int(a==c)for c in range(self.C)]if 0<=a<self.C else list(self.R.B)
 def word(self,w):
  if not w:raise ValueError('nonempty')
  A=self.leaf(w[0])
  for a in w[1:]:
   B=[0]*self.C;self.R.add_product(B,A,self.leaf(a));A=B
  return A
 def laws(self,D,deadline=float('inf')):
  P={}
  for w in sorted({w for d in D for w,n in d}):
   if perf_counter()>=deadline:return None
   P[w]=self.word(w)
  Q={}
  for d in D:
   assert d and len({len(w)for w,n in d})==1 and all(n>0 for w,n in d)
   Z=[0]*self.C
   for w,n in d:
    for j,k in enumerate(P[w]):Z[j]+=n*k
   Q[d]=normalize(Z)
  return Q
 def graph(self,e,s,t):
  L,E,V=layer_dag(e,s,t)
  if L is None or not L:return None,dict(route='literal fallback',depth=L)
  G=defaultdict(list)
  for u,v,a in E:G[u].append((v,a))
  X=defaultdict(lambda:[0]*self.C);ops=0
  for v,a in G[s]:
   for j,k in enumerate(self.leaf(a)):X[v][j]+=k
  for k in range(1,L):
   for u in V[k]:
    for v,a in G[u]:
     self.R.add_product(X[v],X[u],self.leaf(a));ops+=1
  return normalize(X[t]),dict(route='exact sequential shortest-DAG',depth=L,edge_contractions=ops)
def control():
 from binary_composition_learning import Model,normalize
 from random import Random
 r=Random(33);n=0
 for C in (2,3,4):
  W=Weighted(Model(tuple(bytes([i])for i in range(C)),normalize(range(1,C+1)),{(0,1):(0,2,(1,3))}),{(0,1):2,(1,0):-1});Q=SequentialRules(Sequential.read(Sequential(W).wire()))
  for L in range(1,6):
   for j in range(5):
    w=tuple(r.randrange(-1,C)for k in range(L));X= W.model.base if w[0]<0 else tuple(F(int(c==w[0]))for c in range(C))
    for a in w[1:]:
     Y=W.model.base if a<0 else tuple(F(int(c==a))for c in range(C))
     Z=[F(0)]*C
     for i,p in enumerate(X):
      for k,q in enumerate(Y):
       for c,t in enumerate(W.model.law(i,k)):Z[c]+=p*q*F(2)**W.exponents.get((i,k),0)*t
     X=Z
    d=((w,1),);p=normalize(X)
    assert Q.laws([d])[d]==p==Q.graph(tuple((i,i+1,a)for i,a in enumerate(w)),0,L)[0];n+=1
 print(dict(status='PASS',exact_reference_and_DAG=n,scope='constructed source only'))
if __name__=='__main__':control()
