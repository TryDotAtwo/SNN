"""Simultaneous exact observable quotient of finite compositional operators.
General finite rational linear/probabilistic representations, no data.
No enumeration of words beyond a generated reachable linear basis.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from time import perf_counter

def rowmul(v,M):return tuple(sum(a*M[i][j] for i,a in enumerate(v))for j in range(len(M[0])))
@dataclass(frozen=True)
class Rep:
 alpha:tuple
 ops:tuple # common alphabet order, each square
 emit:tuple # d x output_count
 wire:bytes
 def validate(self,k=None):
  d=len(self.alpha);L=len(self.emit[0])if self.emit else 0
  if not d or not L or len(self.emit)!=d or any(len(r)!=L for r in self.emit) or any(len(A)!=d or any(len(r)!=d for r in A)for A in self.ops)or k is not None and len(self.ops)!=k:raise ValueError('shape')
  if any(not isinstance(x,(int,F)) for x in self.alpha) or any(not isinstance(x,(int,F)) for A in (*self.ops,self.emit) for r in A for x in r):raise ValueError('exact rational entries required')
  return d,L

def quotient(models,*,time_cap=None):
 """A signature groups identical full word laws when closed, or provisional
 groups at resource stop. Different signatures always prove distinction.
 cheapest is safe only for certified closed equivalence classes; no
 statistical identifiability claim. Time cap soft, rational limb cost unbounded.
 """
 t0=perf_counter();R=tuple(models)
 if not R:raise ValueError('empty')
 k=len(R[0].ops);sizes=[m.validate(k)for m in R];L=sizes[0][1]
 if any(l!=L for _,l in sizes):raise ValueError('output alphabet')
 dims=[d for d,_ in sizes];D=sum(dims);off=[0]
 for d in dims:off.append(off[-1]+d)
 def evolve(v,a):return tuple(x for m,i,j in zip(R,off,off[1:])for x in rowmul(v[i:j],m.ops[a]))
 def outputs(v):return tuple(rowmul(v[i:j],m.emit)for m,i,j in zip(R,off,off[1:]))
 echelon={};B=[];W=[];S=[[]for _ in R];work=0
 def add(v,w):
  u=list(map(F,v))
  for p,b in sorted(echelon.items()):
   f=u[p]
   if f:u=[x-f*y for x,y in zip(u,b)]
  p=next((i for i,x in enumerate(u)if x),None)
  if p is None:return False
  q=u[p];echelon[p]=tuple(x/q for x in u);B.append(v);W.append(w)
  for a,f in zip(S,outputs(v)):a.append(f)
  return True
 def groups():
  G=defaultdict(list)
  for j,s in enumerate(S):G[tuple(s)].append(j)
  return tuple(sorted((tuple(v)for v in G.values()),key=lambda v:v[0]))
 init=tuple(F(x)for m in R for x in m.alpha);add(init,())
 j=0;closed=False;reason='resource cap'
 while True:
  G=groups()
  if all(len(g)==1 for g in G):closed=True;reason='all pairs distinguished';break
  if j==len(B):closed=True;reason='reachable subspace invariant';break
  if time_cap is not None and perf_counter()-t0>=time_cap:break
  for a in range(k):
   add(evolve(B[j],a),W[j]+(a,));work+=1
  j+=1
 G=groups();reps=tuple(min(g,key=lambda i:(len(R[i].wire),R[i].wire,i))for g in G)if closed else None
 return dict(closed=closed,reason=reason,classes=G,cheapest=reps,basis_words=tuple(W),signatures=tuple(tuple(s)for s in S),dimension=len(B),ambient_dimension=D,operator_applications=work,seconds=perf_counter()-t0)

def distinguish(z,i,j):
 return next((w for w,a,b in zip(z['basis_words'],z['signatures'][i],z['signatures'][j])if a!=b),None)

def predict(M,w):
 v=M.alpha
 for a in w:v=rowmul(v,M.ops[a])
 return rowmul(v,M.emit)

def control():
 from random import Random
 from itertools import product
 r=Random(131);pairs=0;words=0
 def prob(d):
  a=tuple(r.randrange(1,5)for _ in range(d));s=sum(a);return tuple(F(x,s)for x in a)
 for K in range(1,4):
  R=[]
  for t in range(5):
   d=r.randrange(1,4);R.append(Rep(prob(d),tuple(tuple(prob(d)for _ in range(d))for _ in range(K)),tuple(prob(2)for _ in range(d)),bytes([t])*t))
  # exact coordinate permutation and expensive duplicate, must group with source.
  m=R[1];p=tuple(reversed(range(len(m.alpha))));R.append(Rep(tuple(m.alpha[i]for i in p),tuple(tuple(tuple(A[i][j]for j in p)for i in p)for A in m.ops),tuple(m.emit[i]for i in p),b'more costly'))
  z=quotient(R);assert z['closed'] and z['dimension']<=z['ambient_dimension']
  for i in range(len(R)):
   for j in range(i):
    same=any(i in g and j in g for g in z['classes']);w=distinguish(z,i,j)
    if same:
     assert w is None
     for n in range(4):
      for v in product(range(K),repeat=n):assert predict(R[i],v)==predict(R[j],v);words+=1
    else:assert w is not None and predict(R[i],w)!=predict(R[j],w)
    pairs+=1
 print(dict(status='PASS',pair_controls=pairs,short_word_controls=words,scope='algebraic, not a training or benchmark result'))
if __name__=='__main__':control()
