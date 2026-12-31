"""Exact affine recognition on the actual normalized reachable states of a
finite signed raw prefix representation. Symmetric square Krylov closure,
not unrolling all words. Full-support proper law is an explicit contract.
"""
from signed_hankel_native import F,dot,rm,mv,mm,inverse
from collections import deque

class Span:
 def __init__(self):self.P={}
 def add(self,v):
  x=list(v)
  for j,y in sorted(self.P.items()):
   c=x[j]
   if c:x=[a-c*b for a,b in zip(x,y)]
  p=next((k for k,a in enumerate(x)if a),None)
  if p is None:return False
  c=x[p];self.P[p]=tuple(a/c for a in x);return True

def closure(alpha,M,encode):
 S=Span();V=[alpha];assert S.add(encode(alpha));q=deque(V)
 while q:
  x=q.popleft()
  for A in M:
   y=rm(x,A)
   if S.add(encode(y)):V.append(y);q.append(y)
 return V
def affine_maps(model):
 A,alpha,M,omega=model;r=len(alpha)
 V=closure(alpha,M,tuple)
 if len(V)!=r:return None,dict(status='reduce reachable span first',rank=len(V))
 def normal(x):
  q=dot(x,omega)
  if q<=0:raise ValueError('full support')
  return tuple(y/q for y in x)
 H=tuple(normal(x)for x in V);I=inverse(H)
 B=tuple(mm(I,tuple(normal(rm(x,X))for x in H))for X in M)
 E=closure(alpha,M,lambda x:tuple(x[i]*x[j]for i in range(r)for j in range(i,r)))
 assert len(E)<=r*(r+1)//2
 ok=[]
 for X,Y in zip(M,B):
  assert mv(Y,omega)==omega
  good=True
  for x in E:
   s=dot(x,omega);u=rm(x,X);t=dot(u,omega);v=rm(x,Y)
   if s<=0 or t<=0:raise ValueError('full support')
   if tuple(s*a for a in u)!=tuple(t*a for a in v):good=False;break
  ok.append(Y if good else None)
 return tuple(ok),dict(status='complete affine on reachable state',linear_rank=len(V),quadratic_rank=len(E),affine=sum(x is not None for x in ok),symbols=len(M))
