"""Proper graph-path compositional probability and exact tied operator edits.
Input graph edge/label structure is public model input; no dataset or parser.
Finite rational reference, no GPU or complexity-in-bit-length claim.
"""
from fractions import Fraction as F
from signed_hankel_native import mm,tr,rref,rm
from rational_positional_shift import inverse
from dataclasses import dataclass
from collections import defaultdict

def M0(n,m):return tuple(tuple(F(0)for _ in range(m))for _ in range(n))
def eye(n):return tuple(tuple(F(i==j)for j in range(n))for i in range(n))
def add(A,B):return tuple(tuple(x+y for x,y in zip(a,b))for a,b in zip(A,B))
def sub(A,B):return tuple(tuple(x-y for x,y in zip(a,b))for a,b in zip(A,B))
def scale(A,c):return tuple(tuple(c*x for x in r)for r in A)
def kron(A,B):return tuple(tuple(x*y for x in a for y in b)for a in A for b in B)
def stochastic(A):return bool(A) and all(A[0] and len(r)==len(A[0])and min(r)>=0 and sum(r)==1 for r in A)
def rank_factor(A):
 # Exact column basis U and coordinates V from a single row-reduction.
 R,J=rref(A,len(A[0]));r=len(J)
 U=tuple(tuple(a[j]for j in J)for a in A);V=tuple(tuple(R[i])for i in range(r))
 return U,V,r
@dataclass
class Graph:
 vertices:int
 edges:tuple # (source,dest,label,positive weight) graph input
 source:int
 target:int
 def routes(self,k):
  n=self.vertices;s,t=self.source,self.target
  if not 0<=s<n or not 0<=t<n or k<1:raise ValueError('graph')
  # The graph route does not depend on hidden state. Vertices with no
  # route to target can only emit fallback (including infinite walks),
  # so collapse them exactly before allocating any hidden product state.
  R={t}
  for u,v,l,w in self.edges:
   if not 0<=u<n or not 0<=v<n or not 0<=l<k or F(w)<=0:raise ValueError('edge')
  while True:
   S=R|{u for u,v,l,w in self.edges if v in R}
   if S==R:break
   R=S
  I=sorted(R-{t});ix={v:i for i,v in enumerate(I)};q=len(I)
  W=[ [ [F(0)]*q for _ in I] for _ in range(k)];Z=[[F(0)]*q for _ in range(k)];tot=defaultdict(F);fail=[F(0)]*q
  for u,v,l,w in self.edges:
   if u in ix:tot[u]+=F(w)
  for u,v,l,w in self.edges:
   if u not in ix:continue
   a=F(w)/tot[u];j=ix[u]
   if v==t:Z[l][j]+=a
   elif v in ix:W[l][j][ix[v]]+=a
   else:fail[j]+=a
  assert all(sum(sum(A[j])for A in W)+sum(z[j]for z in Z)+fail[j]==1 for j in range(q))
  return I,ix,tuple(tuple(tuple(r)for r in A)for A in W),tuple(tuple(z)for z in Z),tuple(fail)

class PathLaw:
 def __init__(self,g,ops,alpha,E,base,survival):
  self.g=g;self.ops=tuple(tuple(tuple(map(F,r))for r in A)for A in ops);self.alpha=tuple(map(F,alpha));self.E=tuple(tuple(map(F,r))for r in E);self.base=tuple(map(F,base));self.sigma=F(survival)
  d=len(alpha);C=len(base);self.d=d;self.C=C
  if not d or not C or not 0<=self.sigma<=1 or not stochastic((self.alpha,))or not stochastic((self.base,))or not stochastic(self.E)or len(self.E)!=d or len(self.E[0])!=C or any(not stochastic(A)or len(A)!=d or len(A[0])!=d for A in self.ops):raise ValueError('proper row contract')
  I,ix,W,Z,fail=g.routes(len(ops));self.I=I;self.ix=ix;self.W=W;self.Z=Z;self.fail=fail;n=len(I)*d;self.n=n
  if g.source==g.target:self.Ainv=None;self.prob=rm(self.alpha,self.E);return
  if g.source not in ix:self.Ainv=None;self.prob=self.base;return
  # Every retained vertex reaches the absorbing target through a finite
  # path of positive graph probabilities, independent of hidden state.
  # Thus even sigma=1 is transient on this finite quotient. Departures
  # to collapsed no-target components exactly receive fallback mass.
  Q=M0(n,n);B=tuple(tuple(v*(1-self.sigma+self.sigma*fail[i//d])for v in self.base)for i in range(n))
  for A,w,z in zip(self.ops,W,Z):
   Q=add(Q,scale(kron(w,A),self.sigma));B=add(B,scale(kron(tuple((v,)for v in z),mm(A,self.E)),self.sigma))
  assert all(sum(a)+sum(b)==1 for a,b in zip(Q,B));self.Q=Q;self.B=B;self.A=sub(eye(n),Q);self.Ainv=inverse(self.A);self.start=tuple(self.alpha[i%d]if self.I[i//d]==g.source else F(0)for i in range(n));self.prob=rm(rm(self.start,self.Ainv),B);assert min(self.prob)>=0 and sum(self.prob)==1
 def update(self,l,A,force=None):
  if not 0<=l<len(self.ops):raise ValueError('label index')
  A=tuple(tuple(map(F,r))for r in A)
  if len(A)!=self.d or not stochastic(A)or len(A[0])!=self.d:raise ValueError('replacement proper row contract')
  if self.Ainv is None:return self.prob,dict(route='source target or no-target fallback',rank=0)
  D=sub(A,self.ops[l]);U,V,r=rank_factor(self.W[l]);P,R,s=rank_factor(D);rank=r*s
  Z=tuple((v,)for v in self.Z[l]);B=add(self.B,scale(kron(Z,mm(D,self.E)),self.sigma))
  # Since Δ preserves row sums and all graph routing, exact transience
  # admission is unchanged and every candidate is a proper law.
  if not rank or not self.sigma:return rm(rm(self.start,self.Ainv),B),dict(route='zero internal edit',rank=0)
  n=self.n;C=self.C;k=rank
  # Named arithmetic proxy for the *actual dense reference* operations,
  # per-candidate after reusable incumbent inverse. Not a wall prediction.
  wood=n*n*k+2*n*k*k+k**3+n*n*C+k*n*C+k*k*C+n*k*C+n*C
  direct=n**3+n*n*C+n*C
  use=force=='woodbury' or force is None and wood<direct
  if force not in (None,'direct','woodbury'):raise ValueError('route')
  if use:
   L=scale(kron(U,P),self.sigma);H=kron(V,R);Y=mm(self.Ainv,L);T=inverse(sub(eye(k),mm(H,Y)));F0=mm(self.Ainv,B);F1=add(F0,mm(mm(Y,T),mm(H,F0)));p=rm(self.start,F1);route='woodbury'
  else:p=rm(rm(self.start,inverse(sub(self.A,scale(kron(self.W[l],D),self.sigma)))),B);route='direct'
  assert min(p)>=0 and sum(p)==1
  return p,dict(route=route,rank=k,ambient=n,named_woodbury=wood,named_direct=direct)

def control():
 from random import Random
 r=Random(42);N=0;small=0
 def row(d):
  a=[r.randrange(1,6)for _ in range(d)];return tuple(F(x,sum(a))for x in a)
 for n in (3,4,5):
  for d in (1,2,3):
   E=tuple(row(3)for _ in range(d));ops=tuple(tuple(row(d)for _ in range(d))for _ in range(2));g=Graph(n,tuple((i,j,l,F(r.randrange(1,4)))for i in range(n-1)for j in range(n)for l in range(2)if r.randrange(3)==0 or j==n-1),0,n-1);a=row(d);b=row(3)
   for sig in (F(1,2),F(1)):
    S=PathLaw(g,ops,a,E,b,sig)
    for l in range(2):
     A=list(ops[l]);A[r.randrange(d)]=row(d);A=tuple(A);O=list(ops);O[l]=A;X=PathLaw(g,O,a,E,b,sig)
     p,f=S.update(l,A,force='woodbury');q,h=S.update(l,A,force='direct');u,k=S.update(l,A);assert p==q==u==X.prob;N+=1;small+=k['route']=='woodbury'
 # Closed cycle with no target path is a legitimate fallback, sigma=1.
 A=((F(1),),);g=Graph(4,((0,1,0,1),(0,2,0,1),(1,3,0,1),(2,2,0,1)),0,3);P=PathLaw(g,(A,),(F(1),),((F(1),F(0)),),(F(0),F(1)),F(1));assert P.prob==(F(1,2),F(1,2))
 g=Graph(4,g.edges,2,3);P=PathLaw(g,(A,),(F(1),),((F(1),F(0)),),(F(0),F(1)),F(1));assert P.prob==(F(0),F(1))
 print(dict(status='PASS',exact_all_use_update_controls=N,adaptive_woodbury_choices=small,scope='algebraic source-only, no fit or speed claim'))
if __name__=='__main__':control()
