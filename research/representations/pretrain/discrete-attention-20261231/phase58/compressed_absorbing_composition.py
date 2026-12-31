"""Exact boundary-space absorbing composition, including sigma=1 Abel
limit without materializing the spelling graph. Input nonnegative normalized
factorization is a semantic contract supplied by raw parser/compiler.
"""
from fractions import Fraction as F
from signed_hankel_native import mm,rm,rref,solve,tr
from rational_positional_shift import inverse
from absorbing_composition import M0,eye,add,sub,scale,kron,rank_factor,stochastic

def group_solution(A,B):
 """A has semisimple zero and B in im A. Y in im A solves AY=B
 uniquely. A² Z=B, Y=AZ. Exact arbitrary free coordinates irrelevant.
 """
 n=len(A);A2=mm(A,A);_,r0=rref(A,n);_,r1=rref(A2,n)
 if len(r0)!=len(r1):raise ValueError('nonsemisimple zero, invalid stochastic compression')
 Z=[]
 for b in tr(B):
  z=solve(A2,b,n)
  if z is None:raise ValueError('nonabsorbing forcing component, invalid contract')
  Z.append(z)
 Y=mm(A,tuple(zip(*Z)));assert mm(A,Y)==B
 return Y
class BoundaryLaw:
 def __init__(self,U,V,W,source,target_column,ops,alpha,E,base,sigma,*,reduced=None):
  """Reference constructor validates full factors. Production may use
  supplied exact G=VU and source/target rows via certified compiler.
  U rows normalized by full graph outgoing mass, V excludes target;
  target_column is the removed target incidence S[:,target].
  """
  U=tuple(tuple(map(F,r))for r in U);V=tuple(tuple(map(F,r))for r in V);W=tuple(tuple(tuple(map(F,r))for r in A)for A in W)
  d=len(alpha);C=len(base);alpha=tuple(map(F,alpha));E=tuple(tuple(map(F,r))for r in E);b=tuple(map(F,base));sigma=F(sigma);T=tuple(map(F,target_column));ops=tuple(tuple(tuple(map(F,r))for r in A)for A in ops)
  if not 0<=sigma<=1 or not stochastic((alpha,))or not stochastic(E)or not stochastic((b,))or len(E)!=d or len(E[0])!=C or len(W)!=len(ops)or not all(stochastic(M)and len(M)==len(M[0])==d for M in ops):raise ValueError('probability contract')
  if any(x<0 for A in (U,V,*W)for r in A for x in r)or min(T)<0:raise ValueError('nonnegative factors')
  m=len(U[0]);p=len(V);n=len(U)
  if not 0<=source<n or len(T)!=p or any(len(r)!=n for r in V) or any(len(A)!=m or any(len(r)!=p for r in A)for A in W):raise ValueError('factor shape')
  # Exact row normalization proof: each internal spelling has total
  # outgoing mass in [0,1], remaining mass explicitly fallback. Source-only reference uses factors,
  # not materialized spelling adjacency.
  vtot=tuple(sum(r)+t for r,t in zip(V,T));x=tuple(sum(sum(a*y for a,y in zip(A[i],vtot))for A in W)for i in range(m));tot=tuple(sum(a*y for a,y in zip(r,x))for r in U)
  if any(not 0<=x<=1 for x in tot):raise ValueError('full graph substochastic row')
  G=mm(V,U);G=kron(G,eye(d));H=tuple(tuple(y-v for y,v in zip(r,b))for r in E);T0=kron(tuple((t,)for t in T),H);u=kron((U[source],),(alpha,))[0]
  self.d=d;self.C=C;self.G=G;self.W=W;self.T=T0;self.u=u;self.b=b;self.ops=ops;self.sigma=sigma;self.m=m*d;self.p=p*d
  # Choose the smaller boundary product domain; exact same law either side.
  self.left=self.m<=self.p if reduced is None else bool(reduced)
  self.K=self.build(ops);self.A,self.D=self.system(self.K);self.inv=None
  try:self.inv=inverse(self.A);Y=mm(self.inv,self.D)
  except ValueError:
   if sigma!=1:raise
   Y=group_solution(self.A,self.D)
  self.answer=self.output(self.K,Y)
 def build(self,ops):
  K=M0(self.m,self.p)
  for W,A in zip(self.W,ops):K=add(K,kron(W,A))
  return scale(K,self.sigma)
 def system(self,K):
  if self.left:return sub(eye(self.m),mm(K,self.G)),mm(K,self.T)
  return sub(eye(self.p),mm(self.G,K)),self.T
 def output(self,K,Y):
  if not self.left:Y=mm(K,Y)
  delta=rm(self.u,Y);P=tuple(a+b for a,b in zip(self.b,delta));assert min(P)>=0 and sum(P)==1
  return P
 def replace(self,l,M):
  if not 0<=l<len(self.ops):raise ValueError('label index')
  M=tuple(tuple(map(F,r))for r in M)
  if not stochastic(M)or len(M)!=self.d or len(M[0])!=self.d:raise ValueError('row contract')
  Delta=sub(M,self.ops[l]);K=add(self.K,scale(kron(self.W[l],Delta),self.sigma));A,B=self.system(K)
  # Complete general exact solve. Reuse inverse when allowed; rank
  # selection by named reference cost, no arbitrary threshold.
  w,v,r=rank_factor(self.W[l]);p,q,s=rank_factor(Delta);k=r*s
  if k and self.inv is not None:
   L=scale(kron(w,p),self.sigma);R=kron(v,q)
   if self.left:R=mm(R,self.G)
   else:L=mm(self.G,L)
   n=len(A);C=self.C;wood=n*n*k+2*n*k*k+k**3+n*n*C+k*n*C+k*k*C+n*k*C;direct=n**3+n*n*C
   if wood<direct:
    try:
     Z=mm(self.inv,L);T=inverse(sub(eye(k),mm(R,Z)));Y0=mm(self.inv,B);Y=add(Y0,mm(mm(Z,T),mm(R,Y0)))
     assert mm(A,Y)==B;return self.output(K,Y),dict(route='rank update',rank=k)
    except ValueError:pass # edited singular sigma=1 -> certified group solve
  try:Y=mm(inverse(A),B);route='direct'
  except ValueError:
   if self.sigma!=1:raise
   Y=group_solution(A,B);route='Abel group solve'
  return self.output(K,Y),dict(route=route,rank=k)

def control():
 from absorbing_composition import Graph,PathLaw
 from random import Random
 r=Random(54);N=0;group=0
 def row(d):
  v=[r.randrange(1,7)for _ in range(d)];return tuple(F(x,sum(v))for x in v)
 # U=I normalized over adjacency, V identity without target, target
 # column selected. Add zero-to-target closed component to test Abel.
 for n in (3,4,5):
  for d in (1,2,3):
   for cyclic_dead in (False,True):
    E=tuple(row(2)for _ in range(d));ops=tuple(tuple(row(d)for _ in range(d))for _ in range(2));a=row(d);b=row(2)
    # n internal vertices plus target n; last internal may be closed.
    edges=[]
    for i in range(n):
     for j in range(n+1):
      if cyclic_dead and i==n-1 and j!=i:continue
      if r.randrange(2) or j==n or (cyclic_dead and i==n-1 and j==i):edges.append((i,j,r.randrange(2),1))
    tot=[sum(w for u,v,l,w in edges if u==i)for i in range(n)];U=tuple(tuple(F(i==j,tot[i]) for j in range(n))for i in range(n));V=tuple(tuple(F(i==j)for j in range(n))for i in range(n+1));T=tuple(F(i==n)for i in range(n+1));W=tuple(tuple(tuple(F(sum(w for u,v,k,w in edges if u==i and v==j and k==l))for j in range(n+1))for i in range(n))for l in range(2));g=Graph(n+1,tuple(edges),0,n)
    for sig in (F(1,2),F(1)):
     z=PathLaw(g,ops,a,E,b,sig).prob
     for left in (False,True):
      B=BoundaryLaw(U,V,W,0,T,ops,a,E,b,sig,reduced=left);assert B.answer==z;N+=1;group+=B.inv is None
      M=list(ops[0]);M[0]=row(d);M=tuple(M);P=list(ops);P[0]=M;assert B.replace(0,M)[0]==PathLaw(g,P,a,E,b,sig).prob;N+=1
 # Genuine low-rank boundary quotient: more spellings than either
 # boundary dimension, arbitrary repeated positive factors.
 for n,m,p in ((6,2,3),(7,4,2),(8,3,3)):
  d=2;E=tuple(row(2)for _ in range(d));ops=tuple(tuple(row(d)for _ in range(d))for _ in range(2));a=row(d);b=row(2)
  V=tuple(tuple(F(r.randrange(3))for _ in range(n))for _ in range(p));T=tuple(F(r.randrange(1,3))for _ in range(p));W=tuple(tuple(tuple(F(r.randrange(1,4))for _ in range(p))for _ in range(m))for _ in range(2));U0=tuple(tuple(F(r.randrange(0,4))for _ in range(m))for _ in range(n))
  P0=[mm(mm(U0,w),V)for w in W];Z0=[mm(mm(U0,w),tuple((x,)for x in T))for w in W];D=[sum(sum(A[i])+z[i][0]for A,z in zip(P0,Z0))for i in range(n)];U=tuple(tuple(x/D[i]if D[i]else F(0)for x in r)for i,r in enumerate(U0));edges=tuple((i,j,l,w)for l,(A,Z)in enumerate(zip(P0,Z0))for i in range(n)for j,w in enumerate((*A[i],Z[i][0]))if w)
  g=Graph(n+1,edges,0,n)
  for sig in (F(1,2),F(1)):
   for left in (False,True):
    B=BoundaryLaw(U,V,W,0,T,ops,a,E,b,sig,reduced=left);assert B.answer==PathLaw(g,ops,a,E,b,sig).prob;N+=1
    M=list(ops[0]);M[0]=row(d);M=tuple(M);P=list(ops);P[0]=M;assert B.replace(0,M)[0]==PathLaw(g,P,a,E,b,sig).prob;N+=1
 print(dict(status='PASS',direct_comparisons=N,singular_group_instances=group,scope='constructed exact algebra, no fit'))
if __name__=='__main__':control()
