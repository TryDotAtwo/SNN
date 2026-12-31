"""Exact decision outer-master cut compiler and certificate verifier.
No corpus/provider code. Integer tickets, proper rational likelihood;
floating solver may propose certificates but cannot authorize decisions.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
import math,time
from decision import *
@dataclass(frozen=True)
class Le:
 a:tuple
 b:object
 def __post_init__(self):
  object.__setattr__(self,'a',tuple(map(F,self.a)));object.__setattr__(self,'b',F(self.b))
 def holds(self,t):return dot(self.a,t)<=self.b
def strict_integer_ge(a,b):
 a=tuple(map(F,a));b=F(b);d=math.lcm(b.denominator,*(x.denominator for x in a))
 z=tuple(x.numerator*(d//x.denominator)for x in a);r=b.numerator*(d//b.denominator)+1
 # Reduce by positive common gcd of coefficients, round threshold up.
 g=math.gcd(*z)
 if g:z=tuple(x//g for x in z);r=ceildiv(r,g)
 return Le(tuple(-x for x in z),-r)
def margin_gate(c,lo,hi,D,K,N,i,A=0):
 mn,_=optimize_linear(c.a,lo,hi,D,False);M=max(0,c.need-mn)
 a=[-v for v in c.a]+[0]*(N+A);a[K+i]=M
 return Le(tuple(a),M-c.need),M
def bounds_master(lo,hi,D,N,fees=None,fixed=0,cap=math.inf):
 K=len(lo);J=K if fees is not None else 0;W=K+N+J;out=[]
 def row(k,z,b):
  a=[0]*W;a[k]=z;out.append(Le(tuple(a),b))
 for j in range(K):row(j,-1,-lo[j]);row(j,1,hi[j])
 for j in range(K,W):row(j,-1,0);row(j,1,1)
 a=[1]*K+[0]*(N+J);out.extend([Le(tuple(a),D),Le(tuple(-x for x in a),-D)])
 if J:
  assert len(fees)==K and all(x>=0 for x in fees)
  for j in range(K):
   a=[0]*W;a[j]=1;a[K+N+j]=-hi[j];out.append(Le(tuple(a),0))
   a=[0]*W;a[j]=-1;a[K+N+j]=1;out.append(Le(tuple(a),0))
  if cap!=math.inf:out.append(Le(tuple([0]*(K+N)+list(fees)),cap-fixed))
 return out
def master(rows,lo,hi,D,level_cuts=(),conflicts=(),fees=None,fixed=0,cap=math.inf):
 K=len(lo);N=len(rows);A=K if fees is not None else 0;W=K+N+A;out=bounds_master(lo,hi,D,N,fees,fixed,cap)
 for i,r in enumerate(rows):
  if r.impossible:
   a=[0]*W;a[K+i]=1;out.append(Le(tuple(a),0))
  else:
   for c in r.cuts:out.append(margin_gate(c,lo,hi,D,K,N,i,A)[0])
 for v in level_cuts:
  assert len(v.a)==K;out.append(Le(v.a+(F(0),)*(N+A),v.b))
 for ix in conflicts:
  assert ix and len(set(ix))==len(ix)
  a=[0]*W
  for i in ix:a[K+i]=1
  out.append(Le(tuple(a),len(ix)-1))
 objective=tuple([0]*K+[r.weight for r in rows]+[0]*A)
 return out,objective
def verify_dual(rows,lam,c):
 """Exact upper c·x<=b·lam, or None for invalid certificates."""
 lam=tuple(map(F,lam));c=tuple(map(F,c))
 if len(lam)!=len(rows)or any(x<0 for x in lam):return None
 if any(len(v.a)!=len(c)for v in rows):return None
 z=[F(0)]*len(c);b=F(0)
 for u,r in zip(lam,rows):
  if u:
   b+=u*r.b
   for j,v in enumerate(r.a):z[j]+=u*v
 return b if tuple(z)==c else None
def verify_infeasible(rows,lam):
 assert rows;b=verify_dual(rows,lam,(0,)*len(rows[0].a))
 return b is not None and b<0
def no_good_boxes(lo,hi,D,t):
 """Disjoint exact integer partition of B\\{t}, by first different coordinate."""
 assert sum(t)==D and all(l<=v<=u for l,v,u in zip(lo,t,hi))
 L=list(lo);U=list(hi);out=[]
 for j,x in enumerate(t):
  if L[j]<x:
   V=U[:];V[j]=x-1;b=tighten(L,V,D)
   if b is not None:out.append(b)
  if x<U[j]:
   V=L[:];V[j]=x+1;b=tighten(V,U,D)
   if b is not None:out.append(b)
  L[j]=U[j]=x
 return out
def epsilon_positive(lik,anchor,deadline=None):
 assert lik.sign(anchor)<0 and not lik.zero(anchor);base=lik.factors(anchor);N=lik.N;e=F(N);calls=0
 while True:
  c=Counter(base);v=1+e/N;addfactor(c,v.numerator,v.denominator,N);calls+=1
  if lik.cmp(c)<0:return e,calls
  if deadline is not None and time.perf_counter()>=deadline:return None,calls
  e/=2
def amgm_chord(lik,anchor,L,U,D):
 assert sum(anchor)==D and all(l<=v<=u for l,v,u in zip(L,anchor,U))
 A=[F(0)]*len(L);C=F(0);slack=F(0);vary=False
 for t in lik.T:
  n=dot(t.a,anchor);d=dot(t.b,anchor);assert n>0 and d>0
  x=tuple(F(a*d,n)-b for a,b in zip(t.a,t.b));assert dot(x,anchor)==0
  l,_=optimize_linear(t.b,L,U,D,False);u,_=optimize_linear(t.b,L,U,D,True);assert l>0
  m,_=optimize_linear(x,L,U,D,False);M,_=optimize_linear(x,L,U,D,True);assert m<=0<=M
  vary|=l!=u
  if m==M:
   assert m==0;continue
  f=lambda z:max(z/l,z/u)
  s=(f(M)-f(m))/(M-m);r=f(m)-s*m
  e=(-m*M)/(M-m)*(F(1,l)-F(1,u));assert r==e
  for j,v in enumerate(x):A[j]+=t.weight*s*v
  C+=t.weight*r;slack+=t.weight*e
 assert dot(A,anchor)+C==slack
 return tuple(A),C,slack,vary
def likelihood_cut(lik,anchor,L,U,D,strong=True,deadline=None):
 """Valid rational necessary constraint for true L>=reference in box.
 Anchor must violate; cut can be nonseparating for nonconvex normalized law.
 """
 assert lik.sign(anchor)<0
 for t in lik.T:
  if dot(t.a,anchor)==0:return Le(tuple(-a for a in t.a),-1),dict(zero=True,separates=True,epsilon='0')
 A,C,slack,vary=amgm_chord(lik,anchor,L,U,D)
 calls=0;e=F(0)
 if strong and vary:
  q,calls=epsilon_positive(lik,anchor,deadline)
  if q is not None:e=q
 cut=strict_integer_ge(A,e-C)
 return cut,dict(zero=False,separates=not cut.holds(anchor),epsilon=str(e),anchor_chord_slack=str(slack),vary_denominator=vary,epsilon_calls=calls)

