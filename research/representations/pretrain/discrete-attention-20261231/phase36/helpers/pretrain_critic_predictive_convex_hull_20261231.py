"""Canonical exact finite predictive convex-hull reduction.
Reference rational solver; enumerates basic convex decompositions, not large-scale LP.
No corpus. Imported only exact ticket projector/controls from earlier lumpability note."""
from fractions import Fraction as F
from itertools import combinations,product
from heapq import heappush,heappop
from random import Random

def check(T):
 n=len(T);Y=len(T[0])
 assert n>0 and Y>0
 assert all(len(row)==Y and all(len(v)==n for v in row) and
            all(x>=0 for v in row for x in v) and sum(x for v in row for x in v)==1 for row in T)

def matcol(T,y,v):
 return tuple(sum(x*z for x,z in zip(row[y],v)) for row in T)

class Span:
 def __init__(self):self.echelon=[]
 def add(self,v):
  z=list(map(F,v))
  for j,a in self.echelon:
   if z[j]:
    t=z[j];z=[x-t*y for x,y in zip(z,a)]
  k=next((j for j,x in enumerate(z) if x),None)
  if k is None:return False
  t=z[k];self.echelon.append((k,tuple(x/t for x in z)))
  return True

def word_basis(T):
 """Intrinsic ordered basis: greedy shortlex, independent words expand
    only by PREPENDING symbols. Every skipped word's prepends dependent
    on earlier words. At most nY+1 pending expansions in total."""
 check(T);n=len(T);Y=len(T[0]);S=Span();heap=[(0,(),(F(1),)*n)]
 W=[];B=[];seen=0
 while heap:
  _,w,v=heappop(heap);seen+=1
  if not S.add(v):continue
  W.append(w);B.append(v)
  for y in range(Y):heappush(heap,(len(w)+1,(y,)+w,matcol(T,y,v)))
 return tuple(W),tuple(tuple(b[i] for b in B) for i in range(n)),seen

def lin_solution(cols,target):
 """Independent-column exact solve. None if dependent or incompatible."""
 k=len(cols);d=len(target)
 if not k:return None
 A=[[F(c[i]) for c in cols]+[F(target[i])] for i in range(d)]
 for j in range(k):
  h=next((h for h in range(j,d) if A[h][j]),None)
  if h is None:return None
  A[j],A[h]=A[h],A[j];v=A[j][j];A[j]=[x/v for x in A[j]]
  for h in range(d):
   if h==j or not A[h][j]:continue
   v=A[h][j];A[h]=[x-v*y for x,y in zip(A[h],A[j])]
 if any(A[h][-1] for h in range(k,d)):return None
 return tuple(A[j][-1] for j in range(k))

def bary(target,V,lex=True):
 """Basic feasible convex decompositions. Each positive point has first
    coordinate1; affine rank ≤d−1. Lex min full vector uniquely canonical.
    General efficient backend: successive exact rational LPs."""
 target=tuple(target);V=tuple(V);d=len(target);n=len(V);best=None
 assert target[0]==1 and all(v[0]==1 and len(v)==d for v in V)
 for k in range(1,min(d,n)+1):
  for ix in combinations(range(n),k):
   q=lin_solution([V[j] for j in ix],target)
   if q is None or min(q)<0:continue
   assert sum(q)==1
   z=[F(0)]*n
   for j,w in zip(ix,q):z[j]=w
   z=tuple(z)
   assert tuple(sum(w*v[i] for w,v in zip(z,V)) for i in range(d))==target
   if not lex:return z
   if best is None or z<best:best=z
 return best

def reduce(T,p):
 W,V,seen=word_basis(T);D=tuple(sorted(set(V)))
 E=tuple(x for x in D if bary(x,tuple(v for v in D if v!=x),False) is None)
 prior_vec=tuple(sum(a*v[i] for a,v in zip(p,V)) for i in range(len(W)))
 init=bary(prior_vec,E);assert init is not None
 Q=[]
 for x in E:
  i=V.index(x);row=[]
  for y in range(len(T[0])):
   z=tuple(sum(T[i][y][j]*V[j][k] for j in range(len(V))) for k in range(len(W)))
   m=z[0]
   if not m:row.append((F(0),)*len(E));continue
   q=bary(tuple(a/m for a in z),E);assert q is not None
   row.append(tuple(m*a for a in q))
  Q.append(tuple(row))
 Q=tuple(Q);check(Q)
 return W,E,Q,init,dict(basis_rank=len(W),pure_laws=len(D),extremes=len(E),column_checks=seen)

def forward(T,p,y):
 return tuple(sum(p[i]*T[i][y][j] for i in range(len(T))) for j in range(len(T)))

def law(T,p,w):
 for y in w:p=forward(T,p,y)
 return sum(p)

def project(a,D):
 K=sum(x>0 for x in a);S=sum(a);assert 0<K<=D and S>0
 M=D-K+1;z=[]
 for x in a:
  q=M*x/S;z.append((q.numerator+q.denominator-1)//q.denominator)
 while sum(z)<D:
  j=min((i for i,x in enumerate(a) if x),key=lambda i:(F(z[i],a[i]),i));z[j]+=1
 return tuple(z)

def rounded(T,p,w,D):
 z=project(p,D);Z=F(1)
 for y in w:
  v=forward(T,tuple(F(x,D) for x in z),y);m=sum(v);Z*=m
  if not m:return F(0),None
  z=project(v,D)
 return Z,z

def random_law(R,n):
 a=[R.randrange(1,6) for _ in range(n)]
 return tuple(F(x,sum(a)) for x in a)

def random_T(R,n,Y):
 T=[]
 for _ in range(n):
  v=random_law(R,n*Y)
  T.append(tuple(v[y*n:(y+1)*n] for y in range(Y)))
 return tuple(T)

def add_redundant(T,p,k,frac):
 """A new state pure law is stochastic mixture k of old state laws.
    Fine rows redirect a positive admissible amount to it. Labeled
    intertwining T'_y K=K T_y, K contains old identity + new k."""
 n=len(T);Y=len(T[0]);K=tuple(tuple(F(int(i==j)) for j in range(n)) for i in range(n))+(k,)
 def alloc(v):
  a=frac*min(x/z for x,z in zip(v,k) if z)
  return tuple(x-a*z for x,z in zip(v,k))+(a,)
 T1=tuple(tuple(alloc(tuple(sum(a[i]*T[i][y][j] for i in range(n)) for j in range(n))) for y in range(Y)) for a in K)
 p1=alloc(p);check(T1)
 return T1,p1

def main():
 R=Random(20261231);paths=0;fixtures=0
 for _ in range(22):
  n=R.randrange(1,5);T=random_T(R,n,2);p=random_law(R,n)
  T1,p1=add_redundant(T,p,random_law(R,n),F(1,2))
  W,E,Q,a,meta=reduce(T,p);W1,E1,Q1,a1,meta1=reduce(T1,p1)
  assert (W,E,Q,a)==(W1,E1,Q1,a1), (meta,meta1)
  for t in range(5):
   for w in product(range(2),repeat=t):
    assert law(T,p,w)==law(T1,p1,w)==law(Q,a,w)
    assert rounded(Q,a,w,13)==rounded(Q1,a1,w,13);paths+=1
  fixtures+=1
 # Exact equal initial fair IID law, but different FULL predictive hull.
 T=(((F(1,2),),(F(1,2),)),);p=(F(1),)
 p1=(F(1,3),F(2,3));e=(F(1,4),F(5,8))
 T1=tuple((tuple(x*z for z in p1),tuple((1-x)*z for z in p1)) for x in e)
 W,E,Q,a,m=reduce(T,p);W1,E1,Q1,a1,m1=reduce(T1,p1)
 assert len(E)==1 and len(E1)==2
 for t in range(6):
  for w in product(range(2),repeat=t):assert law(T,p,w)==law(T1,p1,w)
 assert rounded(Q,a,(0,),256)[0]!=rounded(Q1,a1,(0,),256)[0]
 # Reachable conditional posterior polytope can require infinitely many
 # vertices despite finite-state HMM: zero runs from a shared reset.
 p=(F(1,3),)*3;r=F(1,2);rho=F(3,4)
 T=tuple((tuple(rho*r**i*int(i==j) for j in range(3)),
          tuple((1-rho*r**i)*x for x in p)) for i in range(3))
 W,V,_=word_basis(T);assert len(W)==3
 A=[];sep=0;v=p
 for t in range(20):
  A.append(tuple(x/sum(v) for x in v));v=forward(T,v,0)
 for i,a in enumerate(A):
  for j,x in enumerate(A):
   g=x[2]/p[2]-2*r**i*x[1]/p[1]+r**(2*i)*x[0]/p[0]
   assert g>=0 and (g==0)==(i==j);sep+=1
 print(dict(equal_hull_random=fixtures,whole_paths=paths,
    equal_initial_different_hull=(m['extremes'],m1['extremes']),
    equal_initial_rounded_first=(str(rounded(Q,a,(0,),256)[0]),str(rounded(Q1,a1,(0,),256)[0])),
    infinite_reachable_hull_finite_exposed_checks=sep))
if __name__=="__main__":main()
