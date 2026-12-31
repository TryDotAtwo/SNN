"""Stationary Gram likelihood: continuous rotation-atom linear pricing oracle.
Exact rational reference. No raw data, no dense horizon Gram; cost O(T L)
for dense label symbol, O(T) matrix-vector. Fractions may grow with horizon.
"""
from fractions import Fraction as F
from signed_hankel_native import psd
from heapq import heappush,heappop
from itertools import count
Z=(F(0),F(0));O=(F(1),F(0))
def add(x,y):return x[0]+y[0],x[1]+y[1]
def mul(x,y):return x[0]*y[0]-x[1]*y[1],x[0]*y[1]+x[1]*y[0]
def scale(x,y):return x[0]*y,x[1]*y
def conj(x):return x[0],-x[1]
def cir(x,side=1):
 x=F(x);d=1+x*x
 if abs(x)>1 or side not in (-1,1):raise ValueError('semicircle parameter')
 return side*(1-x*x)/d,side*2*x/d

def operator(docs,v,z):
 """docs: (q,k,sign,alpha), alpha=r/(t*current likelihood ratio) or0 at BOS.
 Forward A and reverse A* products, no pairwise history materialization.
 """
 L=len(v);a=[Z]*L;b=[Z]*L
 for D in docs:
  s=Z
  for q,k,y,c in D:
   a[q]=add(a[q],scale(s,F(c)))
   s=add(mul(z,s),scale(v[k],y))
  s=Z
  for q,k,y,c in reversed(D):
   b[k]=add(b[k],scale(s,y))
   s=add(mul(conj(z),s),scale(v[q],F(c)))
 return tuple(scale(add(x,y),F(1,2))for x,y in zip(a,b))

def matrix(docs,L,z,penalty=None):
 C=[]
 for k in range(L):
  v=tuple(O if j==k else Z for j in range(L));C.append(operator(docs,v,z))
 H=tuple(tuple(C[k][q]for k in range(L))for q in range(L));assert all(H[i][j]==conj(H[j][i])for i in range(L)for j in range(L))
 if penalty is not None:
  H=tuple(tuple(add(H[i][j],(-F(penalty[i]),F(0)))if i==j else H[i][j]for j in range(L))for i in range(L))
 return H

def realify(H):
 L=len(H)
 return tuple(tuple((H[i%L][j%L][0] if (i<L)==(j<L) else H[i%L][j%L][1]*(1 if i>=L else -1))for j in range(2*L))for i in range(2*L))

def eig_interval(H,tol):
 """Exact PSD bisection for largest Hermitian eigenvalue of rational H."""
 A=realify(H);n=len(A);lo=max(A[i][i]for i in range(n));hi=max(A[i][i]+sum(abs(A[i][j])for j in range(n)if i!=j)for i in range(n));tol=F(tol)
 if tol<=0:raise ValueError('positive required accuracy')
 while hi-lo>tol:
  m=(hi+lo)/2
  if psd(tuple(tuple(F(m if i==j else 0)-A[i][j]for j in range(n))for i in range(n))):hi=m
  else:lo=m
 return lo,hi

def lipschitz(docs):
 # d theta/dx <=2, l=t-1-s; |sign|=1. One symmetrized rank-one
 # matrix term norm <= |coefficient|, including coincident labels.
 return sum(abs(F(c))*t*(t-1)for D in docs for t,(_,_,_,c)in enumerate(D))

def max_symbol(docs,L,tol,*,max_cells,penalty=None):
 """Adaptive exact interval on continuous circle maximum. Never treats
 unresolved intervals as excluded. max_cells is caller resource contract.
 Accuracy tol follows downstream pricing decision, not a hidden grid.
 """
 tol=F(tol);docs=tuple(tuple(d) for d in docs)
 if L<=0 or tol<=0 or any(not (0<=q<L and 0<=k<L and abs(y)<=1) for d in docs for q,k,y,c in d):raise ValueError('atom data contract')
 D=lipschitz(docs);ix=count();Q=[];best=None;cells=0
 def cell(a,b,s):
  nonlocal best,cells
  x=(a+b)/2;l,u=eig_interval(matrix(docs,L,cir(x,s),penalty),tol/2);cells+=1
  best=max(l,best)if best is not None else l
  return (-u-D*(b-a)/2,next(ix),a,b,s)
 if max_cells<2:raise ValueError('two semicircles required')
 for side in (-1,1):heappush(Q,cell(F(-1),F(1),side))
 while -Q[0][0]-best>tol and cells+2<=max_cells:
  _,_,a,b,s=heappop(Q);x=(a+b)/2
  heappush(Q,cell(a,x,s));heappush(Q,cell(x,b,s))
 return best,-Q[0][0],dict(cells=cells,complete=-Q[0][0]-best<=tol,lipschitz=D)

def linear_upper(docs,L,rho,penalty,tol,max_cells):
 """L(K) <= rho sum(d)+L*rho*max(0,sup_theta lambda(H-diag d))
 for any stationary PSD Gram with every K0[a,a]<=rho. Nonnegative d
 arbitrary dual prices, no inferred prior. d=0 is valid trace relaxation.
 """
 rho=F(rho);d=tuple(map(F,penalty))
 if len(d)!=L or min(d)<0 or rho<=0:raise ValueError('positive cap and nonnegative dual')
 l,u,z=max_symbol(docs,L,tol,max_cells=max_cells,penalty=d)
 return rho*sum(d)+L*rho*max(F(0),u),z

def control():
 from random import Random
 r=Random(48);checks=0;boundchecks=0
 for L in range(1,5):
  D=[[(r.randrange(L),r.randrange(L),r.choice((-1,1)),F(r.randrange(-4,5),7))for _ in range(n)]for n in (1,4,7)]
  for x in (F(-1),F(0),F(2,3)):
   z=cir(x);H=matrix(D,L,z)
   A=[[Z]*L for _ in range(L)]
   for d in D:
    for t,(q,k,y,c) in enumerate(d):
     p=O
     for s in range(t-1,-1,-1):
      _,k0,y0,_=d[s];A[q][k0]=add(A[q][k0],scale(p,c*y0));p=mul(p,z)
   assert all(H[i][j]==scale(add(A[i][j],conj(A[j][i])),F(1,2))for i in range(L)for j in range(L));checks+=1
  lo,hi,m=max_symbol(D,L,F(1,8),max_cells=34)
  for i in range(-4,5):
   for s in (-1,1):
    a,b=eig_interval(matrix(D,L,cir(F(i,4),s)),F(1,32));assert a<=hi;boundchecks+=1
 print(dict(status='PASS',operator_controls=checks,global_upper_controls=boundchecks,scope='constructed exact arithmetic; not training or scaling'))
if __name__=='__main__':control()
