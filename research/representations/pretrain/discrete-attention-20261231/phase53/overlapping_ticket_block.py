"""All-use overlap-aware exact integer marginal allocation and certified bounds.

Fixed total T makes normalization independent of allocation. Each observation
has positive baseline z_i and nonnegative provider contributions a_ij. The
numerator objective is product_i (z_i + sum a_ij*x_j)^n_i. DR-submodular on
nonnegative integer lattice; exact multiplicative greedy, certified gap.
No claim greedy global optimum for overlapping providers.
"""
from fractions import Fraction as F
from math import prod
from collections import Counter
from heapq import heappop,heappush
from itertools import product
import time

def normalize(rows):
 R=[]
 for z,A,n in rows:
  z=F(z);A=tuple(map(F,A));
  if int(n)!=n:raise ValueError("integer count")
  n=int(n)
  if z<=0 or any(a<0 for a in A) or n<0:raise ValueError('nonnegative affine contract')
  if n:R.append((z,A,n))
 m=len(R[0][1])if R else 0
 if any(len(A)!=m for z,A,n in R):raise ValueError('shape')
 return R,m

def objective(R,x):
 return prod((1+sum(a*t for a,t in zip(A,x))/z)**n for z,A,n in R)

def gain(R,z,j):
 return prod((1+A[j]/b)**n for b,(_,A,n)in zip(z,R))

def greedy(R,T):
 R,m=normalize(R);x=[0]*m;z=[b for b,A,n in R];q=F(1);steps=[]
 if T<0 or not m and T:raise ValueError('total')
 # Lazy exact marginal heap: stale marginal is an upper bound by DR.
 Q=[(-gain(R,z,j),j,0)for j in range(m)]
 import heapq;heapq.heapify(Q)
 evaluations=m
 for k in range(T):
  while True:
   v,j,at=heappop(Q)
   if at==k:break
   v=-gain(R,z,j);evaluations+=1;heappush(Q,(v,j,k))
  x[j]+=1;z=[b+A[j]for b,(_,A,n)in zip(z,R)];q*=-v;steps.append(-v)
  heappush(Q,(v,j,k)) # old marginal is safe upper for next round
 assert q==objective(R,x)
 # At x, upper bound to ANY y with sum y_j=T:
 # f(y) <= f(x∨y) <= f(x) + T max_j Δ_j f(x).
 # Better global greedy recurrence certificate: for each prefix k<T,
 # f(y) <= f(x_k)+T*max marginal there. Exact rational form via products.
 U=[];pre=F(1)
 for v in steps:U.append(pre*v**T);pre*=v
 if m:U.append(q*max(gain(R,z,j)for j in range(m))**T)
 return tuple(x),q,min(U,default=F(1)),dict(exact_marginal_evals=evaluations,steps=T)

def menus(rows,Tmax,denominators,codebits):
 """Return best paid exact score over offered totals incl OFF.
 denominators[T] is actual across-observation multiplicative normalization
 penalty relative to baseline, codebits[T] includes entire incremental wire.
 Compare rational paid gains; upper bound for all edits in offered menu.
 """
 R,m=normalize(rows);best=(F(1),None);U=F(1);results=[]
 for T in range(Tmax+1):
  if not m and T:continue
  x,q,u,stats=greedy(R,T);pen=F(denominators[T])*(F(2)**int(codebits[T]))
  if pen<=0:raise ValueError('invalid penalty')
  s=q/pen;b=u/pen;U=max(U,b)
  if s>best[0]:best=(s,x)
  results.append((T,s,b,stats))
 return best,U,results

def exact_allocate(rows,T,seconds=None):
 """Exact certificate if search completes; otherwise valid incumbent/upper.
 The frontier contains disjoint multisets by canonical nondecreasing choices.
 No branch is discarded by heuristic scores or a data-specific threshold.
 """
 R,m=normalize(rows);x,q,U,gstats=greedy(R,T)
 if not T or U==q:return x,q,q,dict(status='optimal',nodes=0,greedy=gstats)
 best=(q,x);deadline=float('inf')if seconds is None else time.perf_counter()+max(0,seconds)
 def bound(z,p,k,j):
  if not k:return p
  if j>=m:return F(0)
  a=max(gain(R,z,i)for i in range(j,m))
  b=prod((1+k*max(A[j:])/v)**n for v,(_,A,n)in zip(z,R))
  return p*min(a**k,b)
 root=tuple(v for v,A,n in R);Q=[];s=0;nodes=0;pruned=0
 def offer(z,p,x,k,j):
  nonlocal s,pruned
  v=bound(z,p,k,j)
  if v<=best[0]:pruned+=1;return
  s+=1;heappush(Q,(-v,s,z,p,x,k,j))
 offer(root,F(1),(0,)*m,T,0)
 while Q and -Q[0][0]>best[0] and time.perf_counter()<deadline:
  neg,_,z,p,x,k,j=heappop(Q);nodes+=1
  if not k:
   if p>best[0]:best=p,x
   continue
  for i in range(j,m):
   a=gain(R,z,i);v=tuple(b+A[i]for b,(_,A,n)in zip(z,R));y=x[:i]+(x[i]+1,)+x[i+1:]
   if k==1:
    if p*a>best[0]:best=p*a,y
   else:offer(v,p*a,y,k-1,i)
 upper=max(best[0],min(U,-Q[0][0]))if Q else best[0]
 return best[1],best[0],upper,dict(status='optimal'if upper==best[0]else'unresolved',nodes=nodes,pruned=pruned,greedy=gstats)
