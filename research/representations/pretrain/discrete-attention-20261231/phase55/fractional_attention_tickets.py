"""Exact paid coefficient learning for positive normalized kernel mixtures.
All-use numerator AND denominator depend on integer tickets. No DR greedy
claim, arbitrary finite menu with safe linear-fractional upper bounds.
"""
from fractions import Fraction as F
from math import prod
from heapq import heappush,heappop
import time
from signed_hankel_native import uv

def wire(x):
 if not any(x):return b''
 m=len(x);J=[(i,c)for i,c in enumerate(x)if c]
 dense=b'\1'+uv(m)+b''.join(map(uv,x))
 sparse=b'\2'+uv(m)+uv(len(J))+b''.join(uv(i)+uv(c)for i,c in J)
 return min((dense,sparse),key=lambda q:(len(q),q))
def wire_lower(x,T):
 if T==0:return 0
 m=len(x);k=max(1,sum(c>0 for c in x))
 return min(1+len(uv(m))+m,1+len(uv(m))+len(uv(k))+2*k)
def normalize(rows):
 R=[];m=None
 for N,D,A,B,n in rows:
  N,D=F(N),F(D);A=tuple(map(F,A));B=tuple(map(F,B))
  if int(n)!=n or n<0 or not 0<N<=D or len(A)!=len(B)or any(not 0<=a<=b for a,b in zip(A,B)):raise ValueError('proper ratio')
  if m is None:m=len(A)
  if len(A)!=m:raise ValueError('shape')
  R.append((N,D,A,B,int(n)))
 return R,m or 0
def objective(R,x):
 q=prod(((N+sum(a*c for a,c in zip(A,x)))/(D+sum(b*c for b,c in zip(B,x)))*D/N)**n for N,D,A,B,n in R)
 return q/F(2)**(8*len(wire(x)))
def upper(R,x,T,j):
 k=T-sum(x)
 if k==0:return objective(R,x)
 if not R or j>=len(x):return F(0)
 # Fractional linear ratio of addition allocations is a denominator-weighted
 # convex combination of extreme allocation ratios. Per-row max is safe.
 q=F(1)
 for N,D,A,B,n in R:
  a=N+sum(a*c for a,c in zip(A,x));b=D+sum(b*c for b,c in zip(B,x))
  h=max((a+k*u)/(b+k*v)for u,v in zip(A[j:],B[j:]))
  q*=(h*D/N)**n
 return q/F(2)**(8*wire_lower(x,T))
def fit(rows,Tmax,seconds=None):
 R,m=normalize(rows);best=(F(1),(0,)*m);Q=[];serial=0;nodes=pruned=0
 if Tmax<0:raise ValueError('total')
 start=time.perf_counter();end=float('inf')if seconds is None else start+seconds
 # Root table covers every offered total; soft deadline excludes this proof setup.
 def offer(x,T,j):
  nonlocal pruned,serial
  u=upper(R,x,T,j)
  if u<=best[0]:pruned+=1;return
  serial+=1;heappush(Q,(-u,serial,x,T,j))
 if m:
  for T in range(1,Tmax+1):offer((0,)*m,T,0)
 while Q and -Q[0][0]>best[0] and time.perf_counter()<end:
  v,_,x,T,j=heappop(Q);nodes+=1;k=T-sum(x)
  if not k:
   a=objective(R,x)
   if a>best[0]:best=a,x
   continue
  for h in range(j,m):
   y=x[:h]+(x[h]+1,)+x[h+1:]
   if k==1:
    a=objective(R,y)
    if a>best[0]:best=a,y
   else:offer(y,T,h)
 u=max(best[0],-Q[0][0])if Q else best[0]
 return best[1],best[0],u,dict(status='optimal'if u==best[0]else'unresolved',nodes=nodes,pruned=pruned,wire=len(wire(best[1])),seconds=time.perf_counter()-start)

def control():
 from random import Random
 r=Random(3);N=0;moves=0
 def alloc(m,T):
  if m==1:yield (T,);return
  for k in range(T+1):
   for x in alloc(m-1,T-k):yield (k,)+x
 for m in range(1,5):
  for _ in range(30):
   R=[]
   for i in range(r.randrange(1,6)):
    B=tuple(r.randrange(1,8)for j in range(m));A=tuple(r.randrange(b+1)for b in B)
    N0=r.randrange(1,5);D=N0+r.randrange(1,6);R.append((N0,D,A,B,r.randrange(2,25)))
   R,_=normalize(R);Tmax=4
   o=max(objective(R,x)for T in range(Tmax+1)for x in alloc(m,T));x,q,u,z=fit(R,Tmax)
   assert q==o==u
   _,a,b,_=fit(R,Tmax,0);assert a<=o<=b
   N+=1;moves+=any(x)
 return dict(exact_controls=N,paid_moves=moves)
if __name__=='__main__':print(control())
