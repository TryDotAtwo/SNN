"""Exact semantic quotient of overlapping ticket allocations.
Future state and objective depend only on Ax at fixed depth. Select the
minimal independent observed-row coordinates by exact elimination; DP only
one representative for each exact mass vector, not paths or input identities.
"""
from overlapping_ticket_block import normalize,objective,greedy,exact_allocate,F
from math import lcm
from itertools import product
import time

def independent_rows(A):
 piv={};take=[]
 for i,a in enumerate(A):
  v=list(map(F,a))
  for j,w in sorted(piv.items()):
   q=v[j]
   if q:
    v=[b-q*c for b,c in zip(v,w)]
  j=next((j for j,q in enumerate(v)if q),None)
  if j is None:continue
  q=v[j];piv[j]=[b/q for b in v];take.append(i)
 return tuple(take)

def quotient_allocate(rows,T,state_cap=None,seconds=None):
 """State cap is number of retained semantic states in each level, not RSS.
 A capped result is soundly unresolved with greedy upper; no partial layer
 is mistaken for complete. Caller can run generic B&B for remaining budget.
 """
 R,m=normalize(rows);x,q,U,g=greedy(R,T)
 if q==U:return x,q,q,dict(status='optimal',method='greedy certificate',rank=None,states=[1])
 A=[a for z,a,n in R];J=independent_rows(A)
 scales=[lcm(*(v.denominator for v in A[i]))for i in J]
 C=tuple(tuple(int(A[i][j]*s)for i,s in zip(J,scales))for j in range(m))
 # Same semantic provider columns also interchangeable; use one index.
 D={}
 for j,c in enumerate(C):D.setdefault(c,j)
 Q={(0,)*len(J):(0,)*m};counts=[1];st=time.perf_counter();end=float('inf')if seconds is None else st+seconds
 for t in range(T):
  S={}
  for a,y in Q.items():
   if time.perf_counter()>=end:return x,q,U,dict(status='unresolved',method='quotient cap',rank=len(J),states=counts)
   for c,j in D.items():
    b=tuple(v+w for v,w in zip(a,c))
    if b in S:continue
    if state_cap is not None and len(S)>=state_cap:return x,q,U,dict(status='unresolved',method='quotient cap',rank=len(J),states=counts)
    S[b]=y[:j]+(y[j]+1,)+y[j+1:]
  Q=S;counts.append(len(Q))
 for y in Q.values():
  z=objective(R,y)
  if z>q:x,q=y,z
 return x,q,q,dict(status='optimal',method='mass quotient',rank=len(J),states=counts,providers=len(D),seconds=time.perf_counter()-st)

def control():
 from random import Random
 r=Random(10);N=0;reductions=0
 def alloc(m,T):
  if m==1:yield (T,);return
  for i in range(T+1):
   for z in alloc(m-1,T-i):yield(i,)+z
 for m in range(1,6):
  for T in range(6):
   for _ in range(12):
    # arbitrary exact nonnegative affine rows, including rank deficiencies
    B=[tuple(F(r.randrange(4))for _ in range(m))for k in range(r.randrange(1,4))]
    A=B+[tuple(sum(c*b for c,b in zip(C,X))for X in zip(*B))for C in [tuple(r.randrange(3)for _ in B)]]
    R=[(F(r.randrange(1,7)),a,r.randrange(1,4))for a in A]
    x,q,u,z=quotient_allocate(R,T);o=max(objective(R,y)for y in alloc(m,T))
    assert q==o==u
    _,a,b,_=quotient_allocate(R,T,state_cap=2);assert a<=o<=b
    N+=1
    if z['rank'] is not None and z['rank']<len(A):reductions+=1
 return dict(controls=N,rank_reductions=reductions)
if __name__=='__main__':print(control())
