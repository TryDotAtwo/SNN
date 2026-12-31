from priority_consensus_histogram import *
from priority_consensus_dag import Arc
from priority_consensus_test import brute
from random import Random
from itertools import product
import time,json
r=Random(726);checks=0
for h in range(1,5):
 for _ in range(400):
  w=3;t=h*w+1;n=t+1;E=[]
  for k in range(h):
   U=[0]if not k else list(range((k-1)*w+1,k*w+1))
   V=list(range(k*w+1,(k+1)*w+1))
   for u,v in product(U,V):
    if r.randrange(3):E.append(Arc(u,v,k,tuple(r.choice('abc')for a in range(r.randrange(4)))))
  for u in range((h-1)*w+1,h*w+1):
   if r.randrange(3):E.append(Arc(u,t,None))
  T=tuple((1,r.randrange(h))if r.randrange(3)else(0,r.choice('abc'))for a in range(r.randrange(9)))
  assert histogram_consensus(n,E,0,t,T,h)[:2]==brute(n,E,0,t,T)
  checks+=1
print(json.dumps({'independent_small_controls':checks}))
