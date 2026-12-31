"""Independent complete path oracle only for small structural controls."""
from priority_consensus_dag import *
from itertools import product
from random import Random
import time,json
def brute(n,E,s,t,T):
 F=[[]for _ in range(n)]
 for e in E:F[e.u].append(e)
 def go(i,p):
  if i==t:yield emit(T,p);return
  for e in F[i]:yield from go(e.v,p+(e,))
 q=set(go(s,()))
 return ('empty',None)if not q else ('singleton',next(iter(q)))if len(q)==1 else ('ambiguous',None)
def control():
 rng=Random(0);N=0
 for h in range(1,5):
  for _ in range(400):
   w=3;s=0;t=1+h*w;n=t+1;E=[]
   for layer in range(h):
    U=[s]if not layer else list(range(1+(layer-1)*w,1+layer*w))
    V=list(range(1+layer*w,1+(layer+1)*w))
    for u,v in product(U,V):
     if rng.randrange(3):E.append(Arc(u,v,layer,tuple(rng.choice('ab')for i in range(rng.randrange(4)))))
   for u in range(1+(h-1)*w,1+h*w):
    if rng.randrange(3):E.append(Arc(u,t,None))
   T=tuple((1,rng.randrange(h))if rng.randrange(3)else(0,rng.choice('ab'))for i in range(rng.randrange(9)))
   assert consensus(n,E,s,t,T,h)[:2]==brute(n,E,s,t,T);N+=1
 # exponentially many equal-output paths, substantial reordering/repetition
 H=80;n=2*H+2;s=0;t=n-1;E=[]
 for k in range(H):
  U=[s]if k==0 else [2*k-1,2*k];V=[2*k+1,2*k+2]
  for u,v in product(U,V):E.append(Arc(u,v,k,('a',)))
 for u in [2*H-1,2*H]:E.append(Arc(u,t,None))
 T=tuple((1,k)for k in reversed(range(H)))+tuple((1,k)for k in range(H))
 st=time.perf_counter();r=consensus(n,E,s,t,T,H);elapsed=time.perf_counter()-st
 assert r[:2]==('singleton',('a',)*(2*H))
 return dict(exhaustive_controls=N,exponential_paths=str(2**H),seconds=elapsed,arcs=len(E),stats=r[2])
if __name__=='__main__':print(json.dumps(control()))
