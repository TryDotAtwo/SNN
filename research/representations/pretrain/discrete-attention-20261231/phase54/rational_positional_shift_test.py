from rational_positional_shift import *
from random import Random
import time,json
r=Random(1);checks=0;maxrank=0;maxrefs=0;st=time.perf_counter()
for _ in range(35):
 H=r.randrange(2,9);rates=[F(r.randrange(1,7),r.randrange(1,7))for i in range(r.randrange(1,4))]
 K=[F(0)]*(H+1)
 for t in rates:
  c=(1-t*t)/(1+t*t);s=2*t/(1+t*t);x=F(1);y=F(0);w=F(r.randrange(1,5))
  for k in range(H+1):
   K[k]+=w*x;x,y=c*x-s*y,s*x+c*y
 M=realize(K)
 assert all(M.signed_kernel(k)==K[abs(k)]for k in range(-H,H+1))
 for x,y in zip(M.V,M.V[1:]):assert M.apply(y,True)==x
 maxrank=max(maxrank,M.rank);maxrefs=max(maxrefs,len(M.R));checks+=1
for K in [(1,2),(0,1),(1,0,2)]:
 try:realize(K)
 except ValueError:pass
 else:raise AssertionError('not PSD')
print(json.dumps(dict(controls=checks,non_psd=3,max_rank=maxrank,max_reflections=maxrefs,seconds=time.perf_counter()-st)))
# General matrix-valued block, one ABI orientation control.
A=((F(3,5),F(-4,5)),(F(4,5),F(3,5)));V=((F(1),F(0)),(F(0),F(1)),(F(2),F(-3)))
U=V;K=[]
for t in range(5):
 K.append(tuple(tuple(dot(x,y)for y in U)for x in V));U=tuple(mv(A,y)for y in U)
M=block_realize(K)
assert M.rank==2
for t in range(5):
 for a in range(3):
  for b in range(3):assert metric(M.G,M.V[a],M.V[t*3+b])==K[t][a][b]
print({'rank':M.rank,'reflections':len(M.R),'block_size':3,'horizon':4,'exact':True})
