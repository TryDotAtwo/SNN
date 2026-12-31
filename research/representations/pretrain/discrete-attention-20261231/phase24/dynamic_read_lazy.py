"""Demand-driven exact start-point memoization for endogenous tied updates.
No full finite-state table is required. The memory contract counts retained
records (not bytes); Python is reference, not GPU implementation.
"""
from dynamic_read_delta import Problem,Work,manufactured,Index
from collections import OrderedDict
from random import Random
import json,time
class Lazy:
 def __init__(self,P,capacity=None):
  self.P=P;self.capacity=capacity;self.cache=OrderedDict();self.highwater=0;self.evictions=0;self.reuses=0;self.work=Work()
 def get(self,k):
  a=self.cache.get(k)
  if a is not None:self.cache.move_to_end(k);self.reuses+=1
  return a
 def set(self,k,a):
  if self.capacity==0:return
  if k not in self.cache and self.capacity is not None and len(self.cache)>=self.capacity:self.cache.popitem(last=False);self.evictions+=1
  self.cache[k]=a;self.cache.move_to_end(k);self.highwater=max(self.highwater,len(self.cache))
 def step(self,t,s):
  k=('B',t,s);a=self.get(k)
  if a is None:a=self.P.local(t,s,{},self.work);self.set(k,a)
  return a
 def jump(self,t,s,k):
  """Return earliest hit (time,state) or None; pre-hit cost, terminal included only if none.
  Stream the scanned gap, store its start summary if budget permits. Actual trace may visit any state.
  """
  origin=('J',t,s,k);L=0;T=self.P.T
  while t<T:
   x=('J',t,s,k);self.work.queries+=1;a=self.get(x)
   if a is not None:break
   y,c,K=self.step(t,s)
   if k in K:a=((t,s),0);self.set(x,a);break
   L+=c;t+=1;s=y
  else:a=(None,self.P.end[s])
  a=(a[0],a[1]+L);self.set(origin,a)
  return a
 def base_loss(self,s):
  L=0
  for t in range(self.P.T):s,c,_=self.step(t,s);L+=c
  return L+self.P.end[s]
 def counterfactual(self,s,J):
  J={k:a for k,a in J.items()if a!=self.P.w[k]};t=0;L=0
  if not J:return self.base_loss(s)
  while t<self.P.T:
   best=None;tail=None
   for k in J:
    z,c=self.jump(t,s,k)
    if z is None:tail=c
    elif best is None or z[0]<best[0][0]:best=(z,c)
   if best is None:
    assert tail is not None
    return L+tail
   (u,x),c=best;L+=c;s,d,K=self.P.local(u,x,J,self.work);self.work.hits+=1;L+=d;t=u+1
  return L+self.P.end[s]
 def batch(self,s,edits):
  L=self.base_loss(s);return [self.counterfactual(s,J)-L for J in edits]

def test():
 rng=Random(931);stats=[];N=0;t=time.perf_counter()
 for T,S,K in [(1,1,1),(10,3,8),(37,17,29),(40,101,50),(100,43,71)]:
  P=manufactured(rng.randrange(1<<32),T,S,K);s=rng.randrange(S);ed=[{k:a}for k in range(K)for a in range(5)]+[{k:rng.randrange(5)for k in rng.sample(range(K),min(3,K))}for _ in range(K)];w=Work();L=P.direct(s,{},w);truth=[P.direct(s,J,w)-L for J in ed]
  for cap in [0,T,2*T,None]:
   A=Lazy(P,cap);r=A.batch(s,ed);assert r==truth;N+=len(r);stats.append(dict(T=T,S=S,K=K,cap=cap,N=len(r),local_calls=A.work.local_steps,direct_calls=w.local_steps,queries=A.work.queries,cache_highwater=A.highwater,evictions=A.evictions,reuses=A.reuses,actual_hits=A.work.hits))
 # Long sequence huge possible state count, only tiny reachable slice.
 P=manufactured(1,200,10000,71);s=0;A=Lazy(P,2000);ed=[{k:0}for k in range(71)];w=Work();L=P.direct(s,{},w);assert A.batch(s,ed)==[P.direct(s,J,w)-L for J in ed];N+=len(ed);stats.append(dict(T=P.T,S=P.S,K=len(P.w),cap=A.capacity,N=len(ed),local_calls=A.work.local_steps,direct_calls=w.local_steps,queries=A.work.queries,cache_highwater=A.highwater,evictions=A.evictions,reuses=A.reuses,actual_hits=A.work.hits))
 out=dict(exact_edits=N,seconds=time.perf_counter()-t,rows=stats,scope='manufactured deterministic programs; cache logical records, Python overhead not excluded in performance claims')
 open('dynamic_read_lazy_check.json','w').write(json.dumps(out,indent=2));print(out)
if __name__=='__main__':test()
