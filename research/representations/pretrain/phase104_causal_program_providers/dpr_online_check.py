"""Independent absolute posterior with full-history latest lookup,
constructed source-only parity for bounded native tracker and suffix DAG.
"""
import sys
from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
from dpr_online import *
from phase102_causal_provider import provider_wire,exact
from phase88_frozen_context import wire as fw
from phase89_smoothing import cpwire
from ncl_online_check import encl
class Ref:
 def __init__(self,cp):
  base,self.den,self.programs=provider_read(cp);self.M=ExactFrozen(base);self.dict=tuple(c for c in self.M.contexts if c);self.prefix={w[:j]for w in self.dict for j in range(len(w)+1)};self.reset()
 def reset(self):self.h=b"";self.A=F(1);self.P={}
 def key(self,h,k):
  allow=self.prefix if k==0 else self.dict
  return next((h[-l:]for l in range(min(len(h),self.M.D),0,-1)if h[-l:]in allow),b"")
 def recipe(self,k):
  q=self.key(self.h,k);i=len(self.h);j=next((j for j in range(i-1,-1,-1)if self.key(self.h[:j],k)==q),None)
  if j is None:return b""
  return max((w for w in self.dict if self.h[j:].startswith(w)),key=len,default=b"")
 def word(self,w):
  h=self.h;p=F(1)
  for c in w:p*=self.M.probability(self.M.leaf(h),c);h+=bytes((c,))
  return p
 def launch(self):
  W=defaultdict(F)
  for k,u in self.programs.items():
   w=self.recipe(k)
   if w:W[w]+=u*self.word(w)
  z=self.den+sum(W.values());B=self.M.weights(self.M.leaf(self.h));return B,W,z
 def law(self):
  B,W,z=self.launch();q=[self.A*self.den*b/z for b in B]
  for w,p in W.items():q[w[0]]+=self.A*p/z
  for w,p in self.P.items():q[w[0]]+=p
  assert sum(q)==1 and min(q)>0;return tuple(q)
 def observe(self,c):
  B,W,z=self.launch();a=self.A*self.den*B[c]/z;P=defaultdict(F)
  for w,p in (*((w,self.A*p/z)for w,p in W.items()),*self.P.items()):
   if w[0]!=c:continue
   if len(w)==1:a+=p
   else:P[w[1:]]+=p
  v=a+sum(P.values());self.A=a/v;self.P={w:p/v for w,p in P.items()if p};self.h+=bytes((c,));return v
if __name__=="__main__":
 t=perf_counter();lib=sys.argv[1]
 base=cpwire(fw({b"":((97,3),(98,2),(99,1)),b"a":((97,1),(98,5)),b"ab":((97,6),(99,1)),b"aba":((98,5),),b"baa":((97,2),(99,3)),b"b":((97,1),(98,1)),b"aa":((98,1),),b"ba":((97,2),),b"bab":((97,4),),b"cba":((97,1),)},True),F(1))
 docs=(b"ababaabbacbaababa",b"",b"baabaaabaababac");raw=b"".join(docs);off=[0]
 for x in docs:off.append(off[-1]+len(x))
 H=max(map(len,docs))+4;checks=maps=unresolved=samples=0;stats=[]
 for programs in ({0:2},{1:7},{0:3,1:5}):
  cp=provider_wire(base,3,programs)
  for route,cache in (("interval",0),("interval",1),("exact",0)):
   N=NativeDPRReplay(lib,cp,1<<30,60,horizon=H,cache_bytes=cache,route=route,seed=13);R0=Ref(cp);ratio=F(1)
   for doc in docs:
    N.reset();R0.reset()
    for c in doc:
     q=R0.law();p=N.weights()
     for a,b in zip(q,p):encl(a,b);checks+=1
     z=N.greedy();want=min(range(256),key=lambda y:(-q[y],y))
     if z is None:assert route=="interval";unresolved+=1
     else:assert z==want;maps+=1
     if route=="exact":assert N.exact_probability(c)==q[c];checks+=1
     b0=R0.M.probability(R0.M.leaf(R0.h),c);v=R0.observe(c);assert v==q[c];encl(v,N.observe(c));checks+=1;ratio*=v/b0
   want,_=exact(base,raw,off,3,programs);assert ratio==want;checks+=1
   if route=="exact":
    for _ in range(4):
     q=R0.law();c=N.sample();assert q[c]>0;encl(R0.observe(c),N.observe(c));samples+=1
   s=N.provider_stats();assert s["peak_active"]<=s["programs"]*s["maxword"]and s["peak_pending"]<=s["programs"]*max(0,s["maxword"]-1)and s["suffix_nodes"]<=s["original_bytes"]+1;checks+=3
   # Same virtual consumer ABI supports one-call replay, independent
   # prefix ratio and explicit partial outcome.
   q=N.replay(raw,off,30);assert q["complete"];B=F(1)
   for doc in docs:
    for i,c in enumerate(doc):B*=R0.M.probability(R0.M.leaf(doc[:i]),c)
   encl(want*B,q["product"]);checks+=1
   stats.append(dict(programs=programs,route=route,cache=cache,provider=N.provider_stats(),online=N.stats(),replay=q));N.close()
 print({"checks":checks,"maps":maps,"unresolved":unresolved,"samples":samples,"seconds":perf_counter()-t,"routes":stats,"scope":"constructed independent full-history absolute posterior parity only"})

