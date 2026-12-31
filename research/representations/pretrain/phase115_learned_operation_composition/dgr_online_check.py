"""DGR1 constructed exact control, no corpus. Absolute full-history
reference and independent offline complete/strict-censor recurrence."""
import sys
from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
import resource
from dgr_online import *
from dpr_online_check import Ref as WriterRef
from phase102_causal_provider import provider_wire
from phase109_direct_provider import direct_wire,exact
from phase88_frozen_context import wire as fw
from phase89_smoothing import cpwire
from ncl_online_check import encl
class Ref(WriterRef):
 def __init__(self,writer,dn,dd):
  super().__init__(writer);self.lam=F(dn,dd)
 def launch(self):
  W=defaultdict(F);k,u=next(iter(self.programs.items()));w=self.recipe(k)
  if w:W[w]=u*self.word(w)+self.den*self.lam
  z=self.den+sum(W.values());B=self.M.weights(self.M.leaf(self.h));return B,W,z
if __name__=="__main__":
 t=perf_counter();lib=sys.argv[1]
 base=cpwire(fw({b"":((97,3),(98,2),(99,1)),b"a":((97,1),(98,5)),b"ab":((97,6),(99,1)),b"aba":((98,5),),b"baa":((97,2),(99,3)),b"b":((97,1),(98,1)),b"aa":((98,1),),b"ba":((97,2),),b"bab":((97,4),),b"cba":((97,1),)},True),F(1))
 docs=(b"ababaabbacbaababa",b"",b"baabaaabaababac",b"ababababababa");raw=b"".join(docs);off=[0]
 for x in docs:off.append(off[-1]+len(x))
 H=max(map(len,docs))+4;checks=maps=unresolved=samples=0;stats=[]
 for program,dn,dd in ((0,2,105),(1,3,5),(0,0,1)):
  writer=provider_wire(base,3,{program:2});cp=direct_wire(writer,dn,dd)if dn else writer
  want=exact(writer,dn,dd,raw,off)[0]
  B=F(1);M=ExactFrozen(base)
  for doc in docs:
   for i,c in enumerate(doc):B*=M.probability(M.leaf(doc[:i]),c)
  for route,cache in (("interval",0),("interval",1),("exact",0)):
   N=NativeDGRReplay(lib,cp,1<<29,60,horizon=H,route=route,cache_bytes=cache,seed=13)
   R0=Ref(writer,dn,dd);ratio=F(1);pending=0;boundary=0
   for doc in docs:
    N.reset();R0.reset()
    for c in doc:
     q=R0.law();p=N.weights()
     for a,b in zip(q,p):encl(a,b);checks+=1
     z=N.greedy();goal=min(range(256),key=lambda y:(-q[y],y))
     if z is None:assert route=="interval";unresolved+=1
     else:assert z==goal;maps+=1
     if route=="exact":assert N.exact_probability(c)==q[c];checks+=1
     b0=R0.M.probability(R0.M.leaf(R0.h),c);v=R0.observe(c);assert v==q[c];encl(v,N.observe(c));checks+=1;ratio*=v/b0
     pending+=bool(R0.P);boundary+=not R0.P
   assert ratio==want;checks+=1
   s=N.gauge_stats();assert pending and boundary and s["provider"]["peak_pending"]>0
   assert s["provider"]["peak_pending"]<=max(0,s["provider"]["maxword"]-1)
   assert s["empty_resets"]==boundary
   assert s["provider"]["peak_active"]<=s["provider"]["maxword"]
   checks+=4
   if route=="exact":
    assert s["integer_updates"]==pending
    for _ in range(4):
     q=R0.law();c=N.sample();assert q[c]>0;encl(R0.observe(c),N.observe(c));samples+=1
   r=N.replay(raw,off,30);assert r["complete"];encl(want*B,r["product"]);checks+=1
   stats.append(dict(program=program,direct=(dn,dd),route=route,cache=cache,pending=pending,online=N.stats(),gauge=N.gauge_stats(),replay=r))
   N.close()
 print({"checks":checks,"maps":maps,"unresolved":unresolved,"samples":samples,"seconds":perf_counter()-t,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"routes":stats,"scope":"constructed exact full-history and independent batch parity; no natural throughput"})

