"""Constructed exact TMG1/TRG1 absolute-pending observer parity.
No corpus, no controlled heldout task, no source body."""
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
import sys,resource
from tmg_online import *
from dpr_online_check import Ref as WriterRef
from phase102_causal_provider import provider_wire
from phase109_direct_provider import direct_wire,exact as dgr_exact
from phase111_transducer import trans_wire,exact as trg_exact
from phase112_multitransducer import tmg_wire,mapwire
from phase88_frozen_context import wire as fw
from phase89_smoothing import cpwire
from ncl_online_check import encl
class Ref(WriterRef):
 def __init__(self,writer,dn,dd,pairs,tn,td):
  super().__init__(writer);self.lam=F(dn,dd);self.tau=F(tn,td);self.map=dict(zip(pairs[::2],pairs[1::2]))
 def launch(self):
  W=defaultdict(F);k,u=next(iter(self.programs.items()));w=self.recipe(k)
  if w:
   W[w]=u*self.word(w)+self.den*self.lam
   t=bytes(self.map.get(c,c)for c in w)
   if t!=w and self.tau:W[t]+=self.den*self.tau
  z=self.den+sum(W.values());B=self.M.weights(self.M.leaf(self.h));return B,W,z
 def backward(self,doc):
  f=[F(0)]*(len(doc)+1);f[-1]=1
  for i in range(len(doc)-1,-1,-1):
   self.h=doc[:i];B,W,z=self.launch();g=self.den*B[doc[i]]*f[i+1];tail=doc[i:]
   for w,p in W.items():
    if tail.startswith(w):g+=p*f[i+len(w)]
    elif w.startswith(tail):g+=p
   f[i]=g/z
  self.reset();return f[0]
def main(lib):
 t=perf_counter();base=cpwire(fw({b"":((97,3),(98,2),(99,1)),b"a":((97,1),(98,5)),b"ab":((97,6),(99,1)),b"aba":((98,5),),b"baa":((97,2),(99,3)),b"b":((97,1),(98,1)),b"aa":((98,1),),b"ba":((97,2),),b"bab":((97,4),),b"cba":((97,1),)},True),F(1))
 cases=((0,{97:98},1,7,"TRG",b"xabaxbbbxaba"),(1,{97:98,98:97},2,5,"TMG",b"xabaxbabxab"),(0,{97:99,98:99},3,4,"TMG",b"xabaxcccxa"),(0,{},0,1,"DGR",b"xabaxabax"))
 checks=maps=unresolved=samples=0;stats=[]
 for key,P,tn,td,tag,doc in cases:
  writer=provider_wire(base,3,{key:2});dn,dd=2,105;inc=direct_wire(writer,dn,dd);pairs=mapwire(P)
  cp=(trans_wire(inc,*tuple(P.items())[0],tn,td)if tag=="TRG"else tmg_wire(inc,P,tn,td)if tag=="TMG"else inc)
  docs=(doc,b"",b"xabaxab");raw=b"".join(docs);off=[0]
  for x in docs:off.append(off[-1]+len(x))
  r=Ref(writer,dn,dd,pairs,tn,td);want=F(1);B0=F(1)
  for x in docs:
   want*=r.backward(x)
   for i,c in enumerate(x):B0*=r.M.probability(r.M.leaf(x[:i]),c)
  if tag=="TRG":assert want==B0*trg_exact(inc,*tuple(P.items())[0],tn,td,raw,off)[0];checks+=1
  if tag=="DGR":assert want==B0*dgr_exact(writer,dn,dd,raw,off)[0];checks+=1
  for route,idx in (("interval","auto"),("interval","scan"),("exact","auto")):
   N=NativeTMGReplay(lib,cp,1<<29,60,horizon=max(map(len,docs))+4,route=route,map_index=idx,seed=13);product=F(1);seen=0
   for x in docs:
    N.reset();r.reset()
    for c in x:
     q=r.law();p=N.weights()
     for a,b in zip(q,p):encl(a,b);checks+=1
     z=N.greedy();goal=min(range(256),key=lambda y:(-q[y],y))
     if z is None:assert route=="interval";unresolved+=1
     else:assert z==goal;maps+=1
     if route=="exact":assert N.exact_probability(c)==q[c];checks+=1
     v=r.observe(c);assert v==q[c];encl(v,N.observe(c));checks+=1;product*=v
     seen=max(seen,N.map_stats()["transformed_pending"])
   assert product==want;checks+=1
   s=N.map_stats();assert s["provider"]["peak_pending"]<=2*max(0,s["provider"]["maxword"]-1)
   if P:
    assert s["transformed_launches"] and seen
    if idx=="scan":assert not s["bitset_bytes"] and s["scan_steps"]
    else:assert s["bitset_bytes"]
   else:assert not s["transformed_launches"] and not seen
   checks+=3
   if route=="exact":
    for _ in range(2):
     q=r.law();c=N.sample();assert q[c]>0;encl(r.observe(c),N.observe(c));samples+=1
   z=N.replay(raw,off,30);assert z["complete"];encl(want,z["product"]);checks+=1
   stats.append(dict(tag=tag,route=route,index=idx,mapping=s,online=N.stats(),replay=z));N.close()
 print({"checks":checks,"maps":maps,"unresolved":unresolved,"samples":samples,"seconds":perf_counter()-t,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"routes":stats})
if __name__=="__main__":main(sys.argv[1])

