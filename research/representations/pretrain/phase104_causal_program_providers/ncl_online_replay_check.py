"""Minimal one-call parity on independent constructed raw frames."""
import sys
from fractions import Fraction as F
from time import perf_counter
from ncl_online_replay import *
from ncl_online_check import Ref,encl
from phase88_frozen_context import wire as fw
from phase89_smoothing import cpwire
from phase100_neutral_lift import wire
from frozen_context_native import ExactFrozen
if __name__=="__main__":
 t=perf_counter();lib=sys.argv[1]
 base=cpwire(fw({b"":((97,4),(98,2)),b"a":((98,5),),b"ab":((97,3),(99,1)),b"aba":((98,4),),b"baa":((97,1),(99,3))},True),F(1))
 cp=wire(base,(0,2,0,3),2,{b"ab":5,b"baa":7},effective=True);docs=(b"ababaac",b"",b"baaba");raw=b"".join(docs);off=[0]
 for x in docs:off.append(off[-1]+len(x))
 B=ExactFrozen(base);rows=[];checks=0
 for name,ctx in [("FNG",base),("NCL2",cp)]:
  M=NativeFNGReplay(lib,ctx,1<<28,60)if name=="FNG"else NativeNCLReplay(lib,ctx,1<<28,60,horizon=len(raw)+8)
  ref=Ref(cp)if name=="NCL2"else None;mass=F(1);correct=0
  for doc in docs:
   if ref:ref.reset()
   for i,c in enumerate(doc):
    if ref:q=ref.law();mass*=ref.observe(c)
    else:q=B.weights(B.leaf(doc[:i]));mass*=q[c]
    correct+=min(range(256),key=lambda y:(-q[y],y))==c
  r=M.replay(raw,off,30,greedy=True);assert r["complete"]and r["docs"]==len(docs)and r["bytes"]==len(raw);encl(mass,r["product"]);assert r["correct"]<=correct<=r["correct"]+r["attempted"]-r["resolved"];checks+=3
  g,s=M.generate(8,30);h=docs[-1];p=F(1)
  for c in g:
   q=ref.law()if ref else B.weights(B.leaf(h));assert c==min(range(256),key=lambda y:(-q[y],y));p*=q[c]
   if ref:ref.observe(c)
   h+=bytes((c,))
  encl(p,s["product"]);assert s["bytes"]==len(g)and s["reason"]in (0,1);checks+=2
  rows.append(dict(arm=name,replay=r,generated=s,preparation=M.preparation["full_seconds"]));M.close()
 print({"checks":checks,"rows":rows,"seconds":perf_counter()-t,"scope":"constructed matched one-call parity, no raw workload/throughput claim"})

