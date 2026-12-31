"""Independent exact FNG1/FNG2 native context/export/MAP/grouped score control."""
from frozen_context_native import NativeFrozen,ExactFrozen,F,Unresolved
from phase88_frozen_context import wire
from phase89_smoothing import cpwire
from semantic_context_jensen_check import lg
from time import perf_counter
from collections import Counter
import random,json,resource,sys
def value(p):m,e=p;return F(m)*F(2)**e
def inside(q,r):
 a,b=r;return value(a)<=q<=value(b)
def losscheck(result,x,p,deadline):
 count=Counter(x);n=p+8;scale=1<<p
 a,b=result.stats["raw_ticks"]
 while True:
  lo=hi=F(0)
  for q,c in count.items():
   l,h=lg(q,n);lo-=c*h*scale;hi-=c*l*scale
  if a<=lo<=hi<=b:return
  if hi<a or b<lo:raise AssertionError(("disjoint exact NLL",a,b))
  if perf_counter()>deadline:raise Unresolved("independent exact log proof cap")
  n*=2
def run(lib):
 start=perf_counter();mem=1<<27;ticks=26;checks=maps=0;reports=[]
 rows={b"":((97,7),(98,7),(99,2)),b"b":((97,5),(120,2)),b"ab":((97,3),(98,11)),b"cba":((99,9),),
       b"aba":((100,9),(120,5)),b"zaba":((98,5),),b"baab":((97,5),(98,5))}
 # Wide actual denominator path, symmetric MAP ties and inherited support.
 for d in range(1,5):rows[b"a"*d]=((97,(1<<64)-1),(98,(1<<64)-1))
 docs=(b"abacbaabazabaaaaab",b"",b"aaaaabcbaab")
 raw=b"".join(docs);off=[0]
 for q in docs:off.append(off[-1]+len(q))
 for cp in (wire(rows),cpwire(wire(rows,True),F(7,3))):
  X=NativeFrozen(lib,cp,mem,30,256,256);E=ExactFrozen(cp);ref=tuple(E.targets(raw,off,bitcap=100000,seconds=30))
  probs=[q for _,q in ref];ids=[i for i,_ in ref]
  assert X.plan()["wide_rows"]>0 and X.plan()["word_rows"]>0
  for route,go in (("dense","sparse"),("sort","dense"),("stream","sparse"),("auto","auto")):
   q=X.score(raw,30,ticks,off,mem,route,go,targets=True,leaves=True);assert list(q.leaves)==ids
   for p,z in zip(probs,q.targets):assert inside(p,z.pair());checks+=1
   losscheck(q,probs,ticks,perf_counter()+30);a,b=q.stats["raw_ticks"];c,d=q.stats["paid_ticks"];assert c-a==d-b==8*len(cp)*(1<<ticks)
   # Same law via external causal leaf-ID adapter; original outputs held.
   if route=="dense":
    z=X.score(raw,30,ticks,off,mem,"sort","sparse",targets=True,leaf_ids=q.leaves)
    assert all(inside(p,v.pair())for p,v in zip(probs,z.targets));losscheck(z,probs,ticks,perf_counter()+30);z.close()
   reports.append(q.stats);q.close()
  for i,c in zip(ids,raw):
   if X.plan()["word_rows"]:
    try:v=X.exact_word(i,c);assert v==E.probability(i,c);checks+=1
    except Unresolved:pass
  S=X.session(301)
  for d in docs:
   S.reset();hist=b""
   for c in d:
    i=E.leaf(hist);assert S.leaf()==i
    v=E.weights(i,bitcap=100000);z=S.weights();assert sum(v)==1 and all(inside(a,b)for a,b in zip(v,z));checks+=256
    g=S.greedy(100000,30);assert g==min(range(256),key=lambda c:(-v[c],c));maps+=1
    assert 0<=S.sample()<256;assert inside(v[c],S.observe(c));hist+=bytes((c,));checks+=1
  ss=S.stats();assert ss["map_exact_words"]>0 and ss["map_big"]>0;S.close();X.close()
 # Same constructed immutable model/raw consumer, no natural training.
 # Native streaming vs grouped exact counts with all preparation charged.
 cp=cpwire(wire(rows,True),F(2));rng=random.Random(29);raw=(b"abacbaabazabaaaabab"*1024)+bytes(rng.choice(b"abzc")for _ in range(1024))
 P=[];T=[];loss=[];S=[]
 for route in ("stream","dense","sort"):
  a=perf_counter();M=NativeFrozen(lib,cp,mem,30,64,256);prep=perf_counter()-a
  b=perf_counter();q=M.score(raw,30,ticks,memory=mem,route=route,goto="sparse");score=perf_counter()-b
  P.append(prep);T.append(prep+score);loss.append(q.stats["raw_ticks"]);S.append(q.stats);q.close();M.close()
 assert loss[0]==loss[1]==loss[2]
 return dict(status="PASS",exact_enclosures=checks,exact_maps=maps,controls=reports,matched_bytes=len(raw),matched_ticks=loss[0],
  routes=("stream","dense","sort"),prepare=P,useful=T,route_stats=S,total_s=perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else "./libfrozen_context_native.so")))
