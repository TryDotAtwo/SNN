"""Constructed exact NCL1/NCL2 observer control; no corpus."""
import sys
from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
from ncl_online import *
from phase88_frozen_context import wire as fngwire
from phase89_smoothing import cpwire
from phase100_neutral_lift import wire,exact
def ep(x):m,e=x;return m*F(2)**e
def encl(q,r):a,b=map(ep,r);assert a<=q<=b,(q,r)
class Ref:
 def __init__(self,cp):
  base,t,d,w=read(cp);self.M=ExactFrozen(base);self.A0=tuple(x*d for x in t);v=sum(t)if cp[:4]==b"NCL2"else None
  self.C={s:(v if v is not None else t[len(s)])*u for s,u in w.items()};self.reset()
 def reset(self):self.h=b"";self.A=F(1);self.S={};self.P={}
 def word(self,w):
  p=F(1);h=self.h
  for c in w:p*=self.M.probability(self.M.leaf(h),c);h+=bytes((c,))
  return p
 def prepare(self):
  B=self.M.weights(self.M.leaf(self.h));W={w:u*self.word(w)for w,u in self.C.items()};z=sum(self.A0)+sum(W.values())
  return B,W,z
 def law(self):
  B,W,z=self.prepare();a=sum(self.S.values())+self.A*sum(self.A0)/z;q=[a*p for p in B]
  for w,p in self.P.items():q[w[0]]+=p
  for w,p in W.items():q[w[0]]+=self.A*p/z
  assert sum(q)==1 and min(q)>0;return tuple(q)
 def observe(self,c):
  B,W,z=self.prepare();a=F(0);S=defaultdict(F);P=defaultdict(F)
  def sh(l,v):
   nonlocal a
   if l:S[l]+=v
   else:a+=v
  def bo(w,v):
   nonlocal a
   if w:P[w]+=v
   else:a+=v
  for l,p in self.S.items():sh(l-1,p*B[c])
  for w,p in self.P.items():
   if w[0]==c:bo(w[1:],p)
  for l,p in enumerate(self.A0):
   if p:sh(l-1,self.A*p*B[c]/z)
  for w,p in W.items():
   if w[0]==c:bo(w[1:],self.A*p/z)
  v=a+sum(S.values())+sum(P.values());assert v>0
  self.A=a/v;self.S={l:p/v for l,p in S.items()if p};self.P={w:p/v for w,p in P.items()if p};self.h+=bytes((c,));return v
if __name__=="__main__":
 t=perf_counter();lib=sys.argv[1]
 base=cpwire(fngwire({b"":((97,3),(98,2),(99,1)),b"a":((97,1),(98,5)),b"ab":((97,6),(99,1)),b"aba":((98,5),),b"baa":((97,2),(99,3)),b"b":((97,1),(98,1))},True),F(1))
 cops=[wire(base,(0,2,0,3),1,{}),wire(base,(0,3,2,1),2,{b"a":1,b"ab":7,b"aba":3,b"baa":5}),wire(base,(0,4,0,2),3,{b"ab":8,b"baa":2},effective=True)]
 docs=(b"ababaabbac",b"",b"baabab");H=max(map(len,docs))+4
 checks=maps=unresolved=samples=0;rows=[]
 for cp in cops:
  routes=(("interval",H,0),("interval",0,0),("interval",H,1),("exact",H,0))
  for route,h,cache in routes:
   N=NativeNCL(lib,cp,1<<30,60,horizon=h,cache_bytes=cache,route=route,seed=17);R0=Ref(cp);ratio=F(1);allbase=F(1)
   for doc in docs:
    N.reset();R0.reset()
    for c in doc:
     q=R0.law();p=N.weights()
     for a,b in zip(q,p):encl(a,b);checks+=1
     want=min(range(256),key=lambda y:(-q[y],y));z=N.greedy()
     if z is None:assert route=="interval";unresolved+=1
     else:assert z==want,(z,want);maps+=1
     if route=="exact":
      assert N.exact_probability(c)==q[c];checks+=1
     b0=R0.M.probability(R0.M.leaf(R0.h),c);v=R0.observe(c);assert v==q[c];encl(v,N.observe(c));checks+=1;ratio*=v/b0
   raw=b"".join(docs);off=[0]
   for x in docs:off.append(off[-1]+len(x))
   assert ratio==exact(cp,raw,tuple(off));checks+=1
   if route=="exact":
    for _ in range(4):
     q=R0.law();c=N.sample();assert 0<=c<256 and q[c]>0;v=R0.observe(c);encl(v,N.observe(c));samples+=1
   st=N.stats();rows.append(dict(route=route,horizon=h,cache=cache,stats=st,prepare=N.preparation["full_seconds"]));N.close()
 print({"checks":checks,"certified_maps":maps,"unresolved_maps":unresolved,"exact_samples":samples,"seconds":perf_counter()-t,"routes":rows,"scope":"constructed only, independent absolute hidden-posteriors vs relative interval and common integer exact routes"})

