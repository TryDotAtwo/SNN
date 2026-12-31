"""Portable MNL6 all-acquired source model. Exact semantic source probability,
log-domain native renewal and generic shared raw/TO1 backbone.
"""
import math
import numpy as np
from native_tz_offers import Sources
from learned_native_fst import Native,AI
from learned_composition import chains,assoc
from learned_composition_int import IntegerComposition
from gsm_arithmetic_deploy import Cursor,unpackbase
from mixed_native_lm import probs
from stochastic_native import lq
from native_renewal_deploy import lse
class Model:
 def __init__(self,w):
  r=Cursor(w);assert r.take(4)==b'MNL6';n,mask=r.take(2);self.k=[(r.take(1)[0]+1 if mask>>i&1 else 0) for i in range(5)];self.order=list(r.take(n));self.B,o=unpackbase(r.field());assert o==4
  self.TO=Sources(r.field()) if self.k[0] or self.k[1] else None
  self.F=Native.load(r.field()) if self.k[2] or self.k[4] else None
  self.G=Native.load(r.field()) if self.k[3] else None
  self.cside=self.cgate=0
  if self.k[4]:self.cside,self.cgate=r.take(2)
  assert r.i==len(w);self.reset()
 def reset(self):
  self.h=self.n=0;self.raw=bytearray();self.boundary=0.;self.open=[];self.offers={};self.cache={}
  if self.TO:self.TO.reset()
 def base(self,y):
  p=probs(self.B,self.h,self.n,y)
  if self.TO:
   O=self.TO.offers()
   for i,(x,g) in enumerate(O):
    f=g*self.k[i]/256;p=(1-f)*p+f*(x==y)
  return p
 def activation(self):
  self.offers={};raw=bytes(self.raw)
  for j,N in enumerate((self.F,self.G)):
   if N is None or not self.k[j+2]:continue
   q=N.fresh_source(raw)
   if q:self.offers[j]=(q,N.gate/256)
  if self.k[4]:
   for p,w in reversed(chains(self.F,raw)):
    if p==len(raw):self.offers[2]=(w,self.cgate/256);break
 def start(self):
  out=self.open.copy();rem=self.boundary
  for j in self.order:
   if j not in self.offers:continue
   w,g=self.offers[j];g*=self.k[j+2]/256
   if not g:continue
   out.append((j,rem+math.log(g),w,b'',0.));rem+=math.log1p(-g)
  return rem,out
 def atom(self,j,w,x):
  if j==0:return self.F.atom_prefix(*w,x)
  if j==1:return self.G.atom_prefix(*w,x)
  key=tuple(w)
  if key not in self.cache:self.cache[key]=IntegerComposition(self.F,assoc(len(w),bool(self.cside)),w)
  C=self.cache[key]
  if x[-1:]==bytes([self.F.marker]) and all(y in AI for y in x[:-1]):return C.likelihood_auto(x[:-1])[0]
  return C.atom_prefix(x)
 def transition(self,j,w,p,old,y):
  x=p+bytes([y]);q=self.atom(j,w,x);new=lq(q)
  if new==-math.inf:return -math.inf,False,x,new
  N=self.G if j==1 else self.F;done=y==N.marker and y not in AI
  return new-old,done,x,new
 def logp(self,y):
  b,O=self.start();v=[b+math.log(self.base(y))]
  for j,w,a,p,old in O:
   l,d,x,n=self.transition(j,a,p,old,y);v.append(w+l)
  return lse(v)
 def observe(self,y):
  b,O=self.start();v=[b+math.log(self.base(y))];new=[]
  for j,w,a,p,old in O:
   l,d,x,n=self.transition(j,a,p,old,y)
   if l==-math.inf:continue
   if d:v.append(w+l)
   else:new.append((j,w+l,a,x,n))
  b=lse(v);z=lse([b]+[w for j,w,a,x,n in new]);self.boundary=b-z
  P={}
  for j,w,a,x,n in new:P.setdefault((j,a,x,n),[]).append(w-z)
  self.open=[(j,lse(w),a,x,n) for (j,a,x,n),w in P.items()]
  self.raw.append(y);self.h=((self.h<<8)|y)&((1<<32)-1);self.n=min(4,self.n+1)
  if self.TO:self.TO.observe(y)
  self.activation()
  return z
 def vec(self):return np.array([math.exp(self.logp(y)) for y in range(256)])
 def feed(self,d):self.reset();return math.fsum(self.observe(y) for y in d)
