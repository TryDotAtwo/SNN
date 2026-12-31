"""Transactional causal marker/native preview for barrier observation.
Only selected/external byte is previewed; the current fresh emitter law
remains from the preceding committed prefix until native observe succeeds.
"""
from semantic_online_generation import FrameTracker,ExactFilter
from mixed_frame_phase73_model import native
from fractions import Fraction as F
from collections import Counter,deque
from dataclasses import dataclass

@dataclass
class Preview:
 law:tuple
 updates:tuple
 marker:bool
 calls:int
class PreviewTracker(FrameTracker):
 def preview(self,c):
  self.raw.append(c);i=len(self.raw);U=[];C={};L={};hits=False;calls=0
  try:
   for j,r in enumerate(self.F.decoded_rules):
    if not self.raw.endswith(r.marker):continue
    hits=True;p=self.last[j];q=i-r.trim;H=deque(self.H[j],maxlen=self.H[j].maxlen);U.append((j,i,H))
    if q<p:H.clear();continue
    v=bytes(self.raw[p:q]);
    if not v:
     if r.mode==2:H.clear();continue
     if r.mode==1:continue
    H.append(v)
    if len(H)<H.maxlen:continue
    a=tuple(H);calls+=1;z=native(self.F.decoded_modules[r.module],a,r.app)
    if z is not None:C[j]=a;L[j]=z
   P=Counter()
   if L:
    A=tuple(sorted(L));w=self.M.weights(A,C)if hasattr(self.M,'weights')else(1,)*len(A);d=sum(w)
    for j,p in zip(A,w):
     if p:
      for x,y in L[j]:P[x]+=F(p,d)*y
    assert sum(P.values())==1
   return Preview(tuple(sorted(P.items())),tuple(U),hits,calls)
  finally:self.raw.pop()
 def commit(self,c,p):
  self.raw.append(c);self.law=p.law;self.calls+=p.calls;self.active+=bool(p.law)
  for j,i,H in p.updates:self.last[j]=i;self.H[j]=H
 def append(self,c):self.commit(c,self.preview(c))
 def barrier(self,p):
  v=getattr(self.M,'policy',0);return p.marker if v==1 else bool(p.law)if v==2 else False

class BarrierExactFilter(ExactFilter):
 def observe(self,c,hit=False):
  self.check();l,P,W=self.branches();z=self.ppm.vec(self.raw)[c]*l;a=t0=z;t=len(self.raw);Q={};N=Counter();q=bytes([c])
  for age,v in P.items():
   p=(bytes(self.raw[t-age:])if age else b'')+q;x,y=self.counts(p,t-age)
   if hit:x=y
   a+=v*x;t0+=v*y
   if y>x:Q[age+1]=v
  for w,v in W.items():
   if w[0]!=c:continue
   t0+=v
   if len(w)==1:a+=v
   else:N[w[1:]]+=v
  assert 0<a<=t0;prob=t0/self.T;self.A=a;self.T=t0;self.copy=Q;self.pending=N;self.ppm.update(self.raw,c);self.raw.append(c)
  import sys,ctypes as C
  for n in range(1,min(len(self.raw),self.K)+1):
   w=bytes(self.raw[-n:]);v=self.pos.get(w)
   if v is None:v=([],[0]);self.pos[w]=v;self.named+=sys.getsizeof(w)+sys.getsizeof(v[0])+sys.getsizeof(v[1])
   e,s=v;e.append(t);s.append(s[-1]+t);self.named+=2*sys.getsizeof(t)+2*C.sizeof(C.c_void_p)
  self.fresh=();return prob
