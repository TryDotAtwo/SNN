"""MNL5 reference raw online stochastic segment decoder.
No future bytes, no externally selected latent segmentation.
"""
import math
import numpy as np
from gsm_arithmetic_deploy import Cursor,unpackbase
from mixed_native_lm import ArOffer,probs
from pretrain_record_objects_offer import Offer
from learned_native_fst import Native,AI
from native_renewal_deploy import lse
from stochastic_native import lq
class Model:
 def __init__(self,w):
    r=Cursor(w);assert r.take(4)==b'MNL5';self.order=[];self.g={}
    for _ in range(r.take(1)[0]):
      j,g=r.take(2);assert j not in self.g;self.order.append(j);self.g[j]=g+1
    self.B,order=unpackbase(r.field());assert order==4
    self.A=self.O=self.F=None
    for j in self.order:
      if j==0:self.A=ArOffer(r.field(),r.field())
      elif j==1:self.O=Offer(r.field())
      elif j==2:self.F=Native.load(r.field())
      else:raise ValueError(j)
    assert r.i==len(w);self.reset()
 def reset(self):
    self.h=self.k=0;self.raw=bytearray();self.boundary=0.;self.open=[];self.ao=None
    if self.A:self.A.reset()
    if self.O:self.O.reset()
    self.bo=self.O.offer() if self.O else None
    self.fo=None
 def base(self,y):return probs(self.B,self.h,self.k,y)
 def start(self):
    rem=self.boundary;O=self.open.copy()
    for j in self.order:
      if j==0 and self.ao:
        s,g=self.ao;x=g*self.g[j]/256;v=(s,())
      elif j==1 and self.bo and self.bo[0] is not None and self.bo[1]:
        s,g,S=self.bo;x=g*self.g[j]/65536;v=(s,tuple(S))
      elif j==2 and self.fo:
        a,b=self.fo;x=self.F.gate*self.g[j]/65536;v=(a,b,b'',0.)
      else:continue
      if x:O.append((j,rem+math.log(x),v));rem+=math.log1p(-x)
    return rem,O
 def transition(self,j,v,y):
    if j in (0,1):
      s,S=v
      if s:
        if s[0]!=y:return -math.inf,False,v
        return 0.,len(s)==1 and not S,(s[1:],S)
      if S and y in S:return math.log(self.base(y))-math.log(math.fsum(self.base(c) for c in S)),True,v
      return -math.inf,False,v
    a,b,p,old=v
    x=p+bytes([y]);q=self.F.atom_prefix(a,b,x);new=lq(q)
    if new==-math.inf:return -math.inf,False,v
    done=y==self.F.marker and y not in AI
    return new-old,done,(a,b,x,new)
 def logp(self,y):
    b,O=self.start();z=[b+math.log(self.base(y))]
    for j,w,v in O:
      l,done,u=self.transition(j,v,y);z.append(w+l)
    return lse(z)
 def observe(self,y):
    b,O=self.start();boundary=[b+math.log(self.base(y))];new=[]
    for j,w,v in O:
      l,done,u=self.transition(j,v,y)
      if l==-math.inf:continue
      if done:boundary.append(w+l)
      else:new.append((j,w+l,u))
    b=lse(boundary);z=lse([b]+[w for j,w,u in new]);self.boundary=b-z
    group={}
    for j,w,u in new:group.setdefault((j,u),[]).append(w-z)
    self.open=[(j,lse(v),u) for (j,u),v in group.items()]
    self.h=((self.h<<8)|y)&((1<<32)-1);self.k=min(self.k+1,4);self.raw.append(y)
    if self.A:self.ao=self.A.step(y)
    if self.O:self.O.observe(y);self.bo=self.O.offer() if y in self.O.delimiters else None
    if self.F:self.fo=self.F.fresh_source(bytes(self.raw))
    return z
 def vec(self):return np.array([math.exp(self.logp(y)) for y in range(256)])
 def feed(self,d):self.reset();return math.fsum(self.observe(y) for y in d)
