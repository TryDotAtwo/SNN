"""Shared raw open-vocabulary spelling plus protective complete-document mixture.
No task labels/integer IDs are provided. Sparse raw source support learns from earlier
complete segments, resetting documents; all unseen spellings retain positive mass.
"""
import collections,math
from record_fold import bgp
from record_fold_deploy import ladd
from raw_latent_scope import Kernel,lse
class Surface:
 def __init__(self,bg,D):
  self.bg=bg;self.D=frozenset(D);self.h=[256,256];self.u=[-math.log(2)]*2;self.C=collections.Counter();self.n=0
  self.buf=bytearray();self.lb=0.;self.live={}
 def _bp(self,x):return ladd(self.u[0]+math.log(bgp(self.bg,self.h,x)),self.u[1]-math.log(256))
 def vec(self):
  a=math.exp(self.lb);v=[a*math.exp(self._bp(x)) for x in range(256)];n=len(self.buf)
  for key,lg in self.live.items():v[key[n]]+=math.exp(lg)
  return v
 def observe(self,x):
  wb=math.log(bgp(self.bg,self.h,x));u0=self.u[0]+wb;u1=self.u[1]-math.log(256);b=ladd(u0,u1);self.u=[u0-b,u1-b];self.h=(self.h+[x])[-2:]
  k=len(self.buf);solid={y:ln for y,ln in self.live.items() if y[k]==x};p=lse([self.lb+b,*solid.values()]);self.buf.append(x)
  if x in self.D:
   self.C[bytes(self.buf)]+=1;self.n+=1;cnt=len(self.C);den=self.n+cnt;self.lb=math.log(cnt/den);self.live={y:math.log(n/den) for y,n in self.C.items()};self.buf.clear()
  else:
   self.lb+=b-p;self.live={y:ln-p for y,ln in solid.items()}
  return p
class Program:
 def __init__(self,bg,ops,scope,tick):
  self.bg=bg;self.Native=Kernel(ops,scope,tick);self.D=Surface(bg,[self.Native.o,self.Native.i])
  self.logw=[-math.log(3)]*3
 def predict(self):
  b=self.D.vec();v=self.Native.vector(b);w=[math.exp(x) for x in self.logw]
  return dict(open=b,operand=v,guard=[w[0]/256+w[1]*a+w[2]*n for a,n in zip(b,v)])
 def observe(self,x):
  lp=self.D.observe(x);z=self.Native.observe(x,lp);r=[-math.log(256),lp,z]
  j=[a+b for a,b in zip(self.logw,r)];s=lse(j);self.logw=[v-s for v in j]
  return dict(uniform=r[0],open=lp,operand=z,guard=s)
