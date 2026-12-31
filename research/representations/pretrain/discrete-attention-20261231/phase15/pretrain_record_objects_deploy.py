"""Portable end-to-end next-byte output. No supplied field sequence at inference: only observed bytes and static structural checkpoint. Keeps all earlier object records for reference; report memory separately. Native point mass reserves the caller's exact conditional distribution over delimiter identity, including raw LF. Other character probabilities remain normalized."""
import math
from pretrain_record_objects_base import Hist,add
from pretrain_record_objects_codec import unpack as unpackbase
from pretrain_record_objects_fit import unpack
from pretrain_record_objects_memory import Memory
from collections import defaultdict
class Model:
 def __init__(self,base,head,ablate_key=False):
  self.bg=unpackbase(base);self.head=unpack(head);self.ablate=ablate_key;self.reset()
 def reset(self):
  self.mem=Memory(self.bg);self.pos=defaultdict(Hist);self.tag=defaultdict(Hist);self.row=[];self.word=bytearray();self.raw=bytearray();self.odds=0.;self.logprefix=0.;self.cache=None
 def context(self):
  j=len(self.row);return (self.bg.typ(self.row[0]) if j else 2,j)
 def _v(self):
  if self.cache is not None:return self.cache
  B=self.bg.wb.vector(self.raw);S=self.bg.S;Bdel=sum(B[x] for x in S);ctx=self.context();a0=self.pos[ctx[1]];a1=self.tag[ctx]
  exp=lambda h:(len(h.r)/(h.total+len(h.r)) if h.total else 1.)
  d0=exp(a0);d1=exp(a1);t=1/(1+math.exp(-self.odds)) if self.odds>=0 else math.exp(self.odds)/(1+math.exp(self.odds))
  pg,j=self.head.get(ctx,(None,0));v,_=self.mem.read(pg,self.row,self.ablate);f=j/256 if v is not None else 0.
  # Coefficients multiply COUNTS, not normalized rows. Guaranteed full raw support.
  cb=(1-f)*((1-t)+t*d1*d0);w0=(1-f)*t*d1/(a0.total+len(a0.r)) if a0.total else 0.;w1=(1-f)*t/(a1.total+len(a1.r)) if a1.total else 0.
  prefix=bytes(self.word);n=len(prefix);mass=defaultdict(float);end=0.
  for R,w in ((a0.r,w0),(a1.r,w1)):
   if w:
    for y,c in R.items():
     if y.startswith(prefix):
      if len(y)==n:end+=c*w
      else:mass[y[n]]+=c*w
  if f and v.startswith(prefix):
   if len(v)==n:end+=f
   else:mass[v[n]]+=f
  free=math.log(cb)+self.logprefix;sp=end+sum(mass.values());z=add(free,math.log(sp) if sp else -math.inf);x=math.exp(free-z)
  out=[p*x for p in B]
  # Ratio per term stable even if no atom currently alive or base prefix tiny.
  for c,m in mass.items():out[c]+=math.exp(math.log(m)-z)
  if end:
   e=math.exp(math.log(end)-z)
   for c in S:out[c]+=e*B[c]/Bdel
  self.cache=B,Bdel,out;return self.cache
 def probabilities(self):return list(self._v()[2])
 def greedy(self):return max(range(256),key=self._v()[2].__getitem__)
 def observe(self,x):
  B,d,z=self._v();self.cache=None;q=z[x];ctx=self.context()
  if x in self.bg.S:
   v=bytes(self.word);l=self.logprefix+math.log(d);h=self.pos[ctx[1]].logmass(v,True,l);h=self.tag[ctx].logmass(v,True,h);self.odds+=h-l
   self.pos[ctx[1]].increment(v);self.tag[ctx].increment(v);self.mem.field(v);self.row.append(v)
   if x==10:self.mem.record(self.row);self.row=[]
   self.logprefix=0.;self.word.clear()
  else:self.logprefix+=math.log(B[x]);self.word.append(x)
  self.raw.append(x)
  if len(self.raw)>self.bg.wb.order:del self.raw[0]
  return math.log(q)
 def logp(self,d):self.reset();return math.fsum(self.observe(x) for x in d)
