"""FB1: portable strictly on-path one-bit addressed source for an arbitrary positive causal
byte predictor. Standalone reweight() and compact field adapter are separate. Underlying
dictionary keys, raw source buffer, statistical fallback and attachment are not bitpacked.
"""
import math
from pretrain_record_objects_compiled import Model as Raw,Writers
from pretrain_value_selector import getv
class Alphabet:
 def __init__(self,w,delims):
  self.k=bytearray(256);self.enabled=bool(w)
  if not w:return
  if len(w)<4 or w[:3]!=b'FB1' or w[3] not in (0,1):raise ValueError('FB1')
  if w[3]==0:
   if len(w)!=36:raise ValueError('FB1 bitmap')
   for j in range(256):self.k[j]=(w[4+j//8]>>(j%8))&1
  else:
   n,p=getv(w,4);entries=w[p:]
   if len(entries)!=n or bytes(sorted(set(entries)))!=entries:raise ValueError('FB1 keys')
   for j in entries:self.k[j]=1
  if not any(self.k) or any(self.k[x] for x in delims):raise ValueError('FB1 invalid alphabet')
 def word(self,v):return self.k[v[0]] if v else 0 # END and all delimiter bytes share the zero class
def reweight(p,k,b,f):
 """p: current prefix's common next-byte probabilities; k maps raw bytes to native classes.
 No counterfactual evaluation. Call only when b is fresh at field start. If f=0 fallback.
 """
 if b is None or f==0:return p
 if not 0<=f<1 or b not in (0,1) or len(p)!=256 or len(k)!=256:raise ValueError('mixture')
 a=math.fsum(s for s,j in zip(p,k) if j==b)
 if a<=0:raise ArithmeticError('base assigns zero to requested class')
 z=1.-f;return [z*s+(f*(s/a) if j==b else 0.) for s,j in zip(p,k)]
class BitStore(Writers):
 def __init__(self,bg,H,A,control):
  if any(p[0]==4 for p,j in H.values()):raise ValueError('current raw keyed ABI only supports latest')
  super().__init__(bg,{c:v for c,v in H.items() if v[0][0]!=3})
  self.projs=sorted({p[1:4] for p,j in H.values() if p[0]==3});self.al=A;self.addr={};self.bits=bytearray();self.control=control;self.unkeyed={}
 def record(self,row):
  super().record(row)
  if not row:return
  t=self.bg.typ(row[0])
  for s,i,j in self.projs:
   if s not in (0,t) or j>=len(row):continue
   bit=self.al.word(row[j])
   if self.control:self.unkeyed[s,j]=bit
   if i>=len(row):continue
   addr=(s,i,j,row[i]);slot=self.addr.get(addr)
   if slot is None:
    slot=len(self.addr);self.addr[addr]=slot
    if slot//8==len(self.bits):self.bits.append(0)
   m=1<<(slot%8);self.bits[slot//8]=(self.bits[slot//8]&~m)|(bit*m)
 def code(self,p,pre):
  s,i,j,a=p[1:]
  if a>=len(pre):return None
  slot=self.addr.get((s,i,j,pre[a]))
  if slot is None:return None
  return self.unkeyed[s,j] if self.control else ((self.bits[slot//8]>>(slot%8))&1)
class Model(Raw):
 def __init__(self,base,head,wire,control=False):
  self.wire=wire;self.control=control;super().__init__(base,head)
 def reset(self):
  self.ready=False;super().reset();self.al=Alphabet(self.wire,self.bg.S)
  self.mem=BitStore(self.bg,self.head,self.al,self.control);self.ready=True;self._new()
 def _new(self):
  self.bit=None;self.f=0.
  if not getattr(self,'ready',False):super()._new();return
  ctx=self.context();p,j=self.head.get(ctx,(None,0))
  if p is None or p[0]!=3:super()._new();return
  self.h0=self.pos[ctx[1]];self.h1=self.tag[ctx];self.n0=self.h0.root;self.n1=self.h1.root;self.atom=None;self.weight=0.;self.alive=False
  if self.al.enabled:self.bit=self.mem.code(p,self.row);self.f=j/256
 def _v(self):
  if self.cache is not None:return self.cache
  wb,d,B=super()._v()
  if not self.word and self.bit is not None:self.cache=wb,d,reweight(B,self.al.k,self.bit,self.f)
  return self.cache
