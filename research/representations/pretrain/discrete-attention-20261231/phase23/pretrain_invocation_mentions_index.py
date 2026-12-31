r"""Chronological exact span pointers over already-observed immutable raw bytes. Root's literal ABI is
[0-9]+(?:\.[0-9]+)?; this extractor is NOT described as learned. User-defined replacement extractors
may use same checkpoint scheme if they implement causal snapshot/step/restore, with their real state cost."""
from dataclasses import dataclass
import re,sys
LEX=re.compile(rb'[0-9]+(?:\.[0-9]+)?')
def _step(state,start,i,c):
 d=48<=c<=57
 if state==0:return (1,i,None) if d else (0,i,None)
 if state==1:
  if d:return 1,start,None
  if c==46:return 2,start,None
  return 0,i,(start,i)
 if state==2:
  if d:return 3,start,None
  return 0,i,(start,i-1)
 if d:return 3,start,None
 return 0,i,(start,i)
@dataclass(frozen=True)
class Cut:
 t:int
 closed:int
 tail:object
 @property
 def n(self):return self.closed+int(self.tail is not None)

class Mentions:
 def __init__(self,raw,checkpoint_bytes=0,max_bytes=None):
  H=sys.maxsize if max_bytes is None else max_bytes
  if not isinstance(H,int) or H<0 or not isinstance(checkpoint_bytes,int) or checkpoint_bytes<0:raise ValueError('resource')
  self.raw=raw;self.H=H;self.w=max(1,(H.bit_length()+7)//8);self.stride=1+2*self.w
  self.K=checkpoint_bytes//self.stride;self.buf=bytearray(self.K*self.stride)
  self.g=1;self.nanchors=0;self.t=self.closed=self.state=self.start=0;self.seek_bytes=self.seek_queries=0
 def _load(self,j):
  # 1-based grid checkpoint j; (raw prefix length is j*g).
  off=(j-1)*self.stride;w=self.w;b=self.buf
  return int.from_bytes(b[off:off+w],'little'),b[off+w],int.from_bytes(b[off+w+1:off+2*w+1],'little')
 def _anchor(self):
  if not self.K or self.t%self.g:return
  if self.nanchors==self.K:
   for j in range(1,self.nanchors//2+1):
    i=(2*j-1)*self.stride;o=(j-1)*self.stride;self.buf[o:o+self.stride]=self.buf[i:i+self.stride]
   self.nanchors//=2;self.g*=2
   if self.t%self.g:return
  j=self.nanchors*self.stride;w=self.w
  self.buf[j:j+w]=self.closed.to_bytes(w,'little');self.buf[j+w]=self.state
  self.buf[j+w+1:j+2*w+1]=self.start.to_bytes(w,'little');self.nanchors+=1
 def observe(self,c):
  i=self.t
  if i>=self.H or len(self.raw)!=i+1 or self.raw[i]!=c:raise ValueError('only one newly observed byte, immutable prefix, within H')
  self.state,self.start,x=_step(self.state,self.start,i,c);self.closed+=int(x is not None);self.t=i+1;self._anchor()
  return x
 def cut(self,committed_only=False):
  tail=None if committed_only or not self.state else (self.start,self.t-int(self.state==2))
  return Cut(self.t,self.closed,tail)
 def select(self,cut,i,newest=False):
  if newest:i=cut.n-1-i
  if not 0<=i<cut.n:raise IndexError('occurrence')
  if i==cut.closed:return cut.tail
  self.seek_queries+=1;lo=0;hi=min(self.nanchors,cut.t//self.g)
  while lo<hi:
   m=(lo+hi+1)//2
   if self._load(m)[0]<=i:lo=m
   else:hi=m-1
  n,st,a=self._load(lo) if lo else (0,0,0);p=lo*self.g
  for k in range(p,cut.t):
   self.seek_bytes+=1;st,a,x=_step(st,a,k,self.raw[k])
   if x is not None:
    if n==i:return x
    n+=1
  raise AssertionError('checkpoint or cut invalid')
 def stream(self,cut):
  # Rewind at beginning; no copies of raw substring and no allocation proportional to all occurrences.
  for j,v in enumerate(LEX.finditer(self.raw,0,cut.t)):
   if j>=cut.n:break
   yield v.span()
 def view(self,sp):return memoryview(self.raw)[sp[0]:sp[1]]
 def literal(self,sp):return bytes(self.view(sp))
 def copy_tail(self,cut,shape,bound,cyclic=False,reverse=False):
  # shape2: chronological last len(shape)+1, repeating history with root's orientation for short source.
  d=len(shape)+1;n=cut.n
  if not n:return None
  if not cyclic and n<d:return None
  # mode4 = reversal of (newest, next-newest,...) cycled; mode5 = no reversal.
  js=[i%n for i in range(d)]
  if reverse:js.reverse()
  return b''.join(self.literal(self.select(cut,j,True))+x for j,x in zip(js,tuple(shape)+(bound,)))
