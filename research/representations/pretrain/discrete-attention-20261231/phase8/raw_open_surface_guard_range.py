"""Byte-framed round-trip reference for frozen, protected Address-Scope LM.
32-bit integer range coder, 16-bit probability denominator, one base+scope descriptor.
No raw dictionaries from the evaluated documents accompany the archive. Same Python/libm ABI
assumed for predictor frequency rounding; integer coding itself platform independent.
"""
import math,itertools,collections,bisect,struct,zlib
from raw_latent_scope_deploy import load
from raw_open_surface_guard import Program
M=1<<16;FULL=1<<32;HALF=FULL>>1;Q=HALF>>1
def cum(p):
 s=math.fsum(p);f=[1+math.floor((M-256)*a/s) for a in p];left=M-sum(f)
 if not 0<=left<=256:raise ArithmeticError('invalid distribution')
 # No extra table/wire: deterministically give residual mass to its existing mode.
 f[max(range(256),key=lambda i:p[i])]+=left
 return [0,*itertools.accumulate(f)]
def uv(n):
 b=bytearray()
 while n>=128:b.append(128|n&127);n>>=7
 b.append(n);return b
class AC:
 def __init__(self,data=None):
  self.lo=0;self.hi=FULL-1;self.pending=0;self.out=bytearray();self.mask=128;self.ix=0;self.data=data;self.ival=0
  if data is not None:
   for _ in range(32):self.ival=self.ival*2+self.get()
 def get(self):
  a=0 if self.ix>=8*len(self.data) else ((self.data[self.ix//8]>>(7-self.ix%8))&1);self.ix+=1;return a
 def bit(self,b):
  if self.mask==128:self.out.append(0)
  if b:self.out[-1]|=self.mask
  self.mask=(self.mask>>1) or 128
 def emit(self,b):
  self.bit(b)
  for _ in range(self.pending):self.bit(1-b)
  self.pending=0
 def step(self,c,x=None):
  r=self.hi-self.lo+1
  if self.data is not None:x=bisect.bisect_right(c,((self.ival-self.lo+1)*M-1)//r)-1
  if not 0<=x<256:raise ValueError('bad code')
  self.hi=self.lo+r*c[x+1]//M-1;self.lo+=r*c[x]//M
  if self.hi<self.lo:raise ArithmeticError('range vanished')
  while True:
   if self.hi<HALF:d=0;b=0
   elif self.lo>=HALF:d=HALF;b=1
   elif self.lo>=Q and self.hi<3*Q:d=Q;b=None
   else:break
   if self.data is None:
    if b is None:self.pending+=1
    else:self.emit(b)
   else:self.ival=(self.ival-d)*2+self.get()
   self.lo=(self.lo-d)*2;self.hi=(self.hi-d)*2+1
  return x
 def finish(self):self.pending+=1;self.emit(0 if self.lo<Q else 1);return bytes(self.out)
def encode(ds,cp):
 bg,ops,scope,tick=load(cp);a=AC();crc=0;qll=0.;rawll=0.
 for d in ds:
  p=Program(bg,ops,scope,tick)
  for x in d:
   c=cum(p.predict()['guard']);a.step(c,x);qll-=math.log2((c[x+1]-c[x])/M);rawll-=p.observe(x)['guard']/math.log(2)
  crc=zlib.crc32(d,crc)
 header=b'RSG1'+uv(len(cp))+cp+uv(len(ds))+b''.join(uv(len(d)) for d in ds)+struct.pack('>I',crc)
 coded=a.finish()
 return header+coded,dict(header=len(header),checkpoint=len(cp),length_framing_integrity=len(header)-len(cp),arithmetic_bytes=len(coded),ideal_bits=rawll,quantized_bits=qll)
def decode(data):
 if data[:4]!=b'RSG1':raise ValueError('archive magic')
 off=4
 def var():
  nonlocal off
  n=s=0
  while off<len(data):
   c=data[off];off+=1;n|=(c&127)<<s
   if not c&128:return n
   s+=7
  raise ValueError('truncated header')
 n=var();cp=data[off:off+n];off+=n;bg,ops,scope,tick=load(cp)
 lengths=[var() for _ in range(var())];crc_expected=struct.unpack('>I',data[off:off+4])[0];off+=4
 a=AC(data[off:]);docs=[];crc=0
 for n in lengths:
  p=Program(bg,ops,scope,tick);d=bytearray()
  for _ in range(n):
   x=a.step(cum(p.predict()['guard']));d.append(x);p.observe(x)
  docs.append(bytes(d));crc=zlib.crc32(d,crc)
 if crc!=crc_expected:raise ValueError('mismatched transmitted data or local numerical ABI')
 return docs
