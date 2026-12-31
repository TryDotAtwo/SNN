"""Portable proper stopped byte Witten-Bell background.
Fit only supplied Q/answer pairs; causal context Q+LF, explicit STOP at end.
Exact rational conditional law, finite context ensures a.s. termination.
"""
from fractions import Fraction as F
from collections import Counter
import zlib,struct,math
STOP=256
def uv(x):
 assert x>=0
 a=[]
 while x>=128:a.append((x&127)|128);x>>=7
 return bytes(a+[x])
class Cursor:
 def __init__(self,b):self.b=b;self.i=0
 def take(self,n):
  s=self.b[self.i:self.i+n];assert len(s)==n;self.i+=n;return s
 def u(self):
  x=0;b=0
  while True:
   z=self.take(1)[0];x|=(z&127)<<b
   if z<128:return x
   b+=7
class Base:
 def __init__(self,counts,order):
  self.order=order;self.C=counts;self.R=[{k:(sum(D.values()),len(D),D)for k,D in T.items()}for T in counts]
  assert 0 in self.R[0];self.root=self.R[0][0];self.mask=[(1<<(8*m))-1 for m in range(order+1)]
  self.maxcache={}
 @classmethod
 def fit(cls,D,order):
  R=[{}for _ in range(order+1)];root=Counter();R[0][0]=root;mask=[(1<<(8*m))-1 for m in range(order+1)]
  for q,a in D:
   h=(q+b'\n')[-order:]if order else b'';v=int.from_bytes(h,'big');k=len(h)
   for y in tuple(a)+(STOP,):
    root[y]+=1
    for m in range(1,k+1):
     z=v&mask[m];T=R[m];r=T.get(z)
     if r is None:r={};T[z]=r
     r[y]=r.get(y,0)+1
    if y==STOP:break
    v=((v<<8)|y)&mask[order];k=min(order,k+1)
  return cls(R,order)
 def context(self,h):
  s=h[-self.order:]if self.order else b'';return len(s),int.from_bytes(s,'big')
 def prob_id(self,k,v,y):
  N,T,D=self.root;n=2*D.get(y,0)+1;d=2*N+257
  for m in range(1,k+1):
   r=self.R[m].get(v&self.mask[m])
   if r is not None:
    N,T,D=r;n=D.get(y,0)*d+T*n;d=(N+T)*d
  return F(n,d)
 def p(self,h,y):
  k,v=self.context(h);return self.prob_id(k,v,y)
 def row(self,h):
  k,v=self.context(h);return {y:self.prob_id(k,v,y)for y in range(257)}
 def factors(self,q,a):
  k,v=self.context(q+b'\n');B=[];T=[]
  for x in a:
   B.append(self.prob_id(k,v,x));T.append(self.prob_id(k,v,STOP))
   v=((v<<8)|x)&self.mask[self.order];k=min(self.order,k+1)
  T.append(self.prob_id(k,v,STOP))
  return B,T
 def maxbyte(self,h):
  key=self.context(h)
  if key not in self.maxcache:
   k,v=key;z=min(range(256),key=lambda x:(-self.prob_id(k,v,x),x));self.maxcache[key]=z
  return self.maxcache[key]
 def pack(self):
  out=bytearray(b'QBG2'+uv(self.order))
  for m,T in enumerate(self.C):
   out+=uv(len(T))
   for k,D in sorted(T.items()):
    out+=k.to_bytes(m,'big')+uv(len(D))
    for y,n in sorted(D.items()):out+=uv(y)+uv(n)
  return b'QBZ2'+zlib.compress(bytes(out),9)
 @classmethod
 def unpack(cls,b):
  assert b[:4]==b'QBZ2';z=Cursor(zlib.decompress(b[4:]));assert z.take(4)==b'QBG2';order=z.u();R=[]
  for m in range(order+1):
   T={}
   for _ in range(z.u()):
    k=int.from_bytes(z.take(m),'big');assert k not in T;D={}
    for j in range(z.u()):
     y=z.u();n=z.u();assert 0<=y<=STOP and n>0 and y not in D;D[y]=n
    assert D;T[k]=D
   R.append(T)
  assert z.i==len(z.b);return cls(R,order)
def selftest():
 D=[(b'Q',b'abc'),(b'long',b'aba'),(b'Q',b'0')];B=Base.fit(D,5);C=Base.unpack(B.pack())
 for h in (b'',b'long\n',b'Q\na',b'unseen',b'long\nab'):
  x=B.row(h);assert sum(x.values())==1 and all(p>0 for p in x.values())and x==C.row(h)
  assert B.maxbyte(h)==min(range(256),key=lambda y:(-x[y],y))
 for q,a in D:
  P,T=B.factors(q,a)
  assert P==[B.p(q+b'\n'+a[:j],x)for j,x in enumerate(a)]
  assert T==[B.p(q+b'\n'+a[:j],STOP)for j in range(len(a)+1)]
 return {'normalization':5,'factors':3}
if __name__=='__main__':print(selftest())
