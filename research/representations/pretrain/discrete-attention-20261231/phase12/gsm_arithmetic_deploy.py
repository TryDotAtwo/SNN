"""Portable grammar + exact WB count checkpoint; causal bytewise decoder."""
import gzip,math,sys,json,hashlib
from fractions import Fraction
import numpy as np
from gsm_raw_arithmetic import OPS,GATES,apply,render,basefit,docload,uv,field
class Cursor:
 def __init__(self,b):self.b=b;self.i=0
 def take(self,n):
  b=self.b[self.i:self.i+n];self.i+=n
  if len(b)!=n:raise ValueError('truncated')
  return b
 def u(self):
  out=0;s=0
  while True:
   k=self.take(1)[0];out|=(k&127)<<s
   if k<128:return out
   s+=7
 def field(self):return self.take(self.u())
def packbase(B,order):
 out=bytearray(b'GBG1'+bytes([order])+uv(len(B)))
 for (m,h),(n,z,C) in sorted(B.items()):
  out.extend(bytes([m])+h.to_bytes(m,'big')+uv(len(C)))
  for y,c in sorted(C.items()):out.extend(bytes([y])+uv(c))
 return gzip.compress(bytes(out),mtime=0)
def unpackbase(b):
 r=Cursor(gzip.decompress(b));assert r.take(4)==b'GBG1';order=r.take(1)[0];B={}
 for _ in range(r.u()):
  m=r.take(1)[0];h=int.from_bytes(r.take(m),'big');C={}
  for _ in range(r.u()):
   y=r.take(1)[0];v=r.u();C[y]=v
  B[(m,h)]=(sum(C.values()),len(C),C)
 assert r.i==len(r.b);return B,order
def unpackgrammar(b):
 r=Cursor(b);assert r.take(4)==b'GRA1';order=r.take(1)[0];rules=[]
 for j in range(r.u()):
  oid,gi=r.take(2);op,bd,suf=r.field(),r.field(),r.field();val=None
  if oid==255:val=r.field()
  if oid==254:
   val={}
   for _ in range(r.u()):
    a=Fraction(r.field().decode());b=Fraction(r.field().decode());v=r.field();val[(a,b)]=v
  rules.append((op,bd,suf,oid,GATES[gi],val))
 assert r.i==len(r.b);return order,rules
class LM:
 def __init__(self,B,order,rules):
  self.B=B;self.order=order;self.M=(1<<(8*order))-1
  self.rules={}
  for op,bd,suf,oid,g,v in rules:
   assert bd and bd[:1]!=b'.'
   self.rules[(op,bd)]=(suf,oid,g,v)
  self.opmax={}
  for op,bd in self.rules:self.opmax[op]=max(self.opmax.get(op,0),len(bd))
  self.argmax_cache={}
  self.reset()
 def reset(self):
  self.h=self.k=0;self.phase=0;self.num=bytearray();self.gap=bytearray();self.op=b''
  self.prev=None;self.pair=None;self.pending=None;self.at=0;self.pos=0;self.start=-1;self.logbase=0.;self.good=False;self.g=0.;self.events=[]
 def baseprob(self,y):
  n,z,c=self.B[(0,0)];p=(c.get(y,0)+.5)/(n+128)
  for m in range(1,self.k+1):
   u=self.B.get((m,self.h&((1<<(8*m))-1)))
   if u:
    n,z,c=u;p=(c.get(y,0)+z*p)/(n+z)
  return p
 def weight(self):
  if self.pending is None or not self.good:return 0.
  return self.g/(self.g+(1-self.g)*math.exp(self.logbase))
 def logprob(self,y):
  l=math.log(self.baseprob(y))
  if self.pending is None or not self.good:return l
  a=math.log(self.g);b=math.log1p(-self.g)+self.logbase
  den=max(a,b)+math.log1p(math.exp(-abs(a-b)))
  m=b+l
  if y!=self.pending[self.at]:return m-den
  return max(a,m)+math.log1p(math.exp(-abs(a-m)))-den
 def prob(self,y):return math.exp(self.logprob(y))
 def vec(self):
  # full vector only at generation, scalar observation for long raw prefixes
  v=np.fromiter((self.baseprob(y) for y in range(256)),dtype=np.float64,count=256)
  w=self.weight();v*=1-w
  if self.pending is not None:v[self.pending[self.at]]+=w
  return v
 def greedy(self):
  # Exact argmax of the same normalized law. Only the atom byte can change rank;
  # cache base max for exact observed suffix, not a fixed target or device.
  k=self.k;h=self.h
  while k and (k,h&((1<<(8*k))-1)) not in self.B:k-=1
  key=k,h&((1<<(8*k))-1)
  if key not in self.argmax_cache:
   y=max(range(256),key=lambda y:self.baseprob(y))
   self.argmax_cache[key]=y
  a=self.argmax_cache[key]
  if self.pending is None or not self.good:return a
  y=self.pending[self.at]
  if self.logprob(y)>self.logprob(a) or (self.logprob(y)==self.logprob(a) and y<a):return y
  return a
 def addgap(self,c):
  # Keep observed raw gap; full storage/time is charged (no hidden parsing oracle).
  self.gap.append(c)
  if self.pair is None or self.pending is not None:return
  a,b,op=self.pair
  r=self.rules.get((op,bytes(self.gap)))
  if r is None:return
  suf,oid,g,v=r
  q=self.predict_atom(op,bytes(self.gap),suf,oid,v,a,b)
  if q is None:return
  self.pending=q+suf;self.at=0;self.logbase=0.;self.good=True;self.g=g;self.start=self.pos
 def predict_atom(self,op,bd,suf,oid,v,a,b):
  if oid==254:return v.get((a,b))
  if oid==255:return v
  return render(apply(OPS[oid],a,b))
 def finishnum(self):
  b=Fraction(self.num.decode());self.pair=None if self.prev is None else (self.prev,b,self.op);self.prev=b
  self.num=bytearray();self.gap=bytearray();self.phase=0
 def lex(self,c):
  digit=48<=c<=57
  if self.phase==0:
   if digit:self.op=bytes(self.gap);self.num=bytearray([c]);self.phase=1
   else:self.addgap(c)
  elif self.phase==1:
   if digit:self.num.append(c)
   elif c==46:self.phase=2 # pending decimal dot
   else:self.finishnum();self.addgap(c)
  elif self.phase==2:
   if digit:self.num.extend((46,c));self.phase=3
   else:
    self.finishnum();self.addgap(46);self.addgap(c)
  elif self.phase==3:
   if digit:self.num.append(c)
   else:self.finishnum();self.addgap(c)
 def observe(self,c):
  b=self.baseprob(c);p=self.logprob(c)
  self.pos+=1
  if self.pending is not None:
   self.good=self.good and c==self.pending[self.at];self.logbase+=math.log(b);self.at+=1
   if self.at==len(self.pending):
    self.events.append((self.start,self.pos,self.good))
    self.pending=None;self.good=False
  self.h=((self.h<<8)|c)&self.M;self.k=min(self.order,self.k+1)
  self.lex(c)
  return p,math.log(b)
 def finish(self):
  # censored event remains a prefix, same marginal law; no invented EOS
  if self.pending is not None and self.at:
   self.events.append((self.start,self.pos,self.good))
 def feed(self,d):
  self.reset();ll=bg=0.
  for c in d:
   p,q=self.observe(c);ll+=p;bg+=q
  self.finish();return ll,bg,list(self.events)
def load(base,grammar):
 B,order=unpackbase(open(base,'rb').read());o,R=unpackgrammar(open(grammar,'rb').read());assert o==order;return LM(B,o,R)
def replay(filename,basefile,grammarfiles):
 D=docload(filename);B,order=unpackbase(open(basefile,'rb').read());out=[]
 for g in grammarfiles:
  _,R=unpackgrammar(open(g,'rb').read());M=LM(B,order,R);ll=bg=0.;n=h=0
  for d in D:
   p,q,E=M.feed(d);ll+=p;bg+=q;n+=len(E);h+=sum(ok for _,_,ok in E)
  out.append({'file':g,'gain':ll-bg,'base_nll':-bg,'activations':n,'matches':h})
  print(out[-1],flush=True)
 return out
if __name__=='__main__':
 if sys.argv[1]=='pack':
  D=docload(sys.argv[2]);B=basefit(D,4);wire=packbase(B,4);open(sys.argv[3],'wb').write(wire)
  B2,o=unpackbase(wire);assert B==B2 and o==4
  print({'base_bytes':len(wire),'sha256':hashlib.sha256(wire).hexdigest(),'contexts':len(B)})
 else:
  z=replay(sys.argv[2],sys.argv[3],sys.argv[4:]);open('gsm_replay.json','w').write(json.dumps(z,indent=2))