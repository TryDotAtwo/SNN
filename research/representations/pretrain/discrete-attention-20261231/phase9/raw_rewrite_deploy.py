"""Normalized raw line transduction decoder; all state from observed bytes only."""
import math,sys,base64,json,hashlib,gzip
from raw_rewrite import bgtrain,logs
def readv(b,i):
 z=0;s=0
 while True:
  x=b[i];i+=1;z|=(x&127)<<s
  if not x&128:return z,i
  s+=7
def field(b,i):
 n,i=readv(b,i);return b[i:i+n],i+n
def unpack(b):
 assert b[:4]==b'RT1\n';n,i=readv(b,4);rules=[]
 for _ in range(n):
  tag,g=b[i],b[i+1];i+=2
  assert tag in (0,1) and 1<=g<=3
  p,i=field(b,i);s,i=field(b,i)
  if tag:
   m,i=readv(b,i);parts=[]
   for j in range(m):z,i=field(b,i);parts.append(z)
   assert m>=2;rules.append((tag,g,p,s,tuple(parts)))
  else:rules.append((tag,g,p,s,()))
 assert i==len(b);return rules
def proposal(rules,x):
 for tag,g,p,s,parts in rules:
  if tag:
   if len(x)>len(p)+len(s) and x.startswith(p) and x.endswith(s):
    z=x[len(p):len(x)-len(s) if s else len(x)];return g, z.join(parts)+b'\n'
  elif x==p:return g,s+b'\n'
 return 0,None
def lad(a,b):
 if a==-math.inf:return b
 if b==-math.inf:return a
 return max(a,b)+math.log1p(math.exp(-abs(a-b)))
def bgp(B,h,y,order):
 n,z,c=B[()];p=(c[y]+.5)/(n+128)
 for k in range(1,order+1):
  if q:=B.get(tuple(h[-k:])):
   n,z,c=q;p=(c[y]+z*p)/(n+z)
 return p
def train_bg(ds,order):
 from collections import defaultdict,Counter
 C=defaultdict(Counter)
 for d in ds:
  h=[256]*order
  for y in d:
   for k in range(order+1):C[tuple(h[-k:]) if k else ()][y]+=1
   h=(h+[y])[-order:]
 return {k:(sum(c.values()),len(c),c) for k,c in C.items()}
class Decoder:
 def __init__(self,B,rules,order=2):
  self.B=B;self.rules=rules;self.order=order;self.hist=[256]*order;self.line=bytearray();self.reset()
 def reset(self):self.target=None;self.pos=0;self.lc=-math.inf;self.lb=0.
 def logp(self,y):
  p=self.lb+math.log(bgp(self.B,self.hist,y,self.order))
  return lad(p,self.lc) if self.target is not None and y==self.target[self.pos] else p
 def dist(self):return [math.exp(self.logp(y)) for y in range(256)]
 def greedy(self):
  # Exact best byte must be the BG mode or the sole boosted copy byte.
  a=max(range(256),key=lambda y:(bgp(self.B,self.hist,y,self.order),-y))
  b=self.target[self.pos] if self.target is not None else a
  return min(a,b) if self.logp(a)==self.logp(b) else a if self.logp(a)>self.logp(b) else b
 def observe(self,y):
  lp=self.logp(y)
  if self.target is not None and y==self.target[self.pos]:
   self.lc-=lp;self.lb+=math.log(bgp(self.B,self.hist,y,self.order))-lp;self.pos+=1
   if self.pos==len(self.target):self.reset()
  else:self.reset()
  self.hist=(self.hist+[y])[-self.order:]
  if y==10:
   g,x=proposal(self.rules,bytes(self.line));self.line.clear()
   if g:self.target=x;self.pos=0;self.lc=math.log(g/4);self.lb=math.log1p(-g/4)
  else:self.line.append(y)
  return lp
def replay(B,rules,ds,order):
 s=0.;n=0;act=0
 for d in ds:
  dec=Decoder(B,rules,order)
  for y in d:
   act+=dec.target is not None;s+=dec.observe(y);n+=1
 return dict(loglik=s,bpb=-s/(n*math.log(2)),bytes=n,active_copy_prefixes=act)

