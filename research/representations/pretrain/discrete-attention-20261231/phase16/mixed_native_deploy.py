"""Independent bytewise proper decoder for MNL1 common horizon and mixture.
All sources consume actual raw bytes; no domain label or future delimiter.
"""
import math,numpy as np
from gsm_arithmetic_deploy import Cursor,unpackbase
from mixed_native_lm import ArOffer,probs
from pretrain_record_objects_offer import Offer
def unpack(w):
 r=Cursor(w);assert r.take(4)==b'MNL1';n,flag,order=r.take(3);a=r.take(1)[0]+1 if flag&1 else 0;b=r.take(1)[0]+1 if flag&2 else 0
 M=[]
 for _ in range(n):
  B,k=unpackbase(r.field());assert k==4;M.append(B)
 A=ArOffer(r.field(),r.field()) if a else None;O=Offer(r.field()) if b else None
 assert r.i==len(w);return M,a,b,order,A,O
def logsum(z):
 if not z:return -math.inf
 m=max(z)
 if m==-math.inf:return m
 return m+math.log(math.fsum(math.exp(x-m) for x in z))
class Model:
 def __init__(self,wire):
  self.sys,self.a,self.b,self.order,self.Ar,self.Ob=unpack(wire);self.reset()
 def reset(self):
  self.h=self.k=0;self.lw=[0.]*len(self.sys);self.branch=None;self.at=0;self.H=0
  if self.Ar:self.Ar.reset()
  if self.Ob:self.Ob.reset()
  self.activate(None,self.Ob.offer() if self.Ob else None)
 def base_prob(self,y):
  z=logsum(self.lw);return math.fsum(math.exp(w-z)*probs(B,self.h,self.k,y) for w,B in zip(self.lw,self.sys))
 def update_base(self,y):
  q=[w+math.log(probs(B,self.h,self.k,y)) for w,B in zip(self.lw,self.sys)];m=max(q);self.lw=[w-m for w in q]
  self.h=((self.h<<8)|y)&((1<<32)-1);self.k=min(4,self.k+1)
 def activate(self,a,b):
  E=[]
  if a is not None and self.a:
   w,g=a;E.append(('arith',w,(),g*self.a/256))
  if b is not None and self.b and b[0] is not None and b[1]:
   w,j,S=b;E.append(('object',w,S,(j/256)*self.b/256))
  if not E:self.branch=None;return
  if self.order==1:E.reverse()
  W=[];rem=1.
  for kind,w,S,g in E:
   W.append([kind,w,S,math.log(rem*g),0.]);rem*=1-g
  W.append(['base',b'',(),math.log(rem),0.]);self.branch=W
  self.H=max(len(w)+(kind=='object') for kind,w,S,lp,lr in self.branch);self.at=0
 def ratio(self,B,y,p):
  kind,w,S,lp,lr=B
  if lr==-math.inf:return -math.inf
  if kind=='base':return 0.
  if self.at<len(w):return -math.log(p) if y==w[self.at] else -math.inf
  if kind=='object' and self.at==len(w):
   return -math.log(math.fsum(self.base_prob(z) for z in S)) if y in S else -math.inf
  return 0.
 def logprob(self,y):
  p=self.base_prob(y)
  if self.branch is None:return math.log(p)
  z=logsum([b[3]+b[4] for b in self.branch])
  u=logsum([b[3]+b[4]+self.ratio(b,y,p) for b in self.branch])
  return math.log(p)+u-z
 def observe(self,y):
  p=self.base_prob(y);l=self.logprob(y)
  if self.branch is not None:
   for b in self.branch:b[4]+=self.ratio(b,y,p)
   self.at+=1
   if self.at==self.H:self.branch=None
  self.update_base(y)
  a=self.Ar.step(y) if self.Ar else None
  if self.Ob:
   self.Ob.observe(y);b=self.Ob.offer() if y in self.Ob.delimiters else None
  else:b=None
  if self.branch is None:self.activate(a,b)
  return l
 def probabilities(self):return [math.exp(self.logprob(y)) for y in range(256)]
 def greedy(self):return max(range(256),key=self.logprob)
 def feed(self,d):
  self.reset();return math.fsum(self.observe(y) for y in d)
