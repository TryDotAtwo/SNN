"""Positive adaptive raw byte baseline: order-4 Witten–Bell plus true unbounded longest
previous raw suffix donor via online suffix automaton, including a KT miss conditional and a
Bayesian two-model weight. Reset both experts at each document; no source grammar/segmentation.
"""
import math
from collections import defaultdict
class Suffix:
 def __init__(self):self.n=[{}];self.L=[0];self.k=[-1];self.e=[-1];self.last=0;self.raw=bytearray()
 def offer(self):
  q=self.k[self.last]
  if q<=0:return None,0
  return self.raw[self.e[q]+1],self.L[q]
 def add(self,c):
  n,L,k,e=self.n,self.L,self.k,self.e;t=len(self.raw);self.raw.append(c)
  v=len(k);n.append({});L.append(L[self.last]+1);k.append(0);e.append(t);p=self.last
  while p>=0 and c not in n[p]:n[p][c]=v;p=k[p]
  if p>=0:
   q=n[p][c]
   if L[p]+1==L[q]:k[v]=q
   else:
    a=len(k);n.append(n[q].copy());L.append(L[p]+1);k.append(k[q]);e.append(e[q])
    while p>=0 and n[p].get(c)==q:n[p][c]=a;p=k[p]
    k[q]=k[v]=a
  self.last=v
class Base:
 def __init__(self,order=4):
  self.order=order;self.ctx=[{} for i in range(order+1)];self.past=b'';self.sam=Suffix();self.count={};self.odds=0.
 def core(self):
  _,K=self.sam.offer();C=self.count.get(K.bit_length(),[0,0]);t=(1/(1+math.exp(-self.odds))) if self.odds>=0 else math.exp(self.odds)/(1+math.exp(self.odds))
  return (C[0]+.5)/(C[1]+1),t
 def prep(self):
  b,k=self.sam.offer();r,t=self.core()
  rows=[]
  for j,T in enumerate(self.ctx):
   if j>len(self.past):break
   z=T.get(self.past[-j:] if j else b'')
   if z:rows.append(z)
  def wb(c):
   p=1./256
   for m,n in rows:p=(m.get(c,0)+len(m)*p)/(n+len(m))
   return p
  d=wb(b) if b is not None else None
  def law(c):
   p=wb(c);q=p if b is None else (r if c==b else (1-r)*p/(1-d))
   return p,q,(1-t)*p+t*q
  return b,k,law
 def vec(self):
  b,k,law=self.prep();return [law(c)[2] for c in range(256)]
 def step(self,c):
  b,k,law=self.prep();p,q,out=law(c);self.odds+=math.log(q/p)
  if b is not None:
   C=self.count.setdefault(k.bit_length(),[0,0]);C[0]+=int(b==c);C[1]+=1
  for j,T in enumerate(self.ctx):
   if j>len(self.past):break
   h=self.past[-j:] if j else b'';z=T.get(h)
   if z is None:z=T[h]=[{},0]
   m=z[0];m[c]=m.get(c,0)+1;z[1]+=1
  self.past=(self.past+bytes([c]))[-self.order:];self.sam.add(c)
  return out,p,q,b,k
def profile(docs):
 import numpy as np
 P=[];st=[]
 for d in docs:
  m=Base();v=np.empty(len(d));wb=lz=0.;hits=0;maxk=0
  for i,c in enumerate(d):
   z,p,q,b,k=m.step(c);v[i]=z;wb-=math.log(p);lz-=math.log(q);hits+=b==c;maxk=max(maxk,k)
  P.append(v);st.append(dict(bytes=len(d),wb_nats=wb,lz_nats=lz,common_nats=-float(np.log(v).sum()),max_match=maxk,hits=hits,sam_states=len(m.sam.k)))
 return P,st
def verify():
 import random
 g=random.Random(13);n=0
 for d in (bytes(g.randrange(k) for _ in range(45)) for k in range(1,7)):
  m=Base();a=b''
  for c in d:
   p,k=m.sam.offer();direct=max((j for j in range(1,len(a)) if a[-j:] in a[:-1]),default=0);assert k==direct and (not k or a[-k:]+bytes([p]) in a);v=m.vec();assert abs(math.fsum(v)-1)<1e-10;r=m.step(c);assert abs(v[c]-r[0])<1e-12;n+=1;a+=bytes([c])
 return n
