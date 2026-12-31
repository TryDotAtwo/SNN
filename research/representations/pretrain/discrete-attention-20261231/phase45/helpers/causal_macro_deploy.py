"""Exact portable streaming CMG1 macro observer, no natural corpus access.
Physical PPM record-cap semantics preserved; Python dictionary/reference
allocation not a packed arena throughput claim."""
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import lcm
from causal_macro_natural import ppmcp,unpack,pack
from raw_macro_core import DEFAULT,deps
import random

class PPM:
 def __init__(self,cp):
  self.order,self.slots=ppmcp(cp)
  if self.slots<=2:raise ValueError("arena slots")
  self.reset()
 def reset(self):self.rows={b"":{}};self.used=2;self.dropped=0;self.raw=bytearray()
 def keys(self):
  out=[b""]
  for d in range(1,min(self.order,len(self.raw))+1):
   k=bytes(self.raw[-d:])
   if k not in self.rows:break
   out.append(k)
  return out
 def law(self):
  un=set(range(256));B=[F(0)]*256;R=F(1)
  for key in reversed(self.keys()):
   C=self.rows[key];S=[(y,c)for y,c in C.items()if y in un];d=len(S)
   if not d:continue
   n=sum(c for y,c in S);den=n+(d if d<len(un)else 0)
   for y,c in S:B[y]=R*F(c,den);un.remove(y)
   if un:R*=F(d,den)
   else:break
  if un:
   z=R/len(un)
   for y in un:B[y]=z
  if min(B)<=0 or sum(B)!=1:raise AssertionError("PPM proper")
  return tuple(B)
 def scalar(self,y):
  seen=set();p=F(1)
  for k in reversed(self.keys()):
   C=self.rows[k];S=[(z,c)for z,c in C.items()if z not in seen];d=len(S)
   if not d:continue
   n=sum(c for z,c in S);den=n+(d if d<256-len(seen)else 0)
   if y in C and y not in seen:return p*F(C[y],den)
   p*=F(d,den);seen.update(z for z,c in S)
  if y in seen or len(seen)==256:raise AssertionError("escape")
  return p/(256-len(seen))
 def update(self,k,y):
  C=self.rows[k]
  if y in C:C[y]+=1
  elif self.used<self.slots:C[y]=1;self.used+=1
  else:self.dropped+=1
 def observe(self,y):
  self.update(b"",y)
  for d in range(1,min(self.order,len(self.raw))+1):
   k=bytes(self.raw[-d:])
   if k not in self.rows:
    if self.used+2>self.slots:self.dropped+=1;break
    self.rows[k]={};self.used+=2
   self.update(k,y)
  self.raw.append(y)
  if self.used>self.slots:raise AssertionError("arena")

N=("boundary",)
class Decoder:
 def __init__(self,cp,*,state_cap=None):
  cp=bytes(cp);self.base=PPM(cp[:9]);self.state_cap=state_cap;self.cp=cp
  self.ops=();self.M=1;self.suffix=b"";self.g=F(0);self.after=[];self.first=[]
  if len(cp)>9:
   self.ops,self.M,self.suffix,g=unpack(cp[9:]);self.g=F(g,256)
   seen=set()
   for o in self.ops:
    first=o[0]=="ref"and o[1]not in seen;self.first.append(first)
    if first:seen.add(o[1])
   live=set()
   for o,first in zip(reversed(self.ops),reversed(self.first)):
    self.after.append(frozenset(live))
    if first:live.discard(o[1])
    else:live.update(deps(o))
   self.after.reverse()
  self.reset()
 def reset(self):
  self.base.reset();self.W={N:F(1)};self.pending=None;self.A=None;self.log=Counter()
 def add(self,X,k,w):
  if w:X[k]+=w
  if self.state_cap is not None and len(X)>self.state_cap:raise MemoryError("exact pending state cap")
 def B(self,b,live):return tuple(sorted((i,x)for i,x in b.items()if i in live))
 def ready(self,X,i,bind,w):
  """At instruction boundary choose length now; no unseen spelling draw.
  All structural choices normalize before emission."""
  if i==len(self.ops):self.add(X,N,w);return
  o=self.ops[i];b=dict(bind)
  if self.first[i]:
   for l in range(1,self.M+1):self.add(X,("random",i,l,b"",bind),w/self.M)
  else:
   z=b[o[1]]if o[0]=="ref"else bytes(DEFAULT[o[1]][1](*(b[a]for a in o[2])))
   if not z:raise ValueError("nonempty op")
   self.add(X,("certain",i,z,bind),w)
 def prepare(self):
  if self.pending is not None:return self.pending
  P=defaultdict(F);g=self.g if not self.suffix or self.base.raw.endswith(self.suffix)else F(0)
  for s,w in self.W.items():
   if s==N:
    self.add(P,N,w*(1-g))
    if g:self.ready(P,0,(),w*g)
   else:self.add(P,s,w)
  if sum(P.values())!=1:raise AssertionError("latent posterior mass")
  self.pending=dict(P);self.log["peak_pending"]=max(self.log["peak_pending"],len(P));return self.pending
 def affine(self):
  if self.A is not None:return self.A
  a=F(0);d=defaultdict(F)
  for s,w in self.prepare().items():
   if s[0]=="certain":d[s[2][0]]+=w
   else:a+=w
  if a+sum(d.values())!=1:raise AssertionError("readout")
  self.A=(a,dict(d));return self.A
 def prob(self,y):
  a,d=self.affine();return a*self.base.scalar(y)+d.get(y,0)
 def vec(self):
  a,d=self.affine();B=self.base.law()
  v=tuple(a*p+d.get(y,0)for y,p in enumerate(B))
  if sum(v)!=1:raise AssertionError("law")
  return v
 def greedy(self):
  a,d=self.affine();B=self.base.law();S=set(d)
  if len(S)<256:S.add(max((y for y in range(256)if y not in S),key=lambda y:(B[y],-y)))
  return max(S,key=lambda y:(a*B[y]+d.get(y,0),-y))
 def observe(self,y):
  if not 0<=y<256:raise ValueError("byte")
  p=self.base.scalar(y);Q=defaultdict(F);one=bytes([y])
  for s,w in self.prepare().items():
   if s==N:self.add(Q,N,w*p);continue
   if s[0]=="random":
    _,i,l,z,bind=s;v=self.ops[i][1];keep=v in self.after[i]
    z=z+one if keep else b""
    if l>1:self.add(Q,("random",i,l-1,z,bind),w*p)
    else:
     b=dict(bind)
     if keep:b[v]=z
     self.ready(Q,i+1,self.B(b,self.after[i]),w*p)
   else:
    _,i,z,bind=s
    if z[0]!=y:continue
    if len(z)>1:self.add(Q,("certain",i,z[1:],bind),w)
    else:self.ready(Q,i+1,self.B(dict(bind),self.after[i]),w)
  total=sum(Q.values())
  if total<=0 or total!=self.prob(y):raise AssertionError("observer")
  # Only now commit observed raw byte; resource refusals before mutation.
  self.base.observe(y);self.W={s:w/total for s,w in Q.items()};self.pending=None;self.A=None
  self.log["peak_posterior"]=max(self.log["peak_posterior"],len(Q));self.log["commits"]+=1
  return total
 def sample(self,rng):
  v=self.vec();D=lcm(*(x.denominator for x in v));a=rng.randrange(D)
  for y,p in enumerate(v):
   a-=p.numerator*(D//p.denominator)
   if a<0:self.observe(y);return y
  raise AssertionError("sample")
