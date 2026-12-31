"""JNV1 reference causal all-learned joint expression+execution segment model."""
import math
import numpy as np
from fractions import Fraction as Q
from collections import Counter
from gsm_arithmetic_deploy import Cursor,unpackbase
from invocation_shape2 import abstraction,lookup,copy
from invocation_train import parse
from invocation_pipeline import eligible
from learned_native_fst import Native,LEX,AI
from learned_composition import chains,assoc
from learned_composition_int import IntegerComposition
from mixed_native_lm import probs
from stochastic_native import lq
from native_renewal_deploy import lse
class Model:
 def __init__(self,w):
  r=Cursor(w);assert r.take(4)==b'JNV1';mode,n=r.take(2);self.mode=mode-1;self.order=[];self.k={}
  for _ in range(n):j,g=r.take(2);self.order.append(j);self.k[j]=g+1
  self.B,o=unpackbase(r.field());assert o==4;self.S=[];self.tree=None;self.F=self.G=None
  if 0 in self.k or 2 in self.k:
   self.trigger=r.field();self.bound=r.field()
   for _ in range(r.u()):self.S.append(tuple(r.field()for j in range(r.u())))
   def tree():
    C=Counter()
    for _ in range(r.u()):i=r.u();C[i]=r.u()
    N={}
    for _ in range(r.u()):
     e=tuple(r.u()for _ in range(r.u()));N[e[0]]=(e,tree())
    return C,N
   self.tree=tree()
  if 1 in self.k or 2 in self.k:self.F=Native.load(r.field());self.G=Native.load(r.field());self.side,self.cgate=r.take(2)
  assert r.i==len(w);self.reset()
 def reset(self):self.h=self.n=0;self.raw=bytearray();self.boundary=0.;self.open=[];self.offers={}
 def base(self,y):return probs(self.B,self.h,self.n,y)
 def op(self,w,g):
  if all(x==self.F.op for x in g):
   if len(w)==2:return lambda x:self.F.atom_prefix(*w,x)
   M=IntegerComposition(self.F,assoc(len(w),bool(self.side)),w)
   return lambda x:M.likelihood_auto(x[:-1])[0] if x[-1:]==bytes([self.F.marker]) and all(y in AI for y in x[:-1]) else M.atom_prefix(x)
  return lambda x:self.G.atom_prefix(*w,x)
 def activation(self):
  p=bytes(self.raw);S={}
  if self.tree is not None and p.endswith(self.trigger):
   h=tuple(m.group()for m in LEX.finditer(p))
   if h:
    C=self.tree[0] if self.mode<0 else lookup(self.tree,abstraction(p,self.mode));den=2*sum(C.values())+len(self.S);atoms=[]
    for i,g in enumerate(self.S):atoms.append((copy(h,g,self.bound),g,Q(2*C[i]+1,den)))
    if 0 in self.k:S[0]=(lambda x:sum((v for e,g,v in atoms if e.startswith(x)),Q(0)),Q(255,256),self.bound)
    if 2 in self.k:
     A=[]
     for e,g,v in atoms:
      if not eligible(g,self.F,self.G):continue
      end,w,g0=parse(e,0,self.bound);assert end==len(e) and w is not None
      A.append((e,v,self.op(w,g0)))
     mass=sum((v for e,v,f in A),Q(0))
     if mass:
      def joint(x):
       z=Q(0)
       for e,v,f in A:
        if e.startswith(x):z+=v
        elif x.startswith(e):z+=v*f(x[len(e):])
       return z/mass
      S[2]=(joint,Q(255,256)*mass,bytes([self.F.marker]))
  if 1 in self.k:
   E=[]
   for N in (self.F,self.G):
    q=N.fresh_source(p)
    if q:E.append((lambda x,N=N,q=q:N.atom_prefix(*q,x),Q(N.gate,256),bytes([N.marker])))
   for q,w in reversed(chains(self.F,p)):
    if q==len(p):
     G=(self.F.op,)*(len(w)-1);E.append((self.op(w,G),Q(self.cgate,256),bytes([self.F.marker])));break
   if len(E)>1:raise ValueError('execution source precedence not unique under current contract')
   if E:S[1]=E[0]
  self.offers=S
 def start(self):
  v=self.boundary;O=self.open.copy()
  for j in self.order:
   if j not in self.offers:continue
   f,g,d=self.offers[j];z=float(g*self.k[j]/256)
   if not z:continue
   O.append((j,v+math.log(z),f,d,b'',0.));v+=math.log1p(-z)
  return v,O
 def step(self,f,d,p,l,y):
  x=p+bytes([y]);q=f(x);u=lq(q)
  if u==-math.inf:return -math.inf,False,x,u
  return u-l,x.endswith(d),x,u
 def logp(self,y):
  b,O=self.start();Z=[b+math.log(self.base(y))]
  for j,w,f,d,p,l in O:
   v,a,x,u=self.step(f,d,p,l,y);Z.append(w+v)
  return lse(Z)
 def observe(self,y):
  b,O=self.start();Z=[b+math.log(self.base(y))];A=[]
  for j,w,f,d,p,l in O:
   v,a,x,u=self.step(f,d,p,l,y)
   if v==-math.inf:continue
   if a:Z.append(w+v)
   else:A.append((j,w+v,f,d,x,u))
  b=lse(Z);z=lse([b]+[w for j,w,f,d,x,u in A]);self.boundary=b-z;self.open=[(j,w-z,f,d,x,u)for j,w,f,d,x,u in A]
  self.raw.append(y);self.h=((self.h<<8)|y)&((1<<32)-1);self.n=min(4,self.n+1);self.activation();return z
 def vec(self):return np.array([math.exp(self.logp(y))for y in range(256)])
 def feed(self,d):self.reset();return math.fsum(self.observe(y)for y in d)
