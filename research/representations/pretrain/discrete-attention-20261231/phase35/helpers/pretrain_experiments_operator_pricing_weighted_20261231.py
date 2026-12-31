"""Universe-valid normalized input-dependent prior decision-pricing extension.
Candidate factors exact and bounded for every admitted operator, no lexical
normalizer omission. Actual integer likelihood/strict ties remain external.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from operator_master import Master,Program,Anchor,make_anchor
from operator_price import *
from decision import factor_sign
@dataclass
class WeightedProgram:
 name:object
 fee:F
 mass:object
 prior:object # exact positive input-only factor
class WeightedMaster(Master):
 def __init__(self,D,objectives,margins,weight_bounds,anchors=(),private_cap=None,base=None,conflicts=(),cmp=factor_sign):
  super().__init__(D,objectives,margins,anchors,private_cap,base,conflicts,cmp)
  self.W={x:tuple(map(F,a))for x,a in weight_bounds.items()};assert all(0<l<=u for l,u in self.W.values())
  rhs=list(self.rhs);zcols=[list(t)for t in self.zcols];self.chord={}
  for k,r in enumerate(self.rows):
   if r[0]=='margin':
    _,i,x,a,b=r;L,U=self.W[x];M=F(D)*U;rhs[k]=M;zcols[i][k]=M
   elif r[0]=='anchor':
    A=r[1];ch=[];off=F(0)
    for x,y,a,b,c in A.entries:
     l,u=self.W[x];L=D*l;U=D*u;m=-D*u;M=D*u*(1/a-1)
     assert m<0<=M and 0<L<=U
     h=lambda z:max(z/L,z/U)
     s=(h(M)-h(m))/(M-m);q=h(m)-s*m;assert s>0 and q>=0
     ch.append((x,y,a,c,s,q));off+=c*q
    self.chord[k]=tuple(ch);rhs[k]=off-A.epsilon
  self.rhs=tuple(rhs);self.zcols=tuple(tuple(t)for t in zcols)
 def column(self,p):
  C=[];masscache={};priorcache={};fee=F(p.fee);assert fee>=0
  def prior(x):
   if x not in priorcache:
    w=F(p.prior(x));l,u=self.W[x];assert l<=w<=u;priorcache[x]=w
   return priorcache[x]
  def mass(x,e):
   key=(x,e)
   if key not in masscache:
    v=p.mass(x,e)
    if isinstance(v,(tuple,list)):
     l,h=map(F,v);assert l==h;v=l
    v=F(v);assert 0<=v<=1;masscache[key]=v
   return masscache[key]
  for k,r in enumerate(self.rows):
   typ=r[0]
   if typ=='margin':
    _,i,x,e,f=r;C.append(prior(x)*(mass(x,f)-mass(x,e)))
   elif typ=='anchor':
    C.append(-sum(c*s*prior(x)*(mass(x,Event('stop',y))/a-1)for x,y,a,c,s,q in self.chord[k]))
   elif typ=='code':C.append(fee/self.D)
   elif typ=='base':C.append(F(-int(r[1]==p.name)))
   else:C.append(F(0))
  return tuple(C)
 def reward(self,d):
  assert d.D==self.D and d.rhs==self.rhs and d.zcols==self.zcols and d.objectives==self.obj and d.z_valid()
  R=defaultdict(F)
  for k,r in enumerate(self.rows):
   w=d.lam[k]
   if r[0]=='margin':
    _,i,x,e,f=r;R[x,e]+=w;R[x,f]-=w
   elif r[0]=='anchor':
    for x,y,a,c,s,q in self.chord[k]:
     R[x,Event('stop',y)]+=w*c*s/a;R[x,Event('prefix',b'')]-=w*c*s
  eta=d.lam[self.price_row]if self.price_row is not None else F(0)
  return {k:v for k,v in R.items()if v},eta
 def weighted_reward(self,d,p):
  R,eta=self.reward(d);out={};W={}
  for (x,e),v in R.items():
   if x not in W:
    w=F(p.prior(x));l,u=self.W[x];assert l<=w<=u;W[x]=w
   out[x,e]=W[x]*v
  return out,eta
 def price(self,d,p):
  assert self.base is None or p.name!=self.base[0]
  R,eta=self.weighted_reward(d,p)
  return evaluate_reward(R,p.mass,p.fee,eta,self.D,d.nu)
 def universe_reward(self,d,alphabet=tuple(range(256))):
  R,eta=self.reward(d);G=defaultdict(dict)
  for (x,e),v in R.items():G[x][e]=v
  lo=hi=F(0);proof={}
  for x,V in G.items():
   l,u=self.W[x];a,y,n=event_extreme(V,alphabet,False);b,z,m=event_extreme(V,alphabet,True);assert n==m
   L=min(l*a,u*a);U=max(l*b,u*b);lo+=L;hi+=U;proof[x]=(L,U,y,z)
  return lo,hi,proof
 def universe_upper(self,d,known_cols,missing_min_fee=0,missing_mass_cap=None,alphabet=tuple(range(256))):
  _,u,_=self.universe_reward(d,alphabet);return self.restrict_upper(d,known_cols,u,missing_min_fee,missing_mass_cap)

