"""Exact oracle mass capacity and fixed-component likelihood birth screening."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from decision import factor_sign,addfactor
EOS=256
@dataclass(frozen=True)
class Threshold:
 value:F
 strict:bool=False
 def permits(self,a):return a>self.value if self.strict else a>=self.value
def threshold(margins):
 # (joint probability difference, strict tie needed)
 z=Threshold(F(0))
 for v,w in margins:
  m=F(v);assert -1<=m<=1
  if m>0:continue
  a=Threshold(-m/(1-m),bool(w))
  if a.value>z.value:z=a
  elif a.value==z.value:z=Threshold(z.value,z.strict or a.strict)
 return z
def map_margins(P,y,tie=lambda z:z):
 return [(F(P.get(y,0))-F(v),tie(z)<tie(y)) for z,v in P.items()if z!=y and v]
def greedy_margins(P,y,alphabet,tie=lambda z:z):
 R=[]
 for i in range(len(y)+1):
  h=y[:i];c=y[i]if i<len(y)else EOS;A=P.children(h)
  assert sum(A.values())==P.prefix(h)
  R.extend((F(A.get(c,0))-F(A.get(z,0)),tie(z)<tie(c))for z in alphabet if z!=c)
 return R
def count_bound(thresholds,mass):
 assert len(thresholds)==len(mass)
 return sum(t.permits(F(a))for t,a in zip(thresholds,mass))
def replacement_possible(fixed_margins,a):
 a=F(a);assert 0<=a<=1
 return all(m+a>0 if strict else m+a>=0 for m,strict in fixed_margins)
def birth_screen(p,q,weights,allowed,cmp=factor_sign):
 p=tuple(map(F,p));q=tuple(map(F,q));weights=tuple(weights);A=sorted(set(map(F,allowed)))
 assert len(p)==len(q)==len(weights)and all(0<x<=1 for x in p)and all(0<=x<=1 for x in q)and all(isinstance(w,int)and w>0 for w in weights)
 assert A and A[0]>=0 and A[-1]<=1
 d=tuple(y/x-1 for x,y in zip(p,q));g=sum(w*x for w,x in zip(weights,d));pos=[x for x in A if x>0];zeros=[x for x in A if x==0]
 if not any(d):return dict(feasible=A,derivative=g,reason='identical target vector',exact_checks=0)
 if g<=0:return dict(feasible=zeros,derivative=g,reason='strict concavity/derivative',exact_checks=0)
 calls=0
 def sign(a):
  nonlocal calls
  calls+=1;C=Counter()
  for v,w in zip(d,weights):
   r=1+a*v
   if not r:return -1
   addfactor(C,r.numerator,r.denominator,w)
  return cmp(C)
 if not pos:return dict(feasible=zeros,derivative=g,reason='no legal birth',exact_checks=0)
 if sign(pos[0])<0:return dict(feasible=zeros,derivative=g,reason='first legal mass degrades',exact_checks=calls)
 if len(pos)==1:return dict(feasible=zeros+pos,derivative=g,reason='one legal mass',exact_checks=calls)
 if sign(pos[-1])>=0:return dict(feasible=zeros+pos,derivative=g,reason='all legal mass',exact_checks=calls)
 l=0;u=len(pos)-1
 while u-l>1:
  m=(u+l)//2
  if sign(pos[m])>=0:l=m
  else:u=m
 return dict(feasible=zeros+pos[:l+1],derivative=g,reason='exact feasible prefix',exact_checks=calls)

