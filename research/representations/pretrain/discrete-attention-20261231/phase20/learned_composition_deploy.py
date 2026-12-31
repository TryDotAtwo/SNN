"""Portable learned chain provider, exact stochastic or deterministic modal law.
Input-derived published resource eligibility is part of trained model semantics.
"""
from learned_composition import Native,Composition,assoc,chains,AI
from learned_composition_fit import modal
from gsm_arithmetic_deploy import Cursor
from fractions import Fraction as Q
class Chain:
 def __init__(self,w):
  r=Cursor(w);assert r.take(4)==b'CMP1';self.F=Native.load(r.field());self.arm=r.field().decode();self.gate=r.take(1)[0]
  self.threshold=r.u() if self.arm.startswith('stoch') else None
  assert r.i==len(w);assert self.arm in ('last_pair','modal0','modal1','stoch0','stoch1')
 def source(self,prefix):
  for p,w in reversed(chains(self.F,prefix)):
   if p==len(prefix):return w
  return None
 def eligible(self,w):
  return self.threshold is not None and (len(self.F.cells)+1)**(len(w)-1)*len(self.F.q)**(len(w)-1)*max(map(len,w))<=self.threshold
 def make(self,w):
  if self.arm.startswith('stoch') and self.eligible(w):
   C=Composition(self.F,assoc(len(w),self.arm.endswith('1')),w)
   return C.atom_prefix
  if self.arm.startswith('modal'):
   a=modal(self.F,w,self.arm.endswith('1'))
   if a is not None:return lambda r:Q(a.startswith(r))
   # General cyclic modal fallback to the proper original learned last pair.
  return lambda r:self.F.atom_prefix(w[-2],w[-1],r)
class FullChain:
 """CMP2 same exact semantic law; complete output selects two exact contractions.
 Uncensored arbitrary raw prefix uses rational product+resolvent reference.
 """
 def __init__(self,w):
  r=Cursor(w);assert r.take(4)==b'CMP2';self.F=Native.load(r.field());side,self.gate=r.take(2);assert side in (0,1) and r.i==len(w);self.right=bool(side)
 def source(self,prefix):
  for p,w in reversed(chains(self.F,prefix)):
   if p==len(prefix):return w
  return None
 def make(self,w):
  from learned_composition_int import IntegerComposition
  C=IntegerComposition(self.F,assoc(len(w),self.right),w)
  def p(r):
   if r and r[-1]==self.F.marker and all(y in AI for y in r[:-1]):
    return C.likelihood_auto(r[:-1])[0]
   return C.atom_prefix(r)
  return p
