"""Frozen two-recency-slot control, same portable GBG1, GRA1, incumbent VX1 and its second independently-trained VX1. Ignores corpus author or targets."""
import math
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
from pretrain_value_arithmetic_bridge import ValueLM
from pretrain_value_deploy import Memory
class Model:
 def __init__(self,bg,grammar,previous,extra):
  B,o=unpackbase(bg);o1,R=unpackgrammar(grammar);assert o1==o
  self.p=ValueLM(B,o,R);self.ws=[previous,extra];self.reset()
 def reset(self):
  self.ms=[Memory(w) for w in self.ws];self.p.reset();self.cache=None
 def _v(self):
  if self.cache is None:
   b=self.p.vec();y=self.ms[0].vec(b);z=self.ms[1].vec(y);self.cache=(b,y,z)
  return self.cache
 def probabilities(self):return list(self._v()[2])
 def greedy(self):return max(range(256),key=self._v()[2].__getitem__)
 def observe(self,x):
  if self.cache is not None:b,y,_=self.cache
  else:b=self.p.vec();y=self.ms[0].vec(b)
  self.cache=None;q=self.ms[1].observe(x,y);self.ms[0].observe(x,b);self.p.observe(x)
  if self.p.ready:
   for m in self.ms:
    if m.nop:m.ops.append(self.p.ready)
  self.p.events.clear()
  return math.log(q)
 def logp(self,doc):self.reset();return math.fsum(self.observe(x) for x in doc)
