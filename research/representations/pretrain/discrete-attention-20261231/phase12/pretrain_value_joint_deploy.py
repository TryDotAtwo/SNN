"""Portable composed raw-byte forward model, loads the same three immutable wires used for fitting; no corpus/results/marker labels used. No hidden oracle. Reference decoder emits its own 256-way distribution and updates exactly once after selection or a received raw byte. Cost of the base model and its frontier are part of the model."""
import math
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
from pretrain_value_arithmetic_bridge import ValueLM
from pretrain_value_deploy import Memory
class Model:
 def __init__(self,background,grammar,head):
  self.b,self.order=unpackbase(background);o,self.rules=unpackgrammar(grammar)
  if o!=self.order:raise ValueError('base/grammar order')
  self.head=head;self.p=ValueLM(self.b,self.order,self.rules);self.reset()
 def reset(self):
  self.p.reset();self.m=Memory(self.head);self.cached=None
 def probabilities(self):
  if self.cached is None:
   b=self.p.vec();self.cached=(b,self.m.vec(b))
  return list(self.cached[1])
 def greedy(self):
  z=self.probabilities();return max(range(256),key=z.__getitem__)
 def observe(self,x):
  if not isinstance(x,int) or not 0<=x<=255:raise ValueError('byte')
  b=self.p.vec() if self.cached is None else self.cached[0];self.cached=None
  q=self.m.observe(x,b);self.p.observe(x)
  if self.p.ready is not None and self.m.nop:self.m.ops.append(self.p.ready)
  return math.log(q)
 def logp(self,raw):self.reset();return math.fsum(self.observe(x) for x in raw)
