"""Streaming inference: the base and producer see ONLY observed raw bytes. Codec VX1 is optional on top of the declared two frozen dependencies. A producer obeys feed(x)->list[bytes] after incorporating x; must emit only fully observed, verified values. Extra cost/dependencies are not free on standalone deployment."""
from collections import deque
from pretrain_value_selector import parse

def bounds(t):
 if t is None:return 0,0,0
 if not isinstance(t,dict):
  typ,age,_=t;return (0,age+1 if typ==1 else 0,age+1 if typ==2 else 0)
 z=[bounds(v) for v in t.values()];return 1+max(x[0] for x in z),max(x[1] for x in z),max(x[2] for x in z)
from pretrain_value_run_law import Run,DIG
class Memory:
 def __init__(self,wire,producer=None):
  self.tree=parse(wire);self.depth,self.nraw,self.nop=bounds(self.tree);self.producer=producer if self.nop else None;self.run=Run();self.hist=deque(maxlen=self.nraw);self.ops=deque(maxlen=self.nop);self.gap=deque(maxlen=self.depth);self.val=bytearray();self.cap=None
 def source(self):
  if self.cap is None:
   if self.run.inside:self.cap=(b'',0.) # currently inside a numeral; Run holds its entrance values
   else:
    # DP address v1 uses reverse gap and reverse rank. Avoid copying whole histories.
    from pretrain_value_selector import action
    r=action(self.tree,self.gap);self.cap=(b'',0.)
    if r:
     t,i,j=r;hist=self.hist if t==1 else self.ops
     if i<len(hist):self.cap=(hist[-1-i],j/256)
  return self.cap
 def vec(self,B):
  v,a=self.source();return self.run.vec(B,v,a)
 def observe(self,x,B):
  v,a=self.source();was=self.run.inside;p=self.run.observe(x,B,v,a)
  if x in DIG:
   if self.nraw:self.val.append(x)
  else:
   if was:
    if self.nraw:self.hist.append(bytes(self.val));self.val.clear()
    self.gap.clear()
   self.gap.append(x)
  if self.producer:
   for val in self.producer.feed(x):
    if type(val)!=bytes or not val or any(c not in DIG for c in val):raise ValueError('producer must emit digit spelling')
    self.ops.append(val)
  self.cap=None;return p
