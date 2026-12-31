"""Portable barrier policy derived from frozen learned causal model."""
from phase74_context_router import *
from dataclasses import dataclass
@dataclass(frozen=True)
class BarrierModel:
 M:ContextRoute
 policy:int #1 any model marker hit,2 actual native availability
 @property
 def base(self):return self.M.base
 @property
 def gate(self):return self.M.gate
 @property
 def frame(self):return self.M.frame
 def weights(self,A,C):return self.M.weights(A,C)
 def wire(self):
  assert self.policy in (1,2);return b'BRS1'+field(self.M.wire())+bytes([self.policy])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'BRS1';w,p=readfield(z,4);assert p+1==len(z);Q=cls(ContextRoute.read(w),z[p]);assert Q.wire()==z;return Q
 def with_gate(self,a,b):
  F0=Frame(self.M.base,self.M.frame.modules,self.M.frame.rules,(a,b));return BarrierModel(ContextRoute(F0,self.M.splits,self.M.constants),self.policy)
 def hit(self,raw,law):return any(raw.endswith(r.marker)for r in self.frame.decoded_rules)if self.policy==1 else bool(law)
