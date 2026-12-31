"""Exact physical low-bit causal query/key donor kernel checkpoint."""
from dataclasses import dataclass
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from semantic_online_generation import parse_base
@dataclass(frozen=True)
class ContextAttention:
 base:bytes
 depth:int
 ticket:int
 def wire(self):
  parse_base(self.base);assert 0<self.depth<1<<64 and 0<self.ticket<1<<64
  return b'KAT1'+field(self.base)+put(self.depth)+put(self.ticket)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'KAT1';b,p=readfield(z,4);d,p=get(z,p);u,p=get(z,p);q=cls(b,d,u);assert p==len(z)and q.wire()==z;return q
