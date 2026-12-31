"""Actual single additive directional rectangle with common positive reserve."""
from dataclasses import dataclass
from phase79_context_attention_model import ContextAttention,parse_base
from phase83_split_model import maskwire,maskread
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
@dataclass(frozen=True)
class Rectangle:
 base:bytes
 old_ticket:int
 query:tuple
 donor:tuple
 ticket:int
 def wire(self):
  parse_base(self.base)
  assert 0<self.old_ticket<1<<64 and 0<self.ticket<1<<64
  assert self.query==tuple(sorted(set(self.query))) and self.donor==tuple(sorted(set(self.donor)))
  if not self.query or not self.donor:return ContextAttention(self.base,1,self.old_ticket).wire()
  return b'RKT1'+field(self.base)+put(self.old_ticket)+put(self.ticket)+maskwire(self.query)+maskwire(self.donor)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'RKT1';b,p=readfield(z,4);u,p=get(z,p);v,p=get(z,p);q,p=maskread(z,p);k,p=maskread(z,p);x=cls(b,u,q,k,v);assert p==len(z)and x.wire()==z;return x
