"""Exact sparse directional start-key map. Defaults to the equality checkpoint."""
from dataclasses import dataclass
from phase79_context_attention_model import ContextAttention
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
@dataclass(frozen=True)
class Directional:
 base:bytes
 mapping:tuple
 def wire(self):
  q=ContextAttention.read(self.base)
  if q.depth!=1:raise ValueError("this explicit byte-key table needs byte states")
  rows=tuple(self.mapping);assert rows==tuple(sorted(rows)) and len(dict(rows))==len(rows)
  assert all(0<=a<256 and 0<=b<=256 and a!=b for a,b in rows)
  return b'DAK1'+field(self.base)+put(len(rows))+b''.join(bytes([a])+put(b) for a,b in rows)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'DAK1';b,p=readfield(z,4);n,p=get(z,p);rows=[]
  for _ in range(n):
   a=z[p];v,p=get(z,p+1);rows.append((a,v))
  x=cls(b,tuple(rows));assert p==len(z) and x.wire()==z;return x
 def keys(self,raw):
  # NIL unavailable at BOS, query NIL possible; donor labels use original byte.
  import numpy as np
  NIL=np.uint32(0xffffffff);w=np.frombuffer(raw,dtype=np.uint8)
  donor=np.empty(len(w),np.uint32);donor[0]=NIL;donor[1:]=w[:-1]
  lut=np.arange(256,dtype=np.uint32)
  for a,b in self.mapping:lut[a]=NIL if b==256 else b
  query=donor.copy();query[1:]=lut[w[:-1]]
  return query,donor

@dataclass(frozen=True)
class DirectionalCompact(Directional):
 """Same law with one canonical envelope, KAT2 replaces KAT1 magic."""
 def wire(self):
  q=ContextAttention.read(self.base)
  if q.depth!=1:raise ValueError("byte-state table")
  # Reuse exact row validation.
  super().wire()
  return b'KAT2'+field(q.base)+put(q.depth)+put(q.ticket)+put(len(self.mapping))+b''.join(bytes([a])+put(b) for a,b in self.mapping)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'KAT2';b,p=readfield(z,4);d,p=get(z,p);u,p=get(z,p);n,p=get(z,p);rows=[]
  for _ in range(n):
   a=z[p];v,p=get(z,p+1);rows.append((a,v))
  x=cls(ContextAttention(b,d,u).wire(),tuple(rows));assert p==len(z) and x.wire()==z
  return x
