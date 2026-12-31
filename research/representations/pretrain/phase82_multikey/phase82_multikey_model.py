"""Canonical finite causal byte-key multiple-attention representation.
Actual checkpoint includes every feature and ticket; no external learned table."""
from dataclasses import dataclass
from phase79_context_attention_model import ContextAttention,parse_base
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
@dataclass(frozen=True,order=True)
class Feature:
 d:int
 query:tuple=()
 donor:tuple=()
 def code(self):
  assert 0<self.d<1<<64
  def rows(q):
   assert q==tuple(sorted(q)) and len(dict(q))==len(q)
   assert all(0<=a<256 and 0<=b<=256 and a!=b for a,b in q)
   return put(len(q))+b''.join(bytes([a])+put(b)for a,b in q)
  if not self.query and not self.donor:return b'\x00'+put(self.d)
  assert self.d==1 # explicit finite byte domain; general backend accepts any causal feature IDs.
  if self.query==self.donor:return b'\x01'+rows(self.query)
  return b'\x02'+rows(self.query)+rows(self.donor)
 @classmethod
 def read(cls,b,p):
  t=b[p];p+=1
  def rows(b,p):
   n,p=get(b,p);r=[]
   for _ in range(n):
    a=b[p];x,p=get(b,p+1);r.append((a,x))
   return tuple(r),p
  if t==0:d,p=get(b,p);return cls(d),p
  q,p=rows(b,p)
  if t==1:return cls(1,q,q),p
  assert t==2;r,p=rows(b,p);return cls(1,q,r),p
@dataclass(frozen=True)
class MultiKey:
 base:bytes
 heads:tuple
 def wire(self):
  parse_base(self.base);H=tuple(self.heads)
  assert H==tuple(sorted(H)) and len({f for f,u in H})==len(H) and all(0<u<1<<64 for f,u in H)
  if len(H)==1 and not H[0][0].query and not H[0][0].donor:return ContextAttention(self.base,H[0][0].d,H[0][1]).wire()
  return b'MKA1'+field(self.base)+put(len(H))+b''.join(f.code()+put(u)for f,u in H)
 @classmethod
 def read(cls,z):
  if z[:4]==b'KAT1':
   c=ContextAttention.read(z);return cls(c.base,((Feature(c.depth),c.ticket),))
  assert z[:4]==b'MKA1';b,p=readfield(z,4);n,p=get(z,p);H=[]
  for _ in range(n):
   f,p=Feature.read(z,p);u,p=get(z,p);H.append((f,u))
  x=cls(b,tuple(H));assert p==len(z)and x.wire()==z;return x
