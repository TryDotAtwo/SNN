"""Canonical shared ticket split, exact same old law at equal tickets."""
from dataclasses import dataclass
from phase79_context_attention_model import ContextAttention,parse_base
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
def maskwire(S):
 S=tuple(sorted(set(S)));assert all(0<=a<256 for a in S)
 bits=bytearray(32)
 for a in S:bits[a//8]|=1<<(a%8)
 return min((b'\x00'+put(len(S))+bytes(S),b'\x01'+bits),key=lambda z:(len(z),z))
def maskread(z,p):
 t=z[p];p+=1
 if t==0:
  n,p=get(z,p);return tuple(z[p:p+n]),p+n
 assert t==1;b=z[p:p+32];assert len(b)==32
 return tuple(i for i in range(256)if b[i//8]>>(i%8)&1),p+32
@dataclass(frozen=True)
class TicketSplit:
 base:bytes
 default:int
 special:int
 mask:tuple
 def wire(self):
  parse_base(self.base)
  assert 0<self.default<1<<64 and 0<self.special<1<<64
  s=tuple(sorted(set(self.mask)));assert s==self.mask and all(0<=a<256 for a in s)
  if self.default==self.special or not s:return ContextAttention(self.base,1,self.default).wire()
  if len(s)==256:return ContextAttention(self.base,1,self.special).wire()
  def form(a,b,S):return b'STK1'+field(self.base)+put(a)+put(b)+maskwire(S)
  return min((form(self.default,self.special,s),form(self.special,self.default,tuple(x for x in range(256)if x not in s))),key=lambda z:(len(z),z))
 @classmethod
 def read(cls,z):
  if z[:4]==b'KAT1':
   c=ContextAttention.read(z);assert c.depth==1;return cls(c.base,c.ticket,c.ticket,())
  assert z[:4]==b'STK1';b,p=readfield(z,4);a,p=get(z,p);v,p=get(z,p);s,p=maskread(z,p);q=cls(b,a,v,s)
  assert p==len(z) and q.wire()==z;return q
 def effective_ticket(self,a):return self.special if a in self.mask else self.default
