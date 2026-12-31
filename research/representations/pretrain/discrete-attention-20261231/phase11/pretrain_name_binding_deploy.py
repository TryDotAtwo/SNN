"""Portable stateful NB1 raw record model. Full proper probabilities and whole-line retrieval."""
import math,collections
from pretrain_name_binding import unpack,writeval,readkey,render,Row
def la(a,b):
 if a==-math.inf:return b
 if b==-math.inf:return a
 m=max(a,b);return m+math.log1p(math.exp(min(a,b)-m))
class Store:
 def __init__(self,wire):
  self.t,j,self.policy=unpack(wire);self.j=j;self.mem={};self.latest=None
 def close(self,raw):
  if self.t is None:return None
  no=raw[:-1] if raw.endswith(b'\n') else raw;body=no.strip(b' \t');n=len(no)-len(no.lstrip(b' \t'));indent=no[:n]
  key=readkey(self.t,body);v=None if key is None else (self.latest if self.policy==1 else self.mem.get(key))
  # Lookup BEFORE registering this completed input record, exactly matching strict antecedent fit.
  w=writeval(self.t,body)
  if w is not None:
   k,new=w;self.latest=new
   if self.policy==2:self.mem.setdefault(k,new)
   elif self.policy==0:self.mem[k]=new
  if v is not None:return (indent if self.t[4] is None else self.t[4])+v+self.t[5]
  return None
class Decoder:
 def __init__(self,wire):
  self.store=Store(wire);self.buf=bytearray();self.atom=None;self.lb=0.;self.lc=-math.inf
 def vec(self,p):
  q=[math.exp(self.lb)*b for b in p]
  if self.atom is not None and self.lc!=-math.inf:q[self.atom[len(self.buf)]]+=math.exp(self.lc)
  return q
 def observe(self,x,bglog):
  valid=self.atom is not None and self.lc!=-math.inf and self.atom[len(self.buf)]==x
  ch=self.lc if valid else -math.inf;z=la(self.lb+bglog,ch);self.buf.append(x)
  if x==10:
   self.atom=self.store.close(bytes(self.buf));self.buf.clear();a=(self.store.j/256 if self.atom is not None else 0.)
   self.lb=math.log1p(-a);self.lc=math.log(a) if a else -math.inf
  else:
   self.lb+=bglog-z;self.lc=ch-z
  return z
