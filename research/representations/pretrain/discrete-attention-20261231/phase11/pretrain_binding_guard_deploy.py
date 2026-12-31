"""Actual streaming LN1 / RQ1 guarded memory sources, no knowledge of next-line length.
Returns normalized next-byte law over shared positive causal B. Source payload is a whole raw record incl LF.
"""
import math,collections
from pretrain_name_binding import Row
from pretrain_binding_guard import Linked,category,unpack_link,fill
def ladd(xs):
 v=[x for x in xs if x!=-math.inf]
 if not v:return -math.inf
 m=max(v);return m+math.log(sum(math.exp(x-m) for x in v))
def row(raw):
 no=raw[:-1] if raw.endswith(b'\n') else raw;b=no.strip(b' \t');l=len(no)-len(no.lstrip(b' \t'));return Row(raw,b,no[:l],raw[l+len(b):],0,0,())
class LM:
 def __init__(self,w):
  self.buf=bytearray();self.lb=0.;self.atoms={};self.mem=None;self.pending=None;self.tab={}
  if w[:3]==b'RQ1':
   if len(w)!=4:raise ValueError('RQ1')
   self.rate=w[3]
  elif w:
   shape,self.rates=unpack_link(w);self.mem=Linked(shape);self.rate=None
  else:self.rate=0
 def close(self):
  r=row(bytes(self.buf));self.buf.clear()
  if self.rate is not None:
   if self.pending is not None:
    prev,ind=self.pending;self.tab[prev]=((None if ind==r.indent else r.indent),r.body,r.ending)
   self.pending=(r.body,r.indent) if r.body else None
   a=fill(self.tab.get(r.body),r) if r.body else None;offers=[(a,self.rate)] if a is not None else []
  else:
   a,b=self.mem.close(r);j,k=self.rates.get(category(a,b),(0,0));offers=[(a,j),(b,k)]
  z=collections.Counter()
  for y,j in offers:
   if y is not None and j:z[y]+=j
  self.atoms={y:math.log(j/256) for y,j in z.items()};self.lb=math.log1p(-sum(z.values())/256)
 def vec(self,B):
  q=[math.exp(self.lb)*b for b in B]
  for y,l in self.atoms.items():q[y[len(self.buf)]]+=math.exp(l)
  return q
 def observe(self,x,lp):
  k=len(self.buf);a={y:l for y,l in self.atoms.items() if y[k]==x};p=ladd([self.lb+lp,*a.values()]);self.buf.append(x)
  if x==10:self.close()
  else:self.lb+=lp-p;self.atoms={y:l-p for y,l in a.items()}
  return p
