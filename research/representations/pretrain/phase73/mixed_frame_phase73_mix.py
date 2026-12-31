"""Learn explicit proper route tickets from causal active-rule masks.
No domain IDs or gold frame boundaries. Source matched arc cache reused for
all discrete route candidates; actual full checkpoint fee.
"""
from mixed_frame_phase73_model import *
from math import gcd

def events(raw,F0):
 Q=defaultdict(dict);by=defaultdict(list)
 for j,r in enumerate(F0.decoded_rules):by[r.marker].append((j,r))
 for mark,R in by.items():
  E=tuple(ends(raw,mark));cache={}
  for j,r in R:
   M=F0.decoded_modules[r.module]
   for i,c in captures(raw,E,r.trim,r.mode,arity(M)):
    if i>=len(raw):continue
    k=(r.module,r.app,c)
    if k not in cache:cache[k]=native(M,c,r.app)
    L=cache[k]
    if L is not None:Q[i][j]=native_match(raw,i,L)
 return Q

def ledger(Q,routes=None,subset=None,exact=False):
 routes=routes or {};V=[];count=Counter();matched=0;mass=F(0)
 for i,rows in sorted(Q.items()):
  R=tuple(sorted(j for j in rows if subset is None or j in subset))
  if not R:continue
  m=sum(1<<j for j in R);count[m]+=1;w=routes.get(m,(1,)*len(R));assert len(w)==len(R)and all(v>=0 for v in w)and sum(w)>0;d=sum(w);T=Counter()
  for j,v in zip(R,w):
   if v:
    for k,q in rows[j].items():T[k]+=F(v,d)*q
  V.append((i,T));matched+=bool(T);mass+=sum(T.values())
 d=dict(active=len(V),matched=matched,matched_mass=float(mass),masks=dict(count))
 if exact:
  z=bytearray(put(len(V)))
  for i,T in V:
   z+=put(i)+put(len(T))
   for (k,c),v in sorted(T.items()):z+=put(k)+put(c)+put(v.numerator)+put(v.denominator)
  return ns_wire(V),d,bytes(z)
 return ns_wire(V),d

@dataclass
class FrameMix:
 frame:Frame
 routes:dict
 @property
 def base(self):return self.frame.base
 @property
 def gate(self):return self.frame.gate
 def wire(self):
  N=len(self.frame.rules);z=bytearray(b'FRM1'+field(self.frame.wire())+put(len(self.routes)))
  for m,w in sorted(self.routes.items()):
   assert 0<m<1<<N and m.bit_count()>=2 and len(w)==m.bit_count() and all(type(v)is int and v>=0 for v in w)and sum(w)>0 and gcd(*w)==1 and len(set(w))>1
   z+=put(m)+b''.join(put(v)for v in w)
  return bytes(z)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'FRM1';w,p=readfield(z,4);F0=Frame.read(w);n,p=get(z,p);R={}
  for _ in range(n):
   m,p=get(z,p);w=[]
   for _ in range(m.bit_count()):v,p=get(z,p);w.append(v)
   assert m not in R;R[m]=tuple(w)
  M=cls(F0,R);assert p==len(z)and M.wire()==z;return M
 def table(self,raw):return ledger(events(raw,self.frame),self.routes)
 def with_gate(self,a,b):return FrameMix(Frame(self.frame.base,self.frame.modules,self.frame.rules,(a,b)),self.routes)

def model_gate(M,a,b):return M.with_gate(a,b)if isinstance(M,FrameMix)else Frame(M.base,M.modules,M.rules,(a,b))
