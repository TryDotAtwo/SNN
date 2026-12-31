"""Portable causal context-conditioned native routing. No raw external labels.
A rule can have any capture arity; a predicate reads only a currently
available rule's already observed field. Unseen masks use proper uniform.
One split per offered availability mask, arbitrary nonempty byte literal.
"""
from mixed_frame_phase73_model import *
from math import gcd

@dataclass(frozen=True)
class Predicate:
 rule:int
 field_index:int
 kind:int # substring, prefix, suffix
 literal:bytes
 def wire(self):
  assert self.rule>=0 and self.field_index>=0 and self.kind in (0,1,2) and self.literal
  return put(self.rule)+put(self.field_index)+bytes([self.kind])+field(self.literal)
 @classmethod
 def read(cls,z):
  r,p=get(z,0);f,p=get(z,p);k=z[p];w,p=readfield(z,p+1);a=cls(r,f,k,w);assert p==len(z)and a.wire()==z;return a
 def __call__(self,C):
  w=C[self.rule][self.field_index]
  return self.literal in w if self.kind==0 else w.startswith(self.literal)if self.kind==1 else w.endswith(self.literal)

def rowwire(w,k):
 assert len(w)==k and all(type(x)is int and x>=0 for x in w)and sum(w)>0 and gcd(*w)==1
 return b''.join(put(x)for x in w)
def rowread(z,k):
 w=[];p=0
 for _ in range(k):x,p=get(z,p);w.append(x)
 assert p==len(z)and rowwire(tuple(w),k)==z;return tuple(w)

@dataclass
class ContextRoute:
 frame:Frame
 splits:dict # available mask -> (Predicate, row_false,row_true), None means constant row
 constants:dict
 @property
 def base(self):return self.frame.base
 @property
 def gate(self):return self.frame.gate
 def wire(self):
  N=len(self.frame.rules);z=bytearray(b'FCT1'+field(self.frame.wire())+put(len(self.splits)+len(self.constants)))
  assert not set(self.splits)&set(self.constants)
  for m in sorted(set(self.splits)|set(self.constants)):
   A=tuple(j for j in range(N)if m>>j&1);k=len(A);assert m>0 and m<(1<<N) and k>=2
   z+=put(m)
   if m in self.constants:
    w=self.constants[m];assert len(set(w))>1;z+=b'\x00'+field(rowwire(w,k))
   else:
    p,a,b=self.splits[m];assert p.rule in A and p.field_index<arity(self.frame.decoded_modules[self.frame.decoded_rules[p.rule].module])and a!=b
    z+=b'\x01'+field(p.wire())+field(rowwire(a,k))+field(rowwire(b,k))
  return bytes(z)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'FCT1';f,p=readfield(z,4);M=Frame.read(f);n,p=get(z,p);S={};C={}
  for _ in range(n):
   m,p=get(z,p);t=z[p];p+=1;k=m.bit_count();assert m not in S and m not in C
   if t==0:w,p=readfield(z,p);C[m]=rowread(w,k)
   elif t==1:w,p=readfield(z,p);a,p=readfield(z,p);b,p=readfield(z,p);S[m]=(Predicate.read(w),rowread(a,k),rowread(b,k))
   else:raise ValueError('route tag')
  R=cls(M,S,C);assert p==len(z)and R.wire()==z;return R
 def weights(self,A,C):
  m=sum(1<<j for j in A)
  if m in self.constants:return self.constants[m]
  if m in self.splits:p,a,b=self.splits[m];return b if p(C)else a
  return (1,)*len(A)
 def table(self,raw):Q,C=collect(raw,self.frame);return routed_ledger(Q,C,self)

def collect(raw,F0):
 Q=defaultdict(dict);C=defaultdict(dict);by=defaultdict(list)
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
    if L is not None:Q[i][j]=native_match(raw,i,L);C[i][j]=c
 return Q,C

def routed_ledger(Q,C,M):
 V=[];count=Counter();matched=0;mass=F(0)
 for i,R in sorted(Q.items()):
  A=tuple(sorted(R));count[sum(1<<j for j in A)]+=1;w=M.weights(A,C[i]);d=sum(w);T=Counter()
  for j,v in zip(A,w):
   if v:
    for k,q in R[j].items():T[k]+=F(v,d)*q
  V.append((i,T));matched+=bool(T);mass+=sum(T.values())
 return ns_wire(V),dict(active=len(V),matched=matched,matched_mass=float(mass),masks=dict(count))
