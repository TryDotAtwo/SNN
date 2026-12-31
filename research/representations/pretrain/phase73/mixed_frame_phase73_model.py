"""Portable unified raw frame dispatch. Marker roles are candidate literals,
not given Q/A positions. Every activation causal, positive normalized native
law, shared literal+COPY reserve, complete/censor actual raw likelihood.
"""
from dataclasses import dataclass,replace
from functools import cached_property
from collections import Counter,defaultdict,deque
from fractions import Fraction as F
from pathlib import Path
from dm_math_phase69_model import Model as DM
from dm_math_phase70_model import Composition
from clutrr_phase68_additive import Head as NL
from clutrr_phase68_schema import mentions,qnames
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from raw_semantic_launch_world import wire as ns_wire

def strip_module(z):
 if z[:4]==b'DMN1':M=DM.read(z);M.base=b'';M.gate=(1,1);return M.wire()
 if z[:4]==b'DMC1':M=Composition.read(z);M.base=b'';M.gate=(1,1);return M.wire()
 if z[:4]==b'CLA1':return replace(NL.read(z),base=b'',gate=(1,1)).wire()
 raise ValueError('unsupported portable module')
def read_module(z):
 if z[:4]==b'DMN1':return DM.read(z)
 if z[:4]==b'DMC1':return Composition.read(z)
 if z[:4]==b'CLA1':return NL.read(z)
 raise ValueError('portable module magic')
def arity(M):return 2 if isinstance(M,NL)else 1

def native(M,captures,app):
 if len(captures)!=arity(M):return None
 if isinstance(M,NL):
  w,q=captures
  if app==1:
   E=mentions(w,M.schema.O,M.schema.C)
   if qnames(q,[a for i,j,a in E]) is None:return None
  elif app==2:
   p,k=M.schema.parse(w,q)
   if p is None:return None
  elif app!=0:raise ValueError('natural applicability')
  p=tuple(F(v)for v in M.laws([(w,q)])[0]);assert sum(p)==1 and all(x>0 for x in p);return tuple(zip(M.A,p))
 if app:raise ValueError('deterministic module applicability intrinsic')
 w=M.predict(captures[0]);return None if w is None else ((w+b'\n\n',F(1)),)

@dataclass(frozen=True)
class Rule:
 module:int
 marker:bytes
 trim:int
 mode:int # 0 retain empty segment, 1 skip empty, 2 clear on empty
 app:int
 def wire(self):
  assert self.marker and self.trim>=0 and self.mode in (0,1,2)and self.app in (0,1,2);return put(self.module)+field(self.marker)+put(self.trim)+bytes([self.mode,self.app])
 @classmethod
 def read(cls,z):
  m,p=get(z,0);w,p=readfield(z,p);t,p=get(z,p);assert p+2==len(z);R=cls(m,w,t,z[p],z[p+1]);assert R.wire()==z;return R

def ends(raw,marker):
 p=0
 while True:
  j=raw.find(marker,p)
  if j<0:return
  yield j+len(marker);p=j+1

def captures(raw,positions,trim,mode,n):
 """Capture after previous marker END, trim fixed independent of marker
 length. Same endpos+trim gives same source observations; future may differ.
 Overlap causing negative interval clears history (declared fallback).
 """
 p=0;H=deque(maxlen=n)
 for i in positions:
  j=i-trim
  if j<p:H.clear();p=i;continue
  v=raw[p:j];p=i
  if not v:
   if mode==2:H.clear();continue
   if mode==1:continue
  H.append(v)
  if len(H)==n:yield i,tuple(H)

def native_match(raw,i,L):
 T=Counter()
 for w,m in L:
  k=min(len(w),len(raw)-i)
  if k and raw[i:i+k]==w[:k]:T[(k,int(k<len(w)))]+=m
 return T

@dataclass
class Frame:
 base:bytes
 modules:tuple # exact used semantic-only portable module CPs
 rules:tuple
 gate:tuple
 def wire(self):
  assert self.modules==tuple(sorted(set(self.modules)))and self.rules==tuple(sorted(set(self.rules)))and all(x>0 for x in self.gate)
  for z in self.rules:R=Rule.read(z);assert 0<=R.module<len(self.modules)
  return b'FRD1'+field(self.base)+put(len(self.modules))+b''.join(field(z)for z in self.modules)+put(len(self.rules))+b''.join(field(z)for z in self.rules)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'FRD1';B,p=readfield(z,4);n,p=get(z,p);M=[]
  for _ in range(n):w,p=readfield(z,p);read_module(w);M.append(w)
  n,p=get(z,p);R=[]
  for _ in range(n):w,p=readfield(z,p);R.append(w)
  a,p=get(z,p);b,p=get(z,p);X=cls(B,tuple(M),tuple(R),(a,b));assert p==len(z)and X.wire()==z;return X
 @cached_property
 def decoded_modules(self):return tuple(map(read_module,self.modules))
 @cached_property
 def decoded_rules(self):return tuple(map(Rule.read,self.rules))
 def table(self,raw):
  Q=defaultdict(list);by=defaultdict(list)
  for r in self.decoded_rules:by[r.marker].append(r)
  for marker,R in by.items():
   E=tuple(ends(raw,marker));cache={}
   for r in R:
    M=self.decoded_modules[r.module]
    for i,c in captures(raw,E,r.trim,r.mode,arity(M)):
     if i>=len(raw):continue
     k=(r.module,r.app,c)
     if k not in cache:cache[k]=native(M,c,r.app)
     L=cache[k]
     if L is not None:Q[i].append(native_match(raw,i,L))
  A=[];matched=0
  for i,V in sorted(Q.items()):
   T=Counter()
   for u in V:
    for k,v in u.items():T[k]+=v/len(V) # offered proper uniform active-arm choice
   A.append((i,T));matched+=bool(T)
  return ns_wire(A),dict(active=len(A),matched=matched,simultaneous=sum(len(v)>1 for v in Q.values()))

def build_frame(base,modules,rules,gate=(1,1)):
 # Exact unused module slicing and physical canonical ordering.
 use=sorted({r.module for r in rules},key=lambda i:modules[i]);I={v:i for i,v in enumerate(use)};Z=tuple(modules[i]for i in use);R=tuple(sorted(set(Rule(I[r.module],r.marker,r.trim,r.mode,r.app).wire()for r in rules)));M=Frame(base,Z,R,gate);assert Frame.read(M.wire()).wire()==M.wire();return M
