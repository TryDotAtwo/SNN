"""Portable synchronous byte-span grammar, no target op labels.
Each input variable occurs once, each output can permute, repeat or omit it.
Well-founded derivation: every child strictly shorter than its parent.
Exact consensus via at most two distinct witnesses; ambiguity/unresolved
falls back to literal/COPY. No learned grammar from protected test data.
"""
from dataclasses import dataclass
from functools import cached_property
from collections import defaultdict,Counter
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from raw_semantic_launch_world import wire as ns_wire
from mixed_frame_phase73_model import native_match,ends,captures
import sys
ESC=255

def lit(w):return w.replace(b'\xff',b'\xff\0')
def vwire(j):return b'\xff'+put(j+1)
def pat(P):return b''.join(lit(x)if isinstance(x,bytes)else vwire(x)for x in P)
def unpat(z):
 P=[];w=bytearray();p=0
 while p<len(z):
  c=z[p];p+=1
  if c!=ESC:w.append(c);continue
  j,p=get(z,p)
  if j==0:w.append(ESC);continue
  if w:P.append(bytes(w));w.clear()
  P.append(j-1)
 if w:P.append(bytes(w))
 assert pat(P)==z;return tuple(P)

@dataclass(frozen=True)
class Rule:
 X:tuple
 Y:tuple
 @cached_property
 def arity(self):return sum(type(v)is int for v in self.X)
 @cached_property
 def minlit(self):return sum(len(v)for v in self.X if isinstance(v,bytes))
 @cached_property
 def used(self):return frozenset(v for v in self.Y if type(v)is int)
 def wire(self):
  assert self.X and self.Y and tuple(v for v in self.X if type(v)is int)==tuple(range(self.arity)) and all(0<=v<self.arity for v in self.used)
  assert self.arity!=1 or self.minlit>0
  assert all(v for v in self.X if isinstance(v,bytes))and all(v for v in self.Y if isinstance(v,bytes))
  return field(pat(self.X))+field(pat(self.Y))
 @classmethod
 def read(cls,z):
  x,p=readfield(z,0);y,p=readfield(z,p);r=cls(unpat(x),unpat(y));assert p==len(z)and r.wire()==z;return r
 @cached_property
 def anchor(self):return max((v for v in self.X if isinstance(v,bytes)),key=lambda x:(len(x),x),default=b'')
 def apply(self,V,max_bytes):
  n=sum(len(v)if isinstance(v,bytes)else len(V[v])for v in self.Y)
  if n>max_bytes:raise ResourceLimit('emitted word size')
  return b''.join(v if isinstance(v,bytes)else V[v]for v in self.Y)

class ResourceLimit(RuntimeError):pass
class Parser:
 def __init__(self,rules,memory,seconds):
  self.rules=rules;self.memory=memory;self.deadline=perf_counter()+seconds;self.cache={};self.bytes=0;self.calls=0;self.checks=0;self.rule_matches=0;self.ambiguous=0;self.unresolved=0
  self.direct=defaultdict(set);self.macro=[];self.alphabet=set()
  for r in rules:
   self.alphabet.update(c for v in r.X if isinstance(v,bytes)for c in v)
   if r.arity:self.macro.append(r)
   else:self.direct[b''.join(r.X)].add(b''.join(r.Y))
  self.minbase=min(map(len,self.direct),default=None);self.macro=tuple(sorted(self.macro,key=lambda r:(-len(r.anchor),r.wire())))
  self._mins={r:tuple(sum((len(p)if isinstance(p,bytes)else self.minbase or 1)for p in r.X[j:])for j in range(len(r.X)+1))for r in self.macro}
 def record(self,x,v):
  # Named retained Python objects only; process overhead separate.
  size=sys.getsizeof(x)+sys.getsizeof(v)+sum(sys.getsizeof(y)for y in v)+sys.getsizeof((x,v))
  if self.bytes+size>self.memory:raise ResourceLimit('parser named cache')
  self.cache[x]=v;self.bytes+=size;return v
 def parse(self,x):
  if x in self.cache:return self.cache[x]
  self.calls+=1
  if perf_counter()>self.deadline:raise ResourceLimit('parser deadline')
  if self.minbase is None or len(x)<self.minbase or not set(x)<=self.alphabet:return self.record(x,())
  A=set(self.direct.get(x,()))
  if len(A)>1:return self.record(x,tuple(sorted(A)[:2]))
  for r in self.macro:
   m=self._mins[r]
   if m[0]>len(x)or r.anchor not in x:continue
   if isinstance(r.X[0],bytes)and not x.startswith(r.X[0]):continue
   if isinstance(r.X[-1],bytes)and not x.endswith(r.X[-1]):continue
   self.checks+=1
   def walk(k,p,V):
    if k==len(r.X):
     if p!=len(x):return
     self.rule_matches+=1;a=tuple(z[0]for z in V);y=r.apply(a,self.memory-self.bytes);A.add(y)
     for j in r.used:
      if len(V[j])>1:
       b=list(a);b[j]=V[j][1];A.add(r.apply(b,self.memory-self.bytes));break
     return
    z=r.X[k]
    if isinstance(z,bytes):
     if x.startswith(z,p):walk(k+1,p+len(z),V)
     return
    end=len(x)-m[k+1];lo=p+self.minbase
    if k+1==len(r.X):E=(len(x),)if lo<=len(x)<=end else ()
    elif isinstance(r.X[k+1],bytes):
     a=r.X[k+1];E=[];j=x.find(a,lo)
     while 0<=j<=end:E.append(j);j=x.find(a,j+1)
    else:E=range(lo,end+1)
    for j in E:
     if j-p>=len(x):continue
     y=self.parse(x[p:j])
     if y:walk(k+1,j,V+(y,))
     if len(A)>1:return
   walk(0,0,())
   if len(A)>1:break
  return self.record(x,tuple(sorted(A)[:2]))
 def predict(self,x):
  try:y=self.parse(x)
  except (ResourceLimit,RecursionError):self.unresolved+=1;return None
  if len(y)==1:return y[0]
  if len(y)>1:self.ambiguous+=1
  return None
 def stats(self):return dict(parse_calls=self.calls,macro_checks=self.checks,rule_matches=self.rule_matches,retained=len(self.cache),named_bytes=self.bytes,ambiguous_launches=self.ambiguous,unresolved=self.unresolved)
@dataclass(frozen=True)
class Model:
 base:bytes
 marker:bytes
 rules:tuple # canonical rule wires
 gate:tuple
 def wire(self):
  assert self.marker and self.rules==tuple(sorted(set(self.rules)))and all(x>0 for x in self.gate)
  for z in self.rules:Rule.read(z)
  return b'SYN1'+field(self.base)+field(self.marker)+put(len(self.rules))+b''.join(field(z)for z in self.rules)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'SYN1';B,p=readfield(z,4);m,p=readfield(z,p);n,p=get(z,p);R=[]
  for _ in range(n):w,p=readfield(z,p);R.append(w)
  a,p=get(z,p);b,p=get(z,p);M=cls(B,m,tuple(R),(a,b));assert p==len(z)and M.wire()==z;return M
 @cached_property
 def decoded(self):return tuple(map(Rule.read,self.rules))
 def table(self,raw,memory,seconds,*,return_parser=False):
  P=Parser(self.decoded,memory,seconds);A=[];matched=0;mass=0
  # Causal marker gives previous complete nonempty captured segment; no Q/A IDs.
  for i,c in captures(raw,ends(raw,self.marker),len(self.marker),0,1):
   if i>=len(raw)or not c[0]:continue
   y=P.predict(c[0])
   if y is None:continue
   T=native_match(raw,i,((y+b'\n\n',F(1)),));A.append((i,T));matched+=bool(T)
  meta=dict(active=len(A),matched=matched,**P.stats())
  return (ns_wire(A),meta,P)if return_parser else (ns_wire(A),meta)
