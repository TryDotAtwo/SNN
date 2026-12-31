"""Portable learned opaque positional numeral + lexical polynomial model.
Dynamic raw answer word, no finite answer bank or named arithmetic DSL.
Proper literal/COPY reserve when unknown or semantic continuation fails.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
from math import gcd
from functools import cached_property
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from raw_semantic_launch_world import wire as ns_wire
from dm_math_phase69_schema import Grammar
from dm_math_phase69_representation import fieldvec
from dm_math_phase69_polynomial import read as opread
from dm_math_phase69_lexical import read as lexread
from learned_joint_encoding import permwire,punrank
from clutrr_phase68_compact import bankwire,bankread

def key(t):return b''.join(field(x)for x in t)
def unkey(z):
 p=0;A=[]
 for _ in range(3):x,p=readfield(z,p);A.append(x)
 assert p==len(z);return tuple(A)
@dataclass
class Model:
 base:bytes
 G:Grammar
 radix:int
 digit_map:tuple
 reverse:bool
 ops:tuple # raw code canonical
 lexical:bytes # mode 0 table,1 learned substring tree
 gate:tuple
 def wire(self):
  C=len(self.G.D);assert self.radix>=2 and len(self.digit_map)==C and len(set(self.digit_map))==C and all(0<=x<self.radix for x in self.digit_map)and self.ops==tuple(sorted(set(self.ops)))and all(x>0 for x in self.gate)
  m=(b'\x01'+permwire(self.digit_map))if self.radix==C else b'\x00'+b''.join(put(x)for x in self.digit_map)
  return b'DMN1'+field(self.base)+field(self.G.wire())+put(self.radix)+field(m)+bytes([int(self.reverse)])+put(len(self.ops))+b''.join(field(x)for x in self.ops)+field(self.lexical)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'DMN1';B,p=readfield(z,4);g,p=readfield(z,p);G=Grammar.read(g);rad,p=get(z,p);m,p=readfield(z,p);C=len(G.D);k=1;D=[]
  if m[0]==0:
   for _ in range(C):x,k=get(m,k);D.append(x)
  else:
   assert m[0]==1 and rad==C
   if m[k]==0:
    k+=1
    for _ in range(C):x,k=get(m,k);D.append(x)
   else:assert m[k]==1;x,k=get(m,k+1);D=list(punrank(C,x))
  assert k==len(m);rev=bool(z[p]);p+=1;n,p=get(z,p);O=[]
  for _ in range(n):x,p=readfield(z,p);opread(x);O.append(x)
  L,p=readfield(z,p);a,p=get(z,p);b,p=get(z,p);M=cls(B,G,rad,tuple(D),rev,tuple(O),L,(a,b));assert p==len(z)and M.wire()==z;return M
 @cached_property
 def digits(self):return dict(zip(self.G.D,self.digit_map))
 @cached_property
 def decoded_ops(self):return tuple(opread(x)for x in self.ops)
 def val(self,n):
  D=n.digits[::-1]if self.reverse else n.digits;k=(len(D)if n.point==len(D)else len(D)-n.point)if self.reverse else n.point;z=0
  for x in D:z=z*self.radix+self.digits[x]
  return F(-z if n.negative else z,self.radix**(len(D)-k))
 def render(self,x):
  x=F(x);neg=x<0;y=abs(x);B=self.radix;d=y.denominator;k=0
  while d>1:
   g=gcd(d,B)
   if g==1:return None
   d//=g;k+=1
  z=y*B**k;assert z.denominator==1;n=int(z);A=[];I={v:s for s,v in zip(self.G.D,self.digit_map)}
  while n:n,r=divmod(n,B);A.append(r)
  while len(A)<=k:A.append(0)
  A=A[::-1];p=len(A)-k
  if self.reverse:A=A[::-1];p=k if k else len(A)
  if p==0:return None
  if any(v not in I for v in A):return None
  w=bytes(I[v]for v in A)
  if p<len(A):
   if self.G.point is None:return None
   w=w[:p]+bytes([self.G.point])+w[p:]
  if neg:
   if self.G.sign is None:return None
   w=bytes([self.G.sign])+w
  n=self.G.parse_num(w)
  if n is None or self.val(n)!=x:return None
  return w
 @cached_property
 def lexical_model(self):
  if self.lexical[0]==1:
   T,p=lexread(self.lexical,1);assert p==len(self.lexical);return T
  assert self.lexical[0]==0;w,p=readfield(self.lexical,1);A=bankread(w);D=[]
  for _ in A:x,p=get(self.lexical,p);D.append(x)
  assert p==len(self.lexical);return dict(zip(A,D))
 def lookup(self,t):
  L=self.lexical_model;i=L.pred(t)if self.lexical[0]==1 else L.get(key(t));return i if i is not None and i<len(self.ops)else None
 def predict(self,q):
  v=self.G.question(q)
  if v is None:return None
  t,x,y=v;i=self.lookup(t)
  if i is None:return None
  m=self.decoded_ops[i];return self.render(m.predict(self.val(x),self.val(y)))

def direct_lex(T,ids):
 D=sorted(zip(map(key,T),ids));return b'\x00'+field(bankwire(tuple(x for x,i in D)))+b''.join(put(i)for x,i in D)
def contexts(raw):
 # Declared Q/A adapter frame. Activate after first nonempty line,
 # no future answer/complete-record check.
 n=0;p=0
 for i,c in enumerate(raw):
  if c!=10:continue
  x=raw[p:i];p=i+1
  if not x:n=0;continue
  n+=1
  if n==1:yield i+1,x

def table(raw,M):
 R=[];known=matched=0;maxword=0
 for i,q in contexts(raw):
  if i>=len(raw):continue
  w=M.predict(q)
  if w is None:continue
  a=w+b'\n\n';k=min(len(a),len(raw)-i);T=Counter();known+=1;maxword=max(maxword,len(a))
  if k and raw[i:i+k]==a[:k]:T[k,int(k<len(a))]=F(1);matched+=1
  R.append((i,T))
 return ns_wire(R),dict(active=known,matched=matched,max_word=maxword)
