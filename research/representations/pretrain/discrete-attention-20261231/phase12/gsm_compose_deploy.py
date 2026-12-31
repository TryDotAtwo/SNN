"""Causal portable GRC1 learned precedence extension to GRA1."""
from collections import defaultdict
from fractions import Fraction
from gsm_arithmetic_deploy import LM,Cursor,unpackbase,unpackgrammar
from gsm_raw_arithmetic import OPS,render
from gsm_compose import fold
def unpack_comp(wire):
 if not wire:return {}
 r=Cursor(wire);assert r.take(4)==b'GRC1';out={}
 for _ in range(r.u()):
  b,s=r.field(),r.field();right=bool(r.take(1)[0]);rank={}
  for _ in range(r.u()):
   i,k=r.take(2);rank[i]=k
  out[b,s]=rank,right
 assert r.i==len(wire);return out
class ComposedLM(LM):
 def __init__(self,B,order,rules,conf):
  self.conf=conf;self.group=defaultdict(dict)
  for op,b,s,oid,g,v in rules:
   if oid<8:self.group[(b,s)][op]=oid
  super().__init__(B,order,rules)
 def reset(self):
  super().reset();self.history=[]
 def finishnum(self):
  self.history.append((Fraction(self.num.decode()),self.op))
  super().finishnum()
 def predict_atom(self,op,bd,suf,oid,v,a,b):
  key=bd,suf
  if oid>=8 or key not in self.conf:return super().predict_atom(op,bd,suf,oid,v,a,b)
  ranks,right=self.conf[key];mp=self.group[key];i=len(self.history)-2;ids=[oid]
  while i>0:
   raw=self.history[i][1]
   if raw not in mp:break
   ids.append(mp[raw]);i-=1
  if len(ids)<2 or any(o not in ranks for o in ids):return super().predict_atom(op,bd,suf,oid,v,a,b)
  x=tuple(y for y,_ in self.history[i:]);return render(fold(x,tuple(reversed(ids)),ranks,right))
def load(base,grammar,composition):
 B,o=unpackbase(open(base,'rb').read());o2,R=unpackgrammar(open(grammar,'rb').read());assert o==o2
 return ComposedLM(B,o,R,unpack_comp(open(composition,'rb').read()))