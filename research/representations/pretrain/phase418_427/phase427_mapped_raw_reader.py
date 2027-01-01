"""Exact portable learned address quotient + learned JLG raw read gate.
All causal state values remain raw; only suffix-address coordinates
map through the learned same-priority symbol equivalence. Both selector
contracts are explicit. Same proper old word donor and observed writes.
"""
from phase416_raw_gate_reader import Online,KReader,direct_state
from causal_native_package import Reader,blob,finish
from collections import Counter
import struct

class SymbolMap:
 def __init__(self,z):
  z=bytes(z);assert len(z)>=12 and z[:4]==b'RSM1';n=struct.unpack_from('<Q',z,4)[0];assert len(z)==12+4*n
  P=[struct.unpack_from('<HH',z,12+4*i)for i in range(n)];assert all(0<=b<a<=256 for a,b in P)and P==sorted(P)and len({a for a,b in P})==n
  self.p=dict(P);assert all(b not in self.p for b in self.p.values());self.z=z
 def key(self,k):
  assert len(k)%2==0
  return b''.join(self.p.get(y,y).to_bytes(2,'little')for y in (int.from_bytes(k[i:i+2],'little')for i in range(0,len(k),2)))

class MappedOnline(Online):
 def __init__(self,P,d,s,w):
  R=Reader(w);mode=R.raw(1)[0];assert mode in(0,1);m=R.blob();g=R.raw(len(R.z)-R.i);assert R.i==len(R.z)
  self.mode=mode;self.addr=SymbolMap(m);self.extension=bytes((mode,))+blob(m)+g;assert self.extension==w
  super().__init__(P,d,s,g)
 def prepare(self):
  raw=self.keys();mapped=tuple(self.addr.key(k)for k in raw)
  i=next((i for i in range(len(mapped)-1,-1,-1)if mapped[i]in self.local),None)
  if i is None:return mapped,Counter(),0,self.gate.rate(self.j,None)*0
  C=self.local[mapped[i]];n=sum(C.values());r=self.gate.rate(self.j,mapped[i]if self.mode else raw[i]);assert n>0
  return mapped,C,n,r
 def snapshot(self):
  assert self.valid and self.P.reset_boundary()and not self.raw and not self.local and not self.hist
  return b'RLG2'+blob(self.P.snapshot())+blob(self.dcp)+blob(direct_state(self.A,self.C))+blob(self.extension)
 @classmethod
 def read(cls,z):
  R=Reader(z);assert R.raw(4)==b'RLG2';P=KReader.restore(R.blob());d=R.blob();s=R.blob();w=R.blob();Q=cls(P,d,s,w);finish(R,Q.snapshot());return Q
