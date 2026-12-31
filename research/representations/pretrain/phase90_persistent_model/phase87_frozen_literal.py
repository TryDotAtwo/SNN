"""Physical persistent categorical operation learned from FIT, no test updates."""
from dataclasses import dataclass
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
import numpy as np,math,zlib
V=256;BOS=256
@dataclass(frozen=True)
class FrozenTable:
 mapping:tuple
 rows:tuple
 def plain(self):
  assert self.mapping==tuple(sorted(self.mapping)) and len(dict(self.mapping))==len(self.mapping)
  assert all(0<=a<V and 0<=b<=BOS and a!=b for a,b in self.mapping)
  assert self.rows==tuple(sorted(self.rows)) and len(dict(self.rows))==len(self.rows)
  b=b'FCT1'+put(len(self.mapping))+b''.join(bytes([a])+put(x)for a,x in self.mapping)+put(len(self.rows))
  for s,r in self.rows:
   assert 0<=s<=BOS and r==tuple(sorted(r)) and len(dict(r))==len(r) and all(0<=c<V and u>0 for c,u in r)
   b+=put(s)+put(len(r))+b''.join(bytes([c])+put(u)for c,u in r)
  return b
 def wire(self):
  b=self.plain();z=zlib.compress(b,9);return min((b'\x00'+b,b'\x01'+z),key=lambda x:(len(x),x))
 @classmethod
 def read(cls,b):
  z=b[1:] if b[0]==0 else zlib.decompress(b[1:]);assert z[:4]==b'FCT1';n,p=get(z,4);m=[]
  for _ in range(n):a=z[p];x,p=get(z,p+1);m.append((a,x))
  n,p=get(z,p);rows=[]
  for _ in range(n):
   s,p=get(z,p);q,p=get(z,p);r=[]
   for _ in range(q):c=z[p];u,p=get(z,p+1);r.append((c,u))
   rows.append((s,tuple(r)))
  x=cls(tuple(m),tuple(rows));assert p==len(z)and x.wire()==b;return x
 def probs(self,raw):
  # immutable weights from FIT, no increments based on test.
  w=np.frombuffer(raw,dtype=np.uint8);lut=np.arange(V+1,dtype=np.int64)
  for a,b in self.mapping:lut[a]=b
  cnt=np.ones((V+1,V),np.uint64)
  for s,r in self.rows:
   for c,u in r:cnt[s,c]+=u
  state=np.empty(len(w),np.int64);state[0]=BOS;state[1:]=lut[w[:-1]]
  return cnt[state,w],cnt.sum(axis=1)[state]
def learn(raw,mapping):
 w=np.frombuffer(raw,dtype=np.uint8);lut=np.arange(V+1,dtype=np.int64)
 for a,b in mapping:lut[a]=b
 C=np.zeros((V+1,V),np.int64);state=np.empty(len(w),np.int64);state[0]=BOS;state[1:]=lut[w[:-1]];np.add.at(C,(state,w),1)
 rows=[]
 for st in np.flatnonzero(C.sum(axis=1)):
  n=C[st];best=None;g=1
  while True:
   u=n//g;row=tuple((int(c),int(u[c]))for c in np.flatnonzero(u))
   # exact physical additive row bytes; numerical source description proposal.
   fee=len(put(int(st)))+len(put(len(row)))+sum(1+len(put(x))for c,x in row)
   loss=float(np.dot(n,np.log2(V+u.sum())-np.log2(1+u)))+8*fee
   if best is None or loss<best[0]:best=(loss,row,g)
   if g>int(n.max()):break
   g*=2
  if best[1]:rows.append((int(st),best[1]))
 q=FrozenTable(tuple(mapping),tuple(rows));assert FrozenTable.read(q.wire())==q;return q
@dataclass(frozen=True)
class LiteralModel:
 donor:bytes
 table:bytes
 a:int
 b:int
 def wire(self):
  FrozenTable.read(self.table);assert 0<=self.a<1<<64 and 0<self.b<1<<64 and self.a+self.b<1<<64
  return b'LPM1'+field(self.donor)+field(self.table)+put(self.a)+put(self.b)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'LPM1';d,p=readfield(z,4);t,p=readfield(z,p);a,p=get(z,p);b,p=get(z,p);q=cls(d,t,a,b);assert p==len(z)and q.wire()==z;return q
