"""WMP2: exact shared native whole-value map operation, identity default.
Same proper raw fallback and role program ABI as frozen WMP1.
"""
import sys,struct,collections
from pathlib import Path
from fractions import Fraction as F
ROOT=Path('/workspace/scratch/d8164a286e1c');sys.path.insert(0,str(ROOT))
from multiworld_role_deploy import Model as OldModel,load as old_load
from multiworld_role_learner import descriptor as old_descriptor
from wtq_grouped_deploy import RawBase,Cursor
from pretrain_architecture_value_map_20261231 import MapCodec
from types import SimpleNamespace
# New opcode: tag2 + 3-byte existing source recipe + self-delimiting VM1.
def descriptor(p):
 if p[0]=='M':
  _,recipe,m=p
  assert recipe[0]<2 and 2<=recipe[1]<4 and recipe[2]<8 and m
  cp=MapCodec.pack(m);assert cp
  return bytes([2,*recipe])+cp
 return old_descriptor(p)
def pack_replace(old,donor,recipe,m):
 assert 1<=donor<len(old.k)and m
 P=list(old.P);P[donor-1]=('M',tuple(recipe),dict(m))
 z=[int(v)+7 for h in old.theta for v in h];b=bytearray(b'WMP2')+bytes([old.noise])+bytes(z[i]|(z[i+1]<<4)for i in range(0,len(z),2))
 b+=struct.pack('<HH',len(P),int(old.k[0]))
 for p,w in zip(P,old.k[1:]):b+=descriptor(p)+struct.pack('<H',w)
 F0=[(s,j,x)for s,j,x in old.F if j!=donor];b+=struct.pack('<I',len(F0))
 for s,j,x in F0:
  a=s.encode();b+=struct.pack('<H',len(a))+a+struct.pack('<HB',j,int(x>0))
 return bytes(b)
def replace_output(g,m):
 D=collections.defaultdict(F)
 for v,p in g.items():D[m.get(v,v)]+=p
 assert sum(D.values())==1
 return dict(D)
class Model2(OldModel):
 def __init__(self,base,cp):
  self.B=RawBase(base);r=Cursor(cp);assert r.take(4)==b'WMP2';self.noise=r.u(1);z=[]
  for x in r.take(18):z.extend((x&15,(x>>4)&15))
  z=[v-7 for v in z];assert all(-7<=v<=7 for v in z);self.theta=[z[9*i:9*i+9]for i in range(4)]
  n=r.u(2);self.k=[r.u(2)];self.P=[]
  for _ in range(n):
   t=r.u(1)
   if t==0:
    p=tuple(r.take(3));assert p[0]<2 and 2<=p[1]<4 and p[2]<8
   elif t==1:p=('L',r.take(r.u(2)))
   elif t==2:
    v=tuple(r.take(3));assert v[0]<2 and 2<=v[1]<4 and v[2]<8
    m,e=MapCodec.decode_at(r.b,r.i);assert m and e>r.i;r.i=e;p=('M',v,m)
   else:raise ValueError('WMP2 opcode')
   self.P.append(p);self.k.append(r.u(2))
  assert sum(self.k)==256
  self.F=[]
  for _ in range(r.u(4)):
   s=r.take(r.u(2)).decode();j,a=r.u(2),r.u(1);assert j<len(self.k)and a in(0,1);self.F.append((s,j,1 if a else-1))
  r.done();self._source=SimpleNamespace(theta=self.theta,P=[p[1]if p[0]=='M'else p for p in self.P]);self._tie_mode=None
 def world(self,q,table):
  z=OldModel.world(self._source,q,table)
  return [replace_output(g,p[2])if p[0]=='M'else g for p,g in zip(self.P,z)]
 def predict(self,q,table):
  from wmp_decision import mode_tie
  if self._tie_mode is None:self._tie_mode=mode_tie(self.B)[0]
  P,b=self.distribution(q,table);P.setdefault(self._tie_mode,F(0))
  return max(sorted(P),key=lambda s:P[s]+b*self.B.p(s))
def pack(base,cp):return b'WMT2'+struct.pack('<II',len(base),len(cp))+base+cp
def load(cp):
 if cp[:4]==b'WMT1':return old_load(cp)
 assert cp[:4]==b'WMT2';a,b=struct.unpack_from('<II',cp,4);assert len(cp)==12+a+b
 return Model2(cp[12:12+a],cp[12+a:])

