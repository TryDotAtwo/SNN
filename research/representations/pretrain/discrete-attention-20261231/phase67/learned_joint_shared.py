"""Portable shared-location quantile/other learned coordinate model.
New checkpoint version; earlier NJQ1 frozen reader remains unchanged."""
from learned_joint_encoding import Joint,punrank
from learned_quantile_shared import Shared
from raw_lexical_odds import get
from raw_record_schema import readfield
class SharedJoint(Joint):
 def wire(self):return b'NJS1'+super().wire()[4:]
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NJS1';p=4;B,p=readfield(z,p);P,p=readfield(z,p);s,p=readfield(z,p);C,p=get(z,p);A=[]
  for _ in range(C):a,p=readfield(z,p);A.append(a)
  n,p=get(z,p);O=[]
  for _ in range(n):a,p=readfield(z,p);O.append(a)
  q,p=readfield(z,p);k=1
  if q[0]==0:
   V=[]
   for _ in range(C):a,k=get(q,k);V.append(a)
  else:assert q[0]==1;r,k=get(q,k);V=punrank(C,r)
  assert k==len(q);d,p=get(z,p);M=tuple(z[p:p+n]);p+=n;v,p=readfield(z,p);Q=Shared.read(v)if v else None;a,p=get(z,p);b,p=get(z,p);assert a>0 and b>0
  r=cls(B,P,s,tuple(A),tuple(O),tuple(V),d,M,Q,(a,b));assert p==len(z)and r.wire()==z;return r
