"""Same lossless bank/row representation selector for ordered CLS1.
No change to recurrent maps, laws or raw source likelihood."""
from clutrr_lexical import Head,lexwire,lexread
from clutrr_phase68_compact import bankwire,bankread,rowwire,treeread
from clutrr_phase68_schema import Schema
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
class CompactLatent(Head):
 def wire(self):
  # Inherited original wire performs canonical validation of all state.
  super().wire();return b'CLY1'+field(self.base)+field(self.schema.wire())+field(bankwire(self.A))+rowwire(self.prior)+put(self.K)+field(lexwire(self.maps))+b''.join(rowwire(x)for x in self.rows)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'CLY1';v,p=readfield(z,4);s,p=readfield(z,p);A,p=readfield(z,p);A=bankread(A);B,p=treeread(z,p,len(A));assert B[0]==0;K,p=get(z,p);q,p=readfield(z,p);M=lexread(q,K);R=[]
  for _ in range(K):a,p=treeread(z,p,len(A));assert a[0]==0;R.append(a[1])
  a,p=get(z,p);b,p=get(z,p);X=cls(v,Schema.read(s),A,B[1],K,M,tuple(R),(a,b));assert p==len(z)and X.wire()==z;return X
 @classmethod
 def from_head(cls,M):return cls(M.base,M.schema,M.A,M.prior,M.K,M.maps,M.rows,M.gate)
