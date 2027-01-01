"""Actual two causal origin providers jointly co-learn fragment-index
operation mixture. Both actual RPT1 packets same target/old geometry;
only prior anchor law differs. No-hit columns pointwise uniform-dominated.
Existing single-provider physical code preserved exactly; new dual
provider descriptor only paid when both actually used.
"""
from pathlib import Path
from dataclasses import dataclass
from fractions import Fraction as F
from functools import reduce
from math import gcd
from relative_pointer_packet import Packet,Budget,acquire
from relative_pointer_matrix import Matrix,roster,NativeGradient,Solver,Column
from raw_segment_pointer_overlay import SegmentOverlay,FragmentOriginOverlay
from raw_pointer_overlay import zig,unzig
from causal_native_package import Reader,blob,finish
from recovered_source_base import u
import numpy as np,json,hashlib,time,sys,resource

@dataclass(frozen=True,order=True)
class UColumn:
 kind:int
 offset:int
 def __post_init__(self):assert self.kind in(0,1,2,3)and type(self.offset)is int and(self.kind or self.offset==0)

class DualOverlay:
 def __init__(self,row):
  row=tuple(row);assert row and tuple(c for c,w in row)==tuple(sorted({c for c,w in row}))and all(type(w)is int and w>0 for c,w in row);d=reduce(gcd,(w for c,w in row));self.row=tuple((c,w//d)for c,w in row)
 def wire(self):
  kinds={c.kind for c,w in self.row}
  if 3 not in kinds:return SegmentOverlay(tuple((Column(c.kind,c.offset),w)for c,w in self.row)).wire()
  if 1 not in kinds:return FragmentOriginOverlay(tuple(sorted((Column(1 if c.kind==3 else c.kind,c.offset),w)for c,w in self.row))).wire()
  return b'RSQ2'+blob(b'BOP1')+blob(b'FOP1')+blob(b'BDP1'if 2 in kinds else b'')+u(len(self.row))+b''.join(bytes((c.kind,))+u(zig(c.offset))+u(w)for c,w in self.row)
 @classmethod
 def read(cls,z):
  if not z or z[:4]==b'RSQ1':return cls(tuple((UColumn(c.kind,c.offset),w)for c,w in SegmentOverlay.read(z).row))
  if z[:4]==b'RFQ1':return cls(tuple(sorted((UColumn(3 if c.kind==1 else c.kind,c.offset),w)for c,w in FragmentOriginOverlay.read(z).row)))
  R=Reader(z);assert R.raw(4)==b'RSQ2';p,q,r=R.blob(),R.blob(),R.blob();Q=cls(tuple((UColumn(R.raw(1)[0],unzig(R.uint())),R.uint())for _ in range(R.uint())));finish(R,Q.wire());return Q

class UnionMatrix(Matrix):
 def __init__(self,A,B):
  assert A.n==B.n and A.bits==B.bits and A.B is B.B and A.floors==B.floors
  self.P=A.P;self.B=A.B;self.bits=A.bits;self.S=A.S;self.n=A.n;self.source=(A.source,B.source);self.old=A.old;self.floors=A.floors.copy();self.valid=False;self.cells=0
  X={UColumn(c.kind,c.offset):(A,i)for i,c in enumerate(A.columns)}
  for j,c in enumerate(B.columns):
   k=UColumn(3 if c.kind==1 else c.kind,c.offset)
   if k in X:
    m,i=X[k];assert np.array_equal(m.lo[:,i],B.lo[:,j])and np.array_equal(m.hi[:,i],B.hi[:,j])
   else:X[k]=(B,j)
  self.columns=tuple(sorted(X));self.k=len(X);self.cells=2*self.n*self.k+self.n;self.B.take(self.cells)
  self.lo=np.empty((self.n,self.k),dtype='<i8');self.hi=np.empty_like(self.lo)
  for i,k in enumerate(self.columns):
   M,j=X[k];self.lo[:,i]=M.lo[:,j];self.hi[:,i]=M.hi[:,j]
  self.valid=True
def main():
 t=time.monotonic();names=['phase446_segment_pointer.private.jsonl','phase450_fragment_origin_pointer.private.jsonl'];Z=[Path(p).read_bytes()for p in names];sha=[hashlib.sha256(x).hexdigest()for x in Z]
 R=[list(map(json.loads,x.splitlines()))for x in Z];assert R[0][0]==R[1][0]
 for a,b in zip(R[0][1:],R[1][1:]):assert {k:v for k,v in a.items()if k!='anchors'}=={k:v for k,v in b.items()if k!='anchors'}
 mx=max(max(r['lengths'])for r in R[0][1:]);mb=max(max(a.bit_length(),b.bit_length())for a,b in (q['reserve_floor']for q in R[0][1:]));del R;P,Q=[Packet(p,owner_certified=True)for p in names];avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024;L=Budget(sys.maxsize,avail//8,4*(mb+2*P.bits+max(mx,P.frames).bit_length()+64),360);X=acquire(P,L,detached=True,owner_certified=True);Y=acquire(Q,L,detached=True,owner_certified=True);old=hashlib.sha256(Path('phase442_joint_portable.private.bin').read_bytes()+Path('phase445_natural_segment_birth.cp.private.bin').read_bytes()+Path('phase449_fragment_query_origin.cp.private.bin').read_bytes()).hexdigest();A=Matrix(P,L,roster(X),44,sha[0],old,owner_certified=True);B=Matrix(Q,L,roster(Y),44,sha[1],old,owner_certified=True)
 M=UnionMatrix(A,B);A.close();B.close();N=NativeGradient('./librelative_pointer_matrix.so');idx={c:i for i,c in enumerate(M.columns)};init=tuple((idx[c],w)for c,w in DualOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes()).row)
 def price(row):
  z=DualOverlay(row).wire();return z,8*len(blob(z))if z else 0
 def floor(S):return min((price(((c,1),))[1]for c in S if c.kind),default=0)
 with Solver(M,N,tuple(range(M.k)),24,price,floor,floor(M.columns),owner_certified=True)as Z:
  Q=Z.run(init);p=Q['best'];S=1<<24;r=dict(rows=[dict(kind=M.columns[k].kind,offset=M.columns[k].offset,ticket=w)for k,w in p.row],cp_bytes=len(p.cp),fee_bits=p.fee,raw_gain=[v/S for v in p.raw],paid_gain=[v/S for v in p.paid],all_rate_raw_upper=None if Q['raw_upper']is None else Q['raw_upper']/S,rounds=Q['rounds'],points=Q['points'],reason=Q['reason']);Path('phase452_joint.cp.private.bin').write_bytes(p.cp)
 assert [hashlib.sha256(Path(p).read_bytes()).hexdigest()for p in names]==sha
 O=dict(scope='actual complete two query-origin proper fragment-index transport banks and shared detached support, same target/old geometry, full code existing single provider unchanged; exact all-column U and finite paid structural proposals, source only',frames=M.n,columns=M.k,byte_origin=sum(c.kind==1 for c in M.columns),fragment_origin=sum(c.kind==3 for c in M.columns),detached=sum(c.kind==2 for c in M.columns),source_sha=sha,best=r,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,receipt=L.receipt());M.close();Path('phase452_joint_fragment_providers.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
