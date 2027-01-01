"""Contextual RSQ1 proper fragment-index pointer operation.
Uses frozen nonempty raw fragment geometry of enclosing RSB1 owner;
BOP1 is order-preserving raw-origin to last preceding fragment start
(clamped to first), BDP1 no-query earlier fields uniform fragments.
No target metadata. Invalid shifts fallback whole uniform segment.
"""
from raw_pointer_overlay import Overlay,zig,unzig
from relative_pointer_matrix import Column
from causal_native_package import Reader,blob,finish
from recovered_source_base import u
from fractions import Fraction as F
class SegmentOverlay(Overlay):
 def wire(self):
  if self.row==((Column(0,0),1),):return b''
  p=b'BOP1'if any(c.kind==1 for c,w in self.row)else b'';d=b'BDP1'if any(c.kind==2 for c,w in self.row)else b''
  return b'RSQ1'+blob(p)+blob(d)+u(len(self.row))+b''.join(bytes((c.kind,))+u(zig(c.offset))+u(w)for c,w in self.row)
 @classmethod
 def read(cls,z):
  if not z:return cls(((Column(0,0),1),))
  R=Reader(z);assert R.raw(4)==b'RSQ1';p,d=R.blob(),R.blob();row=tuple((Column(R.raw(1)[0],unzig(R.uint())),R.uint())for _ in range(R.uint()));Q=cls(row);finish(R,Q.wire());return Q
 def fragment_starts(self,counts,anchors):
  assert len(counts)>=2 and all(type(n)is int and n>=0 for n in counts);N=sum(counts);assert N>0;D=sum(counts[:-1]);T=sum(w for c,w in self.row);U=F(0);A={}
  def add(f,j,p):A[f,j]=A.get((f,j),F(0))+p
  assert not anchors or sum(p for f,j,p in anchors)==1
  for c,w in self.row:
   r=F(w,T)
   if c.kind==0:U+=r;continue
   if c.kind==1:
    v=F(0)
    for f,j,p in anchors:
     assert 0<=f<len(counts)-1 and 0<=j<counts[f]and p>0;q=j+c.offset
     if 0<=q<counts[f]:v+=p;add(f,q,r*p)
    U+=r*(1-v)
   elif not D:U+=r
   else:
    v=0
    for f,n in enumerate(counts[:-1]):
     for j in range(n):
      q=j+c.offset
      if 0<=q<n:v+=1;add(f,q,r/D)
    U+=r*(1-F(v,D))
  assert U+sum(A.values())==1
  return U/N,A

class FragmentOriginOverlay(SegmentOverlay):
 """Actual FOP1 provider: retained physical matches of observed query
 fragment under learned QFC1 old/literal posterior; same fragment IDs."""
 def wire(self):
  if self.row==((Column(0,0),1),):return b''
  p=b'FOP1'if any(c.kind==1 for c,w in self.row)else b'';d=b'BDP1'if any(c.kind==2 for c,w in self.row)else b''
  return b'RFQ1'+blob(p)+blob(d)+u(len(self.row))+b''.join(bytes((c.kind,))+u(zig(c.offset))+u(w)for c,w in self.row)
 @classmethod
 def read(cls,z):
  if not z:return cls(((Column(0,0),1),))
  R=Reader(z);assert R.raw(4)==b'RFQ1';p,d=R.blob(),R.blob();row=tuple((Column(R.raw(1)[0],unzig(R.uint())),R.uint())for _ in range(R.uint()));Q=cls(row);finish(R,Q.wire());return Q
