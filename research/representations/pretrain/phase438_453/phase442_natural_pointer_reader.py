"""RNS3 exact natural model: learned raw JLG read, common-prefix STOP,
and shared proper query-origin / detached position transport. Prior
anchor collection from observed query and actual old read posterior
only; no target positions enter inference. All raw local writes causal.
"""
from phase439_natural_hazard_reader import NaturalHazardOnline
from phase416_raw_gate_reader import KReader
from raw_prefix_hazard import Hazard as DecodedHazard
from raw_substring_donor import Snapshot,Plan,Reader as SpanReader
from raw_substring_dynamic_hazard import Suffix,factory
from raw_pointer_overlay import Overlay
from causal_native_package import Reader,blob,finish
from fractions import Fraction as F
from collections import defaultdict

class NaturalPointerOnline(NaturalHazardOnline):
 def __init__(self,P,g,sc,h,ptr,limits):
  self.ptr=Overlay.read(ptr);self.ptrcp=ptr;self.linked=any(c.kind==1 for c,w in self.ptr.row)
  self.origin={};self.anchors=defaultdict(dict);self.last_anchor=();self.start_weight=None;self.start_extra=None
  super().__init__(P,g,sc,h,limits)
  assert all(j>=2 and j-1 not in self.rates for j in self.rates)
 def _start(self):
  self._close();assert self.P.phase==len(self.prior);j=self.P.phase;r=self.rates.get(j,F(0));self.raw=bytearray()
  if j==0:self.origin={};self.anchors=defaultdict(dict);self.last_anchor=();self.start_weight=self.start_extra=None
  if r and self.prior:
   h=DecodedHazard(self.hw,self.P.M.h[j]);rows=tuple(sorted(h.rows.items(),key=lambda x:(-len(x[0]),x[0])));H=Suffix(h.default,h.start if h.start is not None else h.default,rows).controller();self.snapshot0=Snapshot(self.limits,tuple(self.prior),owner_certified=True)
   C=self.anchors[j-1];Z=sum(C.values(),F(0));V=tuple((f,p,x/Z)for (f,p),x in sorted(C.items()))if Z else ();self.last_anchor=V;U,A=self.ptr.starts(tuple(self.prior),V);self.start_weight=U;self.start_extra=A
   self.plan=Plan.explicit(self.snapshot0,lambda f,p:U+A.get((f,p),F(0)),owner_certified=True)
   assert self.plan.total==1
   self.span=SpanReader(self.old,self.snapshot0,self.plan,H.rate(H.initial),r,cursor_factory=factory(H),owner_certified=True,check_observe=True)
 def observe(self,y):
  j=self.P.phase;pos=len(self.raw);K=None
  try:
   if self.linked and j not in self.rates:
    # Both the root prior and query are ordinary observed raw input.
    # Capture exact prior selected row before any actual post-y write.
    K=self.old.keys();k=next((v for v in reversed(K)if v in self.origin),None);row=self.origin.get(k);keys,C,n,r=self.old.prepare()
    assert keys==K
    if row:
     n0,D=row;assert n==n0 and C[y]==len(D.get(y,()))
    else:assert n==0
    if j+1 in self.rates and r and row:
     ids=D.get(y,());h=len(ids);p0=self.old.P.probability(y);a=r.numerator;b=r.denominator;Z=b*(n+1)-a*n;v=F(a,1)/(Z*p0+a*h)
     for f,p in ids:
      if f<j:self.anchors[j][f,p]=self.anchors[j].get((f,p),F(0))+v
   z=super().observe(y)
   # On STOP of a true frame do not write into the fresh origin bank.
   if K is not None and not(y==256 and self.P.phase==0):
    for k in K:
     n,D=self.origin.get(k,(0,{}));D.setdefault(y,[]).append((j,pos));self.origin[k]=(n+1,D)
   return z
  except BaseException:self.valid=False;self._close();raise
 def snapshot(self):
  assert self.valid and self.P.reset_boundary()and not self.prior and not self.raw and self.span is None and not self.origin and not self.anchors
  return b'RNS3'+blob(self.P.snapshot())+blob(self.gcp)+blob(self.scp)+blob(self.hw)+blob(self.ptrcp)
 @classmethod
 def read(cls,z,limits):
  R=Reader(z);assert R.raw(4)==b'RNS3';P=KReader.restore(R.blob());g=R.blob();s=R.blob();h=R.blob();p=R.blob();Q=cls(P,g,s,h,p,limits);finish(R,Q.snapshot());return Q
