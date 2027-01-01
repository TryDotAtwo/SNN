"""Exact natural mixed raw + learned fragment-index donor model.
One old raw observe per actual symbol. Prior old reserve and two
proper finite donor branches are normalized jointly; raw common-prefix
STOP and segment endpoint STOP independent. No target positions.
"""
from phase442_natural_pointer_reader import NaturalPointerOnline
from phase416_raw_gate_reader import KReader
from raw_segment_pointer_overlay import SegmentOverlay
from raw_segmented_donor import Delimiter,Field,Policy,Plan as SegmentPlan
from causal_native_package import Reader,blob,finish
from fractions import Fraction as F
from collections import defaultdict
from bisect import bisect_right

class MultiSpan:
 def __init__(self,old,raw,seg,plan,a,b,c):
  assert a>0 and b>0 and c>0 and a+b+c==1
  self.old=old;self.raw=raw;self.seg=seg;self.plan=plan;self.a=a;self.b=b;self.c=c;self.valid=True;self.pending=None
 def close(self):
  self.valid=False;self.pending=None
  for x in (self.raw,self.seg,self.plan):
   if x is not None:x.close()
  self.raw=self.seg=self.plan=None
 def _segrow(self):
  if self.seg is None:return F(0),{}
  a,R=self.seg.row();n=self.seg.mass;assert n>0 and a+sum(p for y,p in R)==n
  return a/n,{y:p/n for y,p in R}
 def prepare(self,y):
  assert self.valid
  if self.pending is not None and self.pending[0]==y:return self.pending
  p=self.old.probability(y);q=self.raw.probability(y)if self.raw is not None else F(0);a,R=self._segrow();r=a if y==256 else R.get(y,F(0));z=self.a*p+self.b*q+self.c*r;assert z>0
  self.pending=(y,p,z,self.a*p/z,self.b*q/z,self.c*r/z);return self.pending
 def probability(self,y):return self.prepare(y)[2]
 def law(self):
  assert self.valid;self.pending=None;B=self.old.law();R=self.raw.law()if self.raw is not None else (F(0),)*257;a,D=self._segrow();P=tuple(self.a*B[y]+self.b*R[y]+self.c*(a if y==256 else D.get(y,F(0)))for y in range(257));assert sum(P)==1 and min(P)>0;return P
 def observe(self,y):
  _,p,z,a,b,c=self.prepare(y)
  try:
   assert self.old.observe(y)==p
   if self.raw is not None:
    self.raw.commit(y)
    if y==256 or not b:self.raw.close();self.raw=None
   if self.seg is not None:
    if y==256 or not c:self.seg.close();self.seg=None
    else:
     V=self.seg.advance(y);self.seg.close();self.seg=V
   self.a,self.b,self.c=a,b,c;self.pending=None
   return z
  except BaseException:self.close();raise

class NaturalSegmentOnline(NaturalPointerOnline):
 def __init__(self,P,g,sc,h,rawptr,seg,segptr,limits):
  R=Reader(seg);assert R.raw(4)==b'RSB1';d=R.uint();self.hseg=F(R.uint(),R.uint());self.theta=F(R.uint(),R.uint());assert 0<self.hseg<1 and 0<self.theta<1 and d<=255;self.delimiter=Delimiter(bytes((d,)));self.segcp=seg;self.segptrcp=segptr;self.segptr=SegmentOverlay.read(segptr);finish(R,seg)
  super().__init__(P,g,sc,h,rawptr,limits)
 def _start(self):
  super()._start();j=self.P.phase;alpha=self.rates.get(j,F(0))
  if not alpha or self.span is None:return
  Fd=tuple(Field.build(w,self.delimiter,(),self.limits,owner_certified=True)for w in self.prior);counts=tuple(len(f.fragments)for f in Fd)
  if not sum(counts):return # declared whole existing raw donor fallback
  V=defaultdict(F)
  for f,p,z in self.last_anchor:
   if not counts[f]:continue
   k=max(0,bisect_right(Fd[f].starts,p)-1);V[f,k]+=z
  total=sum(V.values(),F(0));A=tuple((f,j,p/total)for (f,j),p in sorted(V.items()))if total else ()
  U,B=self.segptr.fragment_starts(counts,A);weights=tuple(tuple(U+B.get((f,i),F(0))for i in range(n))for f,n in enumerate(counts));plan=SegmentPlan(Policy.unit((),(),self.hseg),Fd,(),self.limits,weights=weights,owner_certified=True);assert plan.Z==1;S=plan.cursor()
  oldspan=self.span;assert oldspan.C is not None and oldspan.a==1-alpha;raw=oldspan.C;oldspan.C=None;oldspan.close()
  self.span=MultiSpan(self.old,raw,S,plan,1-alpha,alpha*(1-self.theta),alpha*self.theta)
 def snapshot(self):
  assert self.valid and self.P.reset_boundary()and not self.prior and not self.raw and self.span is None and not self.origin and not self.anchors
  return b'RNS4'+blob(self.P.snapshot())+blob(self.gcp)+blob(self.scp)+blob(self.hw)+blob(self.ptrcp)+blob(self.segcp)+blob(self.segptrcp)
 @classmethod
 def read(cls,z,limits):
  R=Reader(z);assert R.raw(4)==b'RNS4';P=KReader.restore(R.blob());g,s,h,p,b,c=(R.blob()for _ in range(6));Q=cls(P,g,s,h,p,b,c,limits);finish(R,Q.snapshot());return Q
