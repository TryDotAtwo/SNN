"""Full RNS5 raw-query fragment operation and mixed raw/segment response
copy with learned positional transports. Actual old shadow state is
advanced once through observed raw symbols. Complete typed descriptor,
all local state resets at physical frame boundary.
"""
from phase453_natural_segment_reader import NaturalSegmentOnline
from phase416_raw_gate_reader import KReader
from raw_fragment_query_reader import Frame
from causal_native_package import Reader,blob,finish
from fractions import Fraction as F
class NaturalFull:
 def __init__(self,P,g,sc,h,ptr,seg,segptr,qfc,limits):
  self.base=NaturalSegmentOnline(P,g,sc,h,ptr,seg,segptr,limits);self.qfc=qfc;R=Reader(qfc);assert R.raw(4)==b'QFC1';v=F(R.uint(),R.uint());assert 0<v<1;finish(R,qfc);K=len(P.M.h);assert K==3;G=self.base.old.gate;mr=max([G.default.get(1,F(0))]+[r for (j,k),r in G.over.items()if j==1]);assert mr<1;floor=(1-mr)*P.M.h[1]
  self.frame=Frame(limits,self.base,K,(self.base.delimiter.raw[0],),(0,),(0,v,0),(0,floor,0),mode='trie',owner_certified=True,verify=True,phase=lambda x:x.P.phase,at_boundary=lambda x:x.P.reset_boundary())
 @property
 def P(self):return self.base.P
 def probability(self,y):return self.frame.probability(y)
 def law(self):return self.frame.law()
 def observe(self,y):return self.frame.observe(y)
 def snapshot(self):
  assert self.frame.reset_boundary();B=self.base
  return b'RNS5'+blob(B.P.snapshot())+blob(B.gcp)+blob(B.scp)+blob(B.hw)+blob(B.ptrcp)+blob(B.segcp)+blob(B.segptrcp)+blob(self.qfc)
 @classmethod
 def read(cls,z,limits):
  R=Reader(z);assert R.raw(4)==b'RNS5';P=KReader.restore(R.blob());g,s,h,p,b,c,q=(R.blob()for _ in range(7));M=cls(P,g,s,h,p,b,c,q,limits);finish(R,M.snapshot());return M
