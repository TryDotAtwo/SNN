"""RNS2 exact full natural raw model with learned common-prefix STOP.
Same PPM/JLG and prior uniform start measure, actual RHV1 physical
hazard operation. Only observed bytes determine subsequent hazard.
"""
from phase433_natural_raw_reader import NaturalOnline
from phase416_raw_gate_reader import KReader
from raw_prefix_hazard import Hazard as DecodedHazard
from raw_substring_donor import Snapshot,Plan,Reader as SpanReader
from raw_substring_dynamic_hazard import Suffix,factory
from causal_native_package import Reader,blob,finish
from fractions import Fraction as F

class NaturalHazardOnline(NaturalOnline):
 def __init__(self,P,g,sc,hw,limits):
  self.hw=hw;super().__init__(P,g,sc,limits)
 def _start(self):
  self._close();assert self.P.phase==len(self.prior);j=self.P.phase;r=self.rates.get(j,F(0));self.raw=bytearray()
  if r and self.prior:
   h=DecodedHazard(self.hw,self.P.M.h[j]);start=h.start if h.start is not None else h.default;rows=tuple(sorted(h.rows.items(),key=lambda x:(-len(x[0]),x[0])));H=Suffix(h.default,start,rows).controller();self.snapshot0=Snapshot(self.limits,tuple(self.prior),owner_certified=True);self.plan=Plan.uniform_plan(self.snapshot0,owner_certified=True);self.span=SpanReader(self.old,self.snapshot0,self.plan,H.rate(H.initial),r,cursor_factory=factory(H),owner_certified=True,check_observe=True)
 def snapshot(self):
  assert self.valid and self.P.reset_boundary()and not self.prior and not self.raw and self.span is None
  return b'RNS2'+blob(self.P.snapshot())+blob(self.gcp)+blob(self.scp)+blob(self.hw)
 @classmethod
 def read(cls,z,limits):
  R=Reader(z);assert R.raw(4)==b'RNS2';P=KReader.restore(R.blob());g=R.blob();s=R.blob();h=R.blob();Q=cls(P,g,s,h,limits);finish(R,Q.snapshot());return Q
