"""Full exact natural raw frame model with trained PPM+JLG1 and proper
geometric uniform substring donor. Span engine is generic RPT start
distribution implementation, not task-specific offsets. At true frame
reset no retained local memory. Explicit resource contract.
"""
from fractions import Fraction as F
from collections import Counter
from phase416_raw_gate_reader import Online,KReader,direct_state
from causal_native_package import Reader as Wire,blob,finish
from recovered_source_base import u
from raw_substring_donor import Snapshot,Plan,Reader as SpanReader

def substring_rates(z,K):
 R=Wire(z);assert R.raw(4)==b'JSC1';D={}
 for _ in range(R.uint()):
  j=R.uint();a,b=R.uint(),R.uint();assert j<K and j not in D and 0<a<b;D[j]=F(a,b)
 finish(R,z);return D
class NaturalOnline:
 def __init__(self,P,g,sc,limits):
  K=len(P.M.h);d=b'JFD1'+blob(P.M.wire())+u(K)+bytes(K);s=direct_state([False]*K,[Counter()for _ in range(K)])
  self.old=Online(P,d,s,g);self.gcp=g;self.scp=sc;self.rates=substring_rates(sc,K);self.limits=limits;self.prior=[];self.raw=bytearray();self.span=self.plan=self.snapshot0=None;self.valid=True;assert P.reset_boundary();self._start()
 @property
 def P(self):return self.old.P
 def _close(self):
  for z in (self.span,self.plan,self.snapshot0):
   if z is not None:z.close()
  self.span=self.plan=self.snapshot0=None
 def _start(self):
  self._close();assert self.P.phase==len(self.prior);j=self.P.phase;r=self.rates.get(j,F(0));self.raw=bytearray()
  if r and self.prior:
   self.snapshot0=Snapshot(self.limits,tuple(self.prior),owner_certified=True);self.plan=Plan.uniform_plan(self.snapshot0,owner_certified=True);self.span=SpanReader(self.old,self.snapshot0,self.plan,self.P.M.h[j],r,owner_certified=True,check_observe=True)
 def probability(self,y):assert self.valid;return self.span.probability(y)if self.span is not None else self.old.probability(y)
 def law(self):assert self.valid;return self.span.law()if self.span is not None else self.old.law()
 def observe(self,y):
  assert self.valid
  try:
   p=self.span.observe(y)if self.span is not None else self.old.observe(y)
   if y==256:
    self.prior.append(bytes(self.raw))
    if self.P.phase==0:self.prior=[]
    self._start()
   else:self.raw.append(y)
   return p
  except BaseException:self.valid=False;self._close();raise
 def snapshot(self):
  assert self.valid and self.P.reset_boundary()and not self.prior and not self.raw and self.span is None
  return b'RNS1'+blob(self.P.snapshot())+blob(self.gcp)+blob(self.scp)
 @classmethod
 def read(cls,z,limits):
  R=Wire(z);assert R.raw(4)==b'RNS1';P=KReader.restore(R.blob());g=R.blob();s=R.blob();Q=cls(P,g,s,limits);finish(R,Q.snapshot());return Q
