"""Optional integration with the project's frozen GSM arithmetic causal law. Input uses docload bytes, not the annotated field format. A producer becomes addressable ONLY AFTER a matching complete native arithmetic prediction and its complete suffix have actually been observed. No source is initialized from the future/current desired answer. Noninteger renderings, literal/memoized rules, incorrect hypotheses and right-censored predictions are excluded as producers. The arithmetic model itself still contributes on every byte, even when no past number exists."""
import math
from gsm_arithmetic_deploy import LM
from gsm_raw_arithmetic import OPS
from fractions import Fraction
COMPUTE=frozenset(('add','sub','rsub','mul','div','rdiv'))
from pretrain_value_run_law import DIG
def logadd(a,b):
 if a==-math.inf:return b
 if b==-math.inf:return a
 m=max(a,b);return m+math.log1p(math.exp(-abs(a-b)))
class ValueLM(LM):
 def __init__(self,B,order,rules,dc=None):
  self.dc=dc if dc is not None else {k:sum(c.get(x,0) for x in DIG) for k,(_,_,c) in B.items()}
  super().__init__(B,order,rules)
 def reset(self):
  super().reset();self.prospective=None;self.prospective_tag=None;self.ready=None;self.ready_tag=None
 def addgap(self,c):
  was=self.pending is not None
  super().addgap(c)
  if not was and self.pending is not None:
   op=self.pair[2];suf,oid,g,v=self.rules[op,bytes(self.gap)]
   end=len(self.pending)-len(suf);val=self.pending[:end]
   self.prospective=val if oid<len(OPS) and OPS[oid] in COMPUTE and val and all(x in DIG for x in val) else None
   self.prospective_tag=(OPS[oid],Fraction(val.decode()) not in self.pair[:2]) if self.prospective is not None else None
 def observe(self,c):
  # Existing pending may complete and a new one start in the same observe.
  # Save old candidate first; reset tag before lex creates the new candidate.
  self.ready=None;self.ready_tag=None
  if self.pending is not None and self.at+1==len(self.pending):
   if self.good and c==self.pending[self.at]:self.ready=self.prospective;self.ready_tag=self.prospective_tag
   self.prospective=None;self.prospective_tag=None
  return super().observe(c)
 def logclass(self,on):
  # Separate nondigit probability avoids cancellation 1−p for small escape.
  key=(0,0);n,z,C=self.B[key];count=self.dc[key] if on else n-self.dc[key]
  p=(count+(5 if on else 123))/(n+128)
  for m in range(1,self.k+1):
   key=m,self.h&((1<<(8*m))-1);u=self.B.get(key)
   if u:
    n,z,C=u;count=self.dc[key] if on else n-self.dc[key];p=(count+z*p)/(n+z)
  if self.pending is None or not self.good:return math.log(p)
  a=math.log(self.g);b=math.log1p(-self.g)+self.logbase;target=(self.pending[self.at] in DIG)
  return logadd(a if target==on else -math.inf,b+math.log(p))-logadd(a,b)
def collect(docs,lm):
 for doc in docs:
  lm.reset();raw=[];ops=[];rows=[];end=0;digit=False;L=0.;G=0.;mom=[]
  for t,x in enumerate(doc):
   isd=x in DIG
   if isd and not digit:
    start=t;hist=tuple(reversed(raw));sources=tuple(reversed(ops));gap=doc[end:t]
    lp=-lm.logclass(True);digit=True
   if not isd and digit:
    y=doc[start:t];rows.append((gap,y,True,lp+lm.logclass(False),hist,sources));raw.append(y);end=t;digit=False
   p,q=lm.observe(x);L+=p;G+=q
   if isd:lp+=p
   if lm.ready is not None:ops.append(lm.ready);mom.append((t+1,lm.ready,lm.ready_tag))
  if digit:rows.append((gap,doc[start:],False,lp,hist,sources))
  yield rows,L,G,mom
