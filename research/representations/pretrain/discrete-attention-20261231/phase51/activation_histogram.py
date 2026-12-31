"""Exact histogram sufficient statistic for tied binary amplitude edits.

For actual event likelihood ratios r_t, a packed activation mask M scores
prod_r r^popcount(M & classmask[r]). Supports arbitrary positive rational
ratios, current amplitudes and reserve. Named integer-limb work estimate
chooses packed or sparse reference; not a universal measured execution model.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
import sys,math
from packed_feature_selector import indices
class Histogram:
 def __init__(self,values):
  self.values=tuple(values);self.groups=defaultdict(int)
  for i,v in enumerate(self.values):self.groups[v]|=1<<i
  self.groups=dict(self.groups)
 def sparse(self,M):
  return Counter(self.values[i]for i in indices(M))
 def packed(self,M):
  return {v:c for v,G in self.groups.items()if (c:=(G&M).bit_count())}
 def choose(self,M):
  L=sys.int_info.bits_per_digit;w=(M.bit_length()+L-1)//L
  active=M.bit_count()
  # Three big-int mask operations per sparse bit in reference indices,
  # one AND plus one population scan per packed group. Include lookup/loop
  # unit work; exact named estimate, not inferred timing.
  direct=active*(3*w+2)
  group=sum(2*min(w,(G.bit_length()+L-1)//L)+2 for G in self.groups.values())
  return ('packed'if group<direct else'sparse'),dict(direct_named_bound=direct,packed_named_bound=group)
 def hist(self,M):
  method,c=self.choose(M);H=self.packed(M)if method=='packed'else self.sparse(M)
  return H,dict(method=method,groups=len(self.groups),active=M.bit_count(),**c)
def ratio(H):return math.prod(r**n for r,n in H.items())
def control():
 from random import Random
 rnd=Random(0);checks=0
 for n in range(1,30):
  V=[F(rnd.randrange(1,5),rnd.randrange(1,5))for i in range(n)];C=Histogram(V)
  for j in range(15):
   M=rnd.randrange(1<<n);a=C.sparse(M);b=C.packed(M);z,r=C.hist(M)
   assert a==b==z and ratio(a)==math.prod(V[i]for i in indices(M));checks+=1
 # Actual dense repeated exact signature control; no physical claim.
 C=Histogram([F(2,3),F(5,4)]*10000);M=(1<<20000)-1;H,r=C.hist(M)
 return dict(exact_controls=checks,dense=r)
if __name__=='__main__':
 import json;print(json.dumps(control()))
