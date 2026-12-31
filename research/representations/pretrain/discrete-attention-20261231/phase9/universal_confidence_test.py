"""Independent exact polynomial integration of the two-expert universal law on small documents.
Works with positive rational observations and arbitrary fixed per-step alternate probabilities.
"""
from fractions import Fraction as F
import itertools,math,random
from universal_confidence import Guard
def reference(ps,bs):
 c=[F(1)]
 for p,b in zip(ps,bs):
  g=[F() for _ in range(len(c)+1)]
  for i,v in enumerate(c):g[i]+=v*p;g[i+1]+=v*(b-p)
  c=g
 slab=sum((v/F(i+1) for i,v in enumerate(c)),F());pure=math.prod(ps);return slab,(pure+slab)/2
def run():
 N=0;maxerr=0.;S=[F(1,4),F(1,2),F(3,4)];U=F(1,4)
 for n in range(7):
  for ps in itertools.product(S,repeat=n):
   bs=[U]*n;est=Guard()
   for p,b in zip(ps,bs):est.observe(float(p),float(b))
   slab,gu=reference(ps,bs);err=max(abs(est.logs-math.log(float(slab))),abs(est.logq-math.log(float(gu))))
   assert err<3.e-13;maxerr=max(maxerr,err);N+=1
 return {'n_exact_doc_cases':N,'max_log_error':maxerr,'scope':'length 0..6, observations in {1/4,1/2,3/4}, alternate uniform(4)'}
if __name__=='__main__':print(run())
