"""Source-only actual PDA1/BAS1 structure/equivalence and prefix prior audit.
No raw event/data input. Common frozen CGM semantics from actual decoder."""
from pathlib import Path
from hashlib import sha256
from itertools import combinations
from fractions import Fraction as F
from functools import lru_cache
import sys,json,time
import shared_decode as C
from predictive_dfa_deploy import parse_module
from bayes_structure_equiv import View,equivalent
from bayes_structure_mix import prefix_prior,Posterior

class PDA:
 def __init__(self,ac,module):
  self.ac=ac;self.K=len(ac["go"])+1;self.e,self.f=parse_module(module,self.K)
  self.A=256;self.start=(self.K-1,0)
 def step(self,s,y):
  q,z=s;return int(self.ac["go"][self.ac["root"]if q==self.K-1 else q,y]),self.f[z][y]
 def head(self,s):return s
 @lru_cache(None)
 def brow(self,q):
  z=self.ac["bos"]if q==self.K-1 else self.ac["oq"][self.ac["out"][q]]
  return tuple(F(x,2**64)*F(2)**self.e[q]for x in C.numerators(bytes(z)))
 def beta(self,r):return self.brow(r[0])

def report(base,modules):
 t=time.perf_counter();r,G=C.parse(base);ac,stats=C.compile_ac(r,G)
 m=[PDA(ac,x)for x in modules];w,_=prefix_prior(modules)
 res=[]
 for i,j in combinations(range(len(m)),2):
  a,b=View(m[i]),View(m[j]);bound=m[i].K*len(m[i].f)*len(m[j].f)
  # Source-only proof work equal one complete Cartesian control adjacency
  # pass; unresolved is not equality and not a model-selection result.
  budget=bound*256
  z=equivalent(a,b,max_units=budget,max_pairs=bound)
  if z["status"]=="different":
   h,y=z["history"],z["byte"];p=a.conditional(h)[y];q=b.conditional(h)[y];assert p!=q
   z.update(history_hex=bytes(h).hex(),byte=y,probs=[str(p),str(q)],conditional_ratio=str(p/q));del z["history"]
  res.append(dict(pair=[i,j],budget=budget,**z))
 return dict(base_sha=sha256(base).hexdigest(),base_bytes=len(base),base_contexts=m[0].K,state_counts=[len(z.f)for z in m],module_sha=[sha256(x).hexdigest()for x in modules],module_bytes=list(map(len,modules)),relative_prior_exponents_bits=[8*(len(x)-min(map(len,modules)))for x in modules],code_prior=[str(x)for x in w],tests=res,seconds=time.perf_counter()-t,scope="source only; conditional frozen library prior, not pre-data FIT posterior")
if __name__=="__main__":
 b=Path(sys.argv[1]).read_bytes();m=[Path(p).read_bytes()for p in sys.argv[2:]]
 print(json.dumps(report(b,m),sort_keys=True))
