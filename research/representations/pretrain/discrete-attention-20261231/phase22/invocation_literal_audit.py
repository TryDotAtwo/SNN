"""FIT-only unrestricted endpoint literal upper bound; no conditional scoring."""
import math,json,time
from collections import Counter,defaultdict
from invocation_train import *
from gsm_arithmetic_deploy import unpackbase
def go():
 t=time.perf_counter();F=Native.load(open('learned_native_fst.bin','rb').read());D,V=read();B,o=unpackbase(open('invocation_base.bin','rb').read())
 T=Counter()
 for d in D:
  for p,e,w,g,h,c in expression_rows(d,F):
   for i in range(1,len(c)+1):T[c[-i:]]+=1
 T=sorted(k for k,n in T.items() if n>=2);tr=trigger_tree(T);Dhit=[defaultdict(float) for x in T];C=[[]for x in T]
 for d in D:
  L,_=base_arrays(d,B);p=d.find(F.left)
  while p>=0:
   p+=len(F.left);ids=matches(tr,d,p)
   if ids and p<len(d) and LEX.search(d[:p]):
    e=d.find(F.bound,p)
    if e>=0:
     e+=len(F.bound);raw=d[p:e];sur=-float(L[e]-L[p])
     for i in ids:Dhit[i][raw]+=sur
    else:
     raw=d[p:];sur=-float(L[-1]-L[p])
     for i in ids:C[i].append((raw,sur))
   p=d.find(F.left,p-len(F.left)+1)
 upper=0.;best=None;count=0
 for i,s in enumerate(T):
  for raw,u in Dhit[i].items():
   cost=(4+len(field(s))+len(field(raw))+1)*8*math.log(2)
   u+=sum(v for r,v in C[i] if raw.startswith(r));net=u-cost;count+=1
   if net>upper:upper=net;best=(s.hex(),len(raw),u,cost)
 # Unknown literal can only contribute matching censored tails, no positive complete hits.
 unknown=max([sum(v for r,v in x) for x in C]+[0.])
 result=dict(candidate_pairs=count,max_priced_upper=upper,witness_metadata=best,unknown_literal_upper=unknown,selected_native_net=json.load(open('invocation_freeze.json'))['winner']['net'],seconds=time.perf_counter()-t,scope='all repeated trigger suffixes, all actual first-bound literal strings regardless learned shape, compatible censored tails, no conditional re-eval; upper not actual best fit')
 open('invocation_literal_audit.json','w').write(json.dumps(result,indent=2));print(result)
if __name__=='__main__':go()
