"""Exact global mandatory distinct fragment byte sum for every observed delimiter."""
from collections import defaultdict
from functional_support_learner import value
def bounds(pairs):
 U=set(tuple(y)for _,y in pairs)
 W=sum(len(value(y))for y in U)
 coverage=defaultdict(int);extras=defaultdict(set)
 for y in U:
  b=len(value(y));pos=defaultdict(list)
  for i,t in enumerate(y):pos[t].append(i)
  for d,J in pos.items():
   coverage[d]+=b;a=0
   for j in [*J,len(y)]:
    z=y[a:j];a=j+1
    if z not in U:extras[d].add(z)
 return {d:W-coverage[d]+sum(len(value(z))for z in extras[d])+1 for d in coverage} # one STOP
if __name__=='__main__':
 import json,time,resource
 P=[]
 with open('cogs_official_train.tsv',encoding='utf-8')as f:
  for l in f:
   x,y,*_=l.rstrip('\n').split('\t');P.append((tuple(x.split()),tuple(y.split())))
 start=time.perf_counter();A=bounds(P)
 print(json.dumps(dict(menu=len(A),bounds=sorted(A.items(),key=lambda t:t[1]),seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
