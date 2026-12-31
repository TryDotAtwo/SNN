"""Provable lower bound and source-derived cost preflight for learned output charts."""
from collections import defaultdict
from functional_support_learner import value
from learned_output_coordinates import split
def absent_bound(pairs):
 Y=set(tuple(y)for _,y in pairs)
 total=0;covered=defaultdict(int)
 for y in Y:
  v=len(value(y));total+=v
  for d in set(y):covered[d]+=v
 return {d:total-b for d,b in covered.items()},total
def refined_bound(pairs,d):
 # Pool may share operators, so count each distinct value globally only once.
 V=set();slots=0
 for x,y in pairs:
  z=split(y,d);V.update(z);slots+=len(z)
 return sum(map(lambda v:len(value(v)),V)),slots,len(V)
if __name__=='__main__':
 import json,time
 P=[]
 with open('cogs_official_train.tsv',encoding='utf-8')as f:
  for l in f:
   x,y,*_=l.rstrip('\n').split('\t');P.append((tuple(x.split()),tuple(y.split())))
 start=time.perf_counter();A,total=absent_bound(P);B=3951072
 R=[(d,v)for d,v in A.items()if v<=B]
 print(json.dumps(dict(distinct_outputs=len(set(y for x,y in P)),absent_total=total,menu=len(A),surviving=len(R),lowest=sorted(R,key=lambda z:z[1])[:25],seconds=time.perf_counter()-start)))
