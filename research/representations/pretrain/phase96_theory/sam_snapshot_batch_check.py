"""Exact snapshot reducer control over constructed terminal interval packets."""
from sam_snapshot_batch import SnapshotBatch,Unresolved
from bisect import bisect_right
from itertools import accumulate
from time import perf_counter
import random,json,resource,sys
def fixture(t,K,intervals,queries,rng):
 # Distinct terminal ranks; nested/disjoint intervals can represent
 # Euler subtrees. No text or real SAM assumptions in this leaf control.
 ranks=list(range(2,2*t+2,2));rng.shuffle(ranks)
 ends=[tuple(i+1 for i,x in enumerate(ranks)if a<=x<b)for a,b in intervals]
 prefix=[tuple(accumulate(x,initial=0))for x in ends]
 states=[(a,b,len(x))for(a,b),x in zip(intervals,ends)]
 recent=[(i+1,ranks[i])for i in range(max(0,t-K),t)]
 expected=[]
 for v,m,r in queries:
  x=ends[v];C=bisect_right(x,m);k=K-r+1
  if t<=64:
   z=sum(min(k,m-e+1)for e in x[:C])
  else:
   f=max(0,m-k+1);n=bisect_right(x,f);z=k*n+(m+1)*(C-n)-(prefix[v][C]-prefix[v][n])
  expected.append((C,z))
 return recent,states,queries,tuple(expected)
def run(lib):
 start=perf_counter();rng=random.Random(483);X=SnapshotBatch(lib);mem=1<<25;cases=[]
 for t,K in ((0,1),(1,1),(23,5),(23,31)):
  n=2*t+4;intervals=[(0,n),(0,1),(n-2,n),(1,n-1)]
  query=[]
  for v in range(len(intervals)):
   for m in range(t+1):
    for r in range(1,K+1):
     if max(0,m-(K-r))>=max(0,t-K):query.append((v,m,r))
  cases.append(("edges",t,K,fixture(t,K,intervals,query,rng)))
 t,K=8192,257
 for dense in (False,True):
  V=64;Q=4096;n=2*t+4
  intervals=[(0,n-(2*j if dense else n-2*(j+1)))for j in range(V)]
  query=[]
  for j in range(Q):
   r=1+rng.randrange(K);m=t-rng.randrange(r+1);query.append((rng.randrange(V),m,r))
  cases.append(("dense"if dense else"sparse",t,K,fixture(t,K,intervals,query,rng)))
 checks=0;routes=[]
 for label,t,K,(R,S,Q,E)in cases:
  z=[]
  for route in ("direct","sorted","wavelet","auto"):
   out,st=X.run(t,K,R,S,Q,mem,30,route);assert out==E;checks+=len(out)
   if route=="auto"or label!="edges":z.append(st)
  routes.append(dict(case=label,t=t,K=K,stats=z))
 # Explicit retained age and named cap refusal.
 try:X.run(10,3,[(8,1),(9,2),(10,3)],[(0,4,10)],[(0,0,1)],mem,30);raise AssertionError("stale snapshot")
 except Unresolved:pass
 try:X.run(10,3,[(8,1),(9,2),(10,3)],[(0,4,3)],[(0,10,1)],1,30);raise AssertionError("payload cap")
 except Unresolved:pass
 # Actual architecture reference composition, one source-only tape.
 from sam_causal import SuffixSAM
 K=9;S0=SuffixSAM(K,K+1,3);sam_checks=0;sam_times=0.
 for byte in b"abacabadabacabaababacababcababcdabacaba":
  S0.append(byte);t=len(S0.raw);req=[]
  for age in range(min(K,t+1)):
   v=S0.suffix(age)
   for c,w in S0.S[v].go.items():
    req.append((w,t-age,age+1))
    if t>age:
     for u in S0.preceding(w,age+1).values():req.append((u,t-age,age+1))
  for w in S0.S[0].go.values():req.append((w,t-1,1))
  q,st=X.sam(S0,t,K,req,mem,30)
  assert q==tuple(S0.snapshot(*a)for a in req)
  sam_checks+=len(req);sam_times+=st["full_seconds"]
 return dict(status="PASS",exact_queries=checks,sam_queries=sam_checks,sam_full_s=sam_times,cases=routes,total_s=perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsam_snapshot_batch.so')))
