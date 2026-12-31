"""Constructed exact comparator timing; no real corpus access.
Restore root scan_protocol.Nearest and native_nearest.py/.cpp in PYTHONPATH."""
import time,random,json,resource
from scan_protocol import Nearest
from native_nearest import NativeNearest,compile_native
def run():
 r=random.Random(413);L={}
 while len(L)<10000:
  n=r.randrange(5,15);x=tuple(r.randrange(12)for _ in range(n));L.setdefault(x,len(L))
 keys=list(L);Q=[]
 for i in range(120):
  if i<80:
   x=list(r.choice(keys));x[r.randrange(len(x))]=r.randrange(12)
   if i%3==0:x.insert(r.randrange(len(x)+1),r.randrange(12))
   if i%5==0:x.pop(r.randrange(len(x)))
   Q.append(tuple(x))
  else:Q.append(tuple(r.randrange(14)for _ in range(r.randrange(5,17))))
 t=time.perf_counter();A=Nearest(L);a_setup=time.perf_counter()-t;t=time.perf_counter();P=[A.decode(q)for q in Q];a_query=time.perf_counter()-t
 path,c=compile_native(out='./native_nearest_bench_kernel.so');B=NativeNearest(L,library=path);t=time.perf_counter();R=[B.decode(q)for q in Q];b_query=time.perf_counter()-t;assert P==R
 X=dict(fixture='constructed random short dictionary / mixed edit and unrelated queries, not actual PCFG',keys=len(L),queries=len(Q),reference_setup=a_setup,reference_query=a_query,reference_full=a_setup+a_query,native_compile=c,native_setup=B.setup['seconds'],native_query=b_query,native_full=c+B.setup['seconds']+b_query,identical_outputs=True,ledger=B.ledger(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 B.close();return X
if __name__=='__main__':print(json.dumps(run(),indent=2))
