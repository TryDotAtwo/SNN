"""Independent exact KAT1 causal donor/online/offline same-wire control."""
from semantic_context_online import OnlineKAT,ExactKAT,F,Unresolved,ContextAttention
from semantic_context_copy import RankBank
from semantic_shared_renewal_io import Prepared
from raw_lexical_odds import put
from time import perf_counter
import random,json,resource,sys
def exact(z):m,e=z;return F(m)*F(2)**e
def inside(x,z):return exact(z[0])<=x<=exact(z[1])
def overlap(a,b):
 def cmp(x,y):
  m,e=x;n,f=y
  if not m or not n:return (bool(m)>bool(n))-(bool(m)<bool(n))
  return (e>f)-(e<f)if e!=f else (m>n)-(m<n)
 return cmp(a[0],b[1])<=0 and cmp(b[0],a[1])<=0
def mk(d,cap,K,a,b):
 z=b'PPM2'+put(d)+put(cap);return b'AIPC'+put(len(z))+z+put(K)+put(a)+put(b)
def run(lib,offlib):
 t=perf_counter();n=rows=gcert=0;offline=0
 fixtures=[(b'ababcababaacabababaaaababa',2,60,5,3,17),(b'abaaabxyab',0,1200,1,1,((1<<64)-1)),(b'abcabcab',2,1200,4,100,7)]
 for w,d0,cap,K,d,u in fixtures:
  B=mk(d0,cap,K,3,2);M=ContextAttention(B,d,u);cp=M.wire();H=len(w)+1;mem=1<<25;last=None
  for route in ('indexed','direct'):
   X=OnlineKAT(lib,cp,H,mem,route);E=ExactKAT(cp,mem,30)
   for i,c in enumerate(w):
    for age in range(min(K,i+1)):
     for y in b'abcxyz':assert X.counts(age,y)==E.counts(age,y);rows+=1
    z=X.weights();v=E.weights();assert all(inside(a,b)for a,b in zip(v,z));n+=256
    q=X.greedy();m=max(v)
    if q>=0:assert v[q]==m and sum(x==m for x in v)==1;gcert+=1
    p=X.observe(c);e=E.observe(c);assert inside(e,p);aa,tt=X.mass();assert inside(E.A,aa)and inside(E.T,tt);n+=3
   S=X.stats();assert S['ppm_used']==E.ppm.used and S['ppm_dropped']==E.ppm.dropped
   last=(E.T/E.base_mass,E.A/E.base_mass);X.close()
  # Same actual KAT1 model's whole observed cylinder, no new source fit.
  A=Prepared(offlib,w,d0,cap,K,3,2,mem,30);R=RankBank(A,offlib,d,mem,30);X=R.context(d,mem,30)
  Q,S=X.score([(u,3,2,0)],mem,30);assert inside(last[0],Q[0]['raw'])and inside(last[1],Q[0]['complete']);offline+=2
  X.close();R.close();A.close()
 # Matched full native online indexed vs exact direct donor scan on one
 # constructed 256-byte tape. No source or quality extrapolation.
 rng=random.Random(819);prefix=b'abacaba xyz abya\n'*10
 w=prefix+bytes(rng.choice(b'abxyz ')for _ in range(256-len(prefix)))
 K=16;d0=5;cap=12*(2+len(w)*(3*d0+1));d,u=3,65536;B=mk(d0,cap,K,7,1);cp=ContextAttention(B,d,u).wire();H=len(w)+1;mem=1<<26
 q=perf_counter();A=OnlineKAT(lib,cp,H,mem,'direct');pa=perf_counter()-q
 q=perf_counter();C=OnlineKAT(lib,cp,H,mem,'indexed');pc=perf_counter()-q
 ta=tc=0.;checks=0
 for c in w:
  q=perf_counter();za=A.weights();p=A.observe(c);ma=A.mass();ta+=perf_counter()-q
  q=perf_counter();zc=C.weights();p2=C.observe(c);mc=C.mass();tc+=perf_counter()-q
  assert all(overlap(a,b)for a,b in zip(za,zc))and overlap(p,p2)and all(overlap(a,b)for a,b in zip(ma,mc));checks+=259
 aa,cc=A.stats(),C.stats()
 assert cc['S_scan_queries']==cc['context_scans']==0 and aa['context_scans']>0
 assert aa['ppm_used']==cc['ppm_used']and aa['ppm_dropped']==cc['ppm_dropped']
 A.close();C.close()
 return dict(status="PASS",exact_enclosures=n,exact_donor_queries=rows,certified_greedy=gcert,offline_parity=offline,
  matched_bytes=len(w),K=K,d=d,u=u,matched_overlaps=checks,direct_prepare=pa,indexed_prepare=pc,
  direct_online=ta,indexed_online=tc,direct_useful=pa+ta,indexed_useful=pc+tc,direct_stats=aa,indexed_stats=cc,
  total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_context_online.so',sys.argv[2]if len(sys.argv)>2 else './libsemantic_context_copy.so')))
