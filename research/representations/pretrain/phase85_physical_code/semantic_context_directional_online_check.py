"""Independent exact online directional and offline multihead parity control."""
from semantic_context_directional_online import OnlineDirectional,ExactDirectional,Kernel,F,Unresolved,Rectangle
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from semantic_shared_renewal_io import Prepared
from semantic_context_online_check import mk,inside,overlap
from time import perf_counter
import random,json,resource,sys
def run(lib,offlib):
 t=perf_counter();n=rows=gcert=offline=0;mem=1<<26
 fixtures=[
  (b'ababcababaacabababaaaababa',2,60,5,17,(97,99),(98,99),31),
  (b'abaaabxyab',0,1200,1,(1<<64)-1,(97,98),(97,98),(1<<64)-1),
  (b'abcabcabaacbabaaaabca',2,1200,6,65536,(97,98,99),(97,98,99),257)]
 for w,d0,cap,K,u,q,d,v in fixtures:
  B=mk(d0,cap,K,3,2);M=Rectangle(B,u,q,d,v);cp=M.wire();H=len(w)+1;last=None
  for route in ('indexed','direct'):
   X=OnlineDirectional(lib,cp,H,mem,route);E=ExactDirectional(cp,mem,30)
   for i,c in enumerate(w):
    for age in (0,*sorted(E.P)):
     for y in b'abcxyz':assert X.counts(age,y)==E.counts(age,y);rows+=1
    z=X.weights();r=E.weights();assert all(inside(a,b)for a,b in zip(r,z));n+=256
    g=X.greedy();m=max(r)
    if g>=0:assert r[g]==m and sum(x==m for x in r)==1;gcert+=1
    p=X.observe(c);e=E.observe(c);assert inside(e,p);aa,tt=X.mass();assert inside(E.A,aa)and inside(E.T,tt);n+=3
   S=X.stats();assert S['ppm_used']==E.ppm.used and S['ppm_dropped']==E.ppm.dropped
   last=(E.T/E.base_mass,E.A/E.base_mass);X.close()
  # Identical causal query and donor keys, independent full offline chart.
  eq=[NIL]+list(w[:-1]);left=[NIL]+[0 if c in d else NIL for c in w[:-1]];right=[NIL]+[0 if c in q else NIL for c in w[:-1]]
  A=Prepared(offlib,w,d0,cap,K,3,2,mem,30);R=RankBank(A,offlib,0,mem,30);ix=[R.context_dual(eq,eq,mem,30),R.context_dual(left,right,mem,30)]
  Q,S=MultiIndex(ix).score([((u,v),3,2,0)],mem,30);assert inside(last[0],Q[0]['raw'])and inside(last[1],Q[0]['complete']);offline+=2
  for X in ix:X.close()
  R.close();A.close()
 # Wider aggregate row (multiple heads) and general sparse pair union.
 w=b'ababacabcababac';K=5;B=mk(2,1200,K,7,1)
 M=Kernel.build(B,[(97,98,(1<<127)-1),(97,98,1<<127),(98,97,19),(99,99,123)])
 X=OnlineDirectional(lib,M,len(w)+1,mem,'indexed');E=ExactDirectional(M,mem,30)
 for c in w:
  z=X.weights();r=E.weights();assert all(inside(a,b)for a,b in zip(r,z));n+=256
  assert inside(E.observe(c),X.observe(c));n+=1
 X.close()
 # Actual equal-law direct vs indexed full consumer on constructed raw.
 rng=random.Random(819);prefix=b'abacaba xyz abya\n'*20
 w=prefix+bytes(rng.choice(b'abxyz ')for _ in range(512-len(prefix)))
 K=16;d0=5;cap=12*(2+len(w)*(3*d0+1));u,v=65536,256;B=mk(d0,cap,K,7,1);cp=Rectangle(B,u,(97,98),(97,99,120),v).wire();H=len(w)+1
 q0=perf_counter();A=OnlineDirectional(lib,cp,H,mem,'direct');pa=perf_counter()-q0
 q0=perf_counter();C=OnlineDirectional(lib,cp,H,mem,'indexed');pc=perf_counter()-q0
 ta=tc=0.;checks=0
 for c in w:
  q0=perf_counter();za=A.weights();p=A.observe(c);ma=A.mass();ta+=perf_counter()-q0
  q0=perf_counter();zc=C.weights();p2=C.observe(c);mc=C.mass();tc+=perf_counter()-q0
  assert all(overlap(a,b)for a,b in zip(za,zc))and overlap(p,p2)and all(overlap(a,b)for a,b in zip(ma,mc));checks+=259
 aa,cc=A.stats(),C.stats()
 assert cc['head_scan']==cc['S_scan_queries']==0 and aa['head_scan']>0
 assert aa['ppm_used']==cc['ppm_used']and aa['ppm_dropped']==cc['ppm_dropped']
 A.close();C.close()
 return dict(status="PASS",exact_enclosures=n,exact_donor_queries=rows,certified_greedy=gcert,offline_parity=offline,wide_pair=True,
  matched_bytes=len(w),K=K,matched_overlaps=checks,direct_prepare=pa,indexed_prepare=pc,direct_online=ta,indexed_online=tc,
  direct_useful=pa+ta,indexed_useful=pc+tc,direct_stats=aa,indexed_stats=cc,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_context_directional_online.so',sys.argv[2]if len(sys.argv)>2 else './libsemantic_context_multi.so')))
