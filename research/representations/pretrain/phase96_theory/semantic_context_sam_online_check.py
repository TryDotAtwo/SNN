"""Same-wire native SAM batch and direct observer vs exact independent law."""
from semantic_context_sam_online import OnlineSAM,OnlineDirectional,ExactDirectional
from semantic_context_online_check import mk,inside,overlap
from phase84_rectangle_model import Rectangle
from time import perf_counter
import random,json,resource,sys
def run(lib):
 t=perf_counter();mem=1<<26;n=gcert=0;checks=[]
 for w,D,cap,K,u,v in [(b"abacabadabacabaababacababc",2,60,6,17,31),(b"ababaaabcababc",9,1200,5,(1<<64)-1,(1<<64)-1)]:
  base=mk(D,cap,K,3,2);cp=Rectangle(base,u,(97,98),(97,99),v).wire();H=len(w)+1
  for query in ("direct","batch","auto"):
   X=OnlineSAM(lib,cp,H,mem,query,fallback=False);E=ExactDirectional(cp,mem,30)
   for c in w:
    z=X.weights();q=E.weights();assert all(inside(a,b)for a,b in zip(q,z));n+=256
    g=X.greedy()
    if g>=0:
     assert q[g]==max(q)and sum(a==q[g]for a in q)==1;gcert+=1
    p=X.observe(c);e=E.observe(c);A,T=X.mass();assert inside(e,p)and inside(E.A,A)and inside(E.T,T);n+=3
   st=X.stats();assert st["ppm_used"]==E.ppm.used and st["ppm_dropped"]==E.ppm.dropped
   if query=="batch":assert st["batch_calls"]>0
   checks.append(st);X.close()
 # Same already verified matched checkpoint/tape, now compare distinct
 # topology and query execution, not another raw direct/indexed run.
 rng=random.Random(819);prefix=b"abacaba xyz abya\n"*20
 w=prefix+bytes(rng.choice(b"abxyz ")for _ in range(512-len(prefix)))
 D=5;K=16;cap=12*(2+len(w)*(3*D+1));cp=Rectangle(mk(D,cap,K,7,1),65536,(97,98),(97,99,120),256).wire();H=len(w)+1
 models=[];prep=[];elapsed=[0.,0.,0.]
 for k in ("trie","direct","batch"):
  a=perf_counter();X=OnlineDirectional(lib,cp,H,mem,"indexed")if k=="trie"else OnlineSAM(lib,cp,H,mem,k,fallback=False)
  prep.append(perf_counter()-a);models.append(X)
 matches=0
 for c in w:
  values=[]
  for j,X in enumerate(models):
   a=perf_counter();z=X.weights();p=X.observe(c);m=X.mass();elapsed[j]+=perf_counter()-a;values.append((z,p,m))
  z,p,m=values[0]
  for zz,pp,mm in values[1:]:
   assert all(overlap(a,b)for a,b in zip(z,zz))and overlap(p,pp)and all(overlap(a,b)for a,b in zip(m,mm));matches+=259
 st=[X.stats()for X in models];assert st[2]["batch_calls"]>0 and st[1]["direct_snapshots"]>0
 assert len({(s["ppm_used"],s["ppm_dropped"])for s in st})==1
 for X in models:X.close()
 return dict(status="PASS",exact_enclosures=n,certified_greedy=gcert,exact_stats=checks,matched_bytes=len(w),matched_overlaps=matches,
  backends=("trie","sam_direct","sam_batch"),prepare=prep,useful=[a+b for a,b in zip(prep,elapsed)],online=elapsed,stats=st,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_context_sam_online.so')))
