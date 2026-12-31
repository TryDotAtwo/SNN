"""Focused dual context-key delta, no repeat of suffix controls."""
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import tempfile,subprocess,sys,json,resource
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL

def val(z):m,e=z;return F(m)*F(2)**e
def enclosed(x,z):assert val(z[0])<=x<=val(z[1])
def same(d,q,i,p):return d[p]!=NIL and q[i]!=NIL and d[p]==q[i]
def counts(w,K,d,q,i,l):
 D=M=S=0
 for p in range(i):
  if not same(d,q,i,p):continue
  h=min(K,i-p);D+=h
  if l and l<=h and i+l<=len(w)and w[p:p+l]==w[i:i+l]:M+=1
  r=len(w)-i
  if r<h and w[p:p+r]==w[i:]:S+=h-r
 return D,M,S
def score(w,P,K,d,q,u,a,b):
 N=len(w);B=[F(1)]+[F(0)]*N;tail=F(0)
 for i in range(N):
  z=B[i];B[i+1]+=z*(F(a,a+b)if i else 1)
  donors=[(w[p:p+l],1+u*same(d,q,i,p))for p in range(i)for l in range(1,min(K,i-p)+1)]
  D=sum(v for s,v in donors)
  if not D or not b:continue
  for s,v in donors:
   l=min(len(s),N-i)
   if s[:l]!=w[i:i+l]:continue
   x=z*F(b*v,(a+b)*D)
   for j in range(i,i+l):x/=P[j]
   if len(s)>l:tail+=x
   else:B[i+l]+=x
 return B[N],tail
def run(lib):
 t=perf_counter();w=b'ababcabcabababaaaaababa';N=len(w);K=5;d0=2;cap=12*(2+N*(3*d0+1));a,b=7,1;mem=1<<24
 with tempfile.TemporaryDirectory()as tmp:
  p=Path(tmp)/'raw';p.write_bytes(w)
  P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d0),str(cap)],text=True).splitlines()]
 D=[NIL if i%5==0 else (w[i-1]if i else 0)%3 for i in range(N)]
 Q=[NIL if i%7==0 else ((w[i-1]if i else 0)+i%2)%3 for i in range(N)]
 base=sum(score(w,P,K,D,Q,0,a,b));A=Prepared(lib,w,d0,cap,K,a,b,mem,30);R=RankBank(A,lib,0,mem,30)
 offers=[(0,a,b,0),(1,a,b,0),(65536,a,b,1),((1<<64)-1,a,b,-1),(17,1,3,0),(9,1,0,0)]
 exact=[score(w,P,K,D,Q,u,g,h)for u,g,h,f in offers];rows=n=upp=compat=0;stats=[]
 for route in ('pair','sweep','auto'):
  X=R.context_dual(D,Q,mem,30,route)
  for i in range(N):
   for l in range(1,K+1):assert X.row(i,l)==counts(w,K,D,Q,i,l);rows+=1
  z,s=X.score(offers,mem,30)
  for v,(c,p),(u,g,h,f)in zip(z,exact,offers):
   enclosed(c,v['complete']);enclosed(p,v['censor']);enclosed(c+p,v['raw']);enclosed((c+p)/base/F(2)**(8*f),v['relative_paid']);n+=1
  U=X.upper(0,None,a,b,-1,mem,30)
  for (c,p),(u,g,h,f)in zip(exact,offers):
   if (g,h)==(a,b):assert (c+p)/base/F(2)**(8*f)<=val(U['relative_paid_upper']);upp+=1
  stats.append(dict(route=route,index=X.plan,score=s));X.close()
 # Existing shared key map stays exact, dual same-key is identical.
 X=R.context_keys(D,mem,30);Y=R.context_dual(D,D,mem,30)
 for i in range(N):
  for l in range(1,K+1):assert X.row(i,l)==Y.row(i,l)==counts(w,K,D,D,i,l);compat+=1
 Y.close();X.close();R.close();A.close()
 return dict(status="PASS",exact_rows=rows,exact_scores=n,upper_checks=upp,same_key_compatibility=compat,stats=stats,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_context_copy_dual.so')))
