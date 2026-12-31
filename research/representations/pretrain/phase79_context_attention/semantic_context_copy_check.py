"""Independent exact donor enumeration and whole-score context control."""
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import tempfile,subprocess,sys,json,resource
from semantic_shared_renewal_io import Prepared,Unresolved
from semantic_context_copy import RankBank,NIL

def val(z):m,e=z;return F(m)*F(2)**e
def enclosed(x,z):assert val(z[0])<=x<=val(z[1]),(x,z)
def keysuffix(w,d):return [None if i<d else w[i-d:i]for i in range(len(w))]
def same(keys,i,p):return keys[i]is not None and keys[p]is not None and keys[i]==keys[p]
def counts(w,K,keys,i,l):
 D=0;M=0;S=0
 for p in range(i):
  if not same(keys,i,p):continue
  h=min(K,i-p);D+=h
  if l and l<=h and i+l<=len(w)and w[p:p+l]==w[i:i+l]:M+=1
  r=len(w)-i
  if r<h and w[p:p+r]==w[i:]:S+=h-r
 return D,M,S
def score(w,P,K,keys,u,a,b):
 N=len(w);B=[F(1)]+[F(0)]*N;tail=F(0)
 for i in range(N):
  z=B[i];B[i+1]+=z*(F(a,a+b)if i else F(1))
  donors=[(w[p:p+l],1+u*same(keys,i,p))for p in range(i)for l in range(1,min(K,i-p)+1)]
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
 t=perf_counter();w=b'ababcababaacabababaaaababa';N=len(w);K=5;d0=2;cap=12*(2+N*(3*d0+1));a,b=7,1;mem=1<<24
 with tempfile.TemporaryDirectory()as tmp:
  p=Path(tmp)/'raw';p.write_bytes(w)
  P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d0),str(cap)],text=True).splitlines()]
 base=sum(score(w,P,K,[None]*N,0,a,b));A=Prepared(lib,w,d0,cap,K,a,b,mem,30)
 R=RankBank(A,lib,N+3,mem,30);s0=R.plan
 offers=[(0,a,b,0),(1,a,b,0),(3,a,b,1),(17,a,b,-1),((1<<64)-1,a,b,0),(7,1,3,0),(9,1,0,0)]
 checks=0;rows=0;upp=0;stats=[]
 generic=[None if i%7==0 else (w[i-1] if i else 0)%3 for i in range(N)]
 menus=[(1,keysuffix(w,1)),(3,keysuffix(w,3)),(N+1,keysuffix(w,N+1)),(None,generic)]
 for d,keys in menus:
  exact=[score(w,P,K,keys,u,g,h)for u,g,h,f in offers]
  for route in ('pair','sweep','auto'):
   X=R.context(d,mem,30,route)if d else R.context_keys([NIL if k is None else k for k in keys],mem,30,route)
   for i in range(N):
    for l in range(1,K+1):
     assert X.row(i,l)==counts(w,K,keys,i,l);rows+=1
   Q,S=X.score(offers,mem,30)
   for z,(c,p),(u,g,h,f)in zip(Q,exact,offers):
    enclosed(c,z['complete']);enclosed(p,z['censor']);enclosed(c+p,z['raw'])
    enclosed((c+p)/base/F(2)**(8*f),z['relative_paid']);checks+=1
   # Min fee over the tested finite family, and all arbitrarily large u.
   F0=X.upper(0,17,a,b,-1,mem,30);F1=X.upper(3,None,a,b,-1,mem,30)
   for (c,p),(u,g,h,f)in zip(exact,offers):
    if (g,h)!=(a,b):continue
    q=(c+p)/base/F(2)**(8*f)
    if u<=17:assert q<=val(F0['relative_paid_upper']);upp+=1
    if u>=3:assert q<=val(F1['relative_paid_upper']);upp+=1
   stats.append(dict(d=d,route=route,index=X.plan,score=S));X.close()
 R.close();A.close()
 return dict(status="PASS",exact_rows=rows,exact_scores=checks,upper_checks=upp,rank=s0,stats=stats,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_context_copy.so')))
