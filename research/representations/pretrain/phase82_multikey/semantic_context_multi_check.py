"""Focused multi-channel exact score/box/192-bit control, no corpus."""
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import tempfile,subprocess,sys,json,resource,itertools
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex

def val(z):m,e=z;return F(m)*F(2)**e
def enclosed(x,z):assert val(z[0])<=x<=val(z[1])
def score(w,P,K,keys,u,a,b):
 N=len(w);B=[F(1)]+[F(0)]*N;tail=F(0)
 for i in range(N):
  z=B[i];B[i+1]+=z*(F(a,a+b)if i else 1)
  def weight(p):return 1+sum(v for v,(d,q)in zip(u,keys)if d[p]!=NIL and q[i]!=NIL and d[p]==q[i])
  donors=[(w[p:p+l],weight(p))for p in range(i)for l in range(1,min(K,i-p)+1)]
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
 t=perf_counter();w=b'ababcabcabababaaaaababa';N=len(w);K=5;d0=2;cap=12*(2+N*(3*d0+1));a,b=7,1;mem=1<<25
 with tempfile.TemporaryDirectory()as tmp:
  p=Path(tmp)/'raw';p.write_bytes(w)
  P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d0),str(cap)],text=True).splitlines()]
 keys=[]
 for r in range(3):
  d=[NIL if (i+r)%7==0 else ((w[i-1]if i else 0)+r+i%2)%4 for i in range(N)]
  q=[NIL if (i+2*r)%5==0 else ((w[i-1]if i else 0)+2*r+i%3)%4 for i in range(N)]
  keys.append((d,q))
 base=sum(score(w,P,K,keys,(0,0,0),a,b));A=Prepared(lib,w,d0,cap,K,a,b,mem,30);R=RankBank(A,lib,0,mem,30)
 IX=[R.context_dual(d,q,mem,30)for d,q in keys];M=MultiIndex(IX)
 boxes=[(1,3),(0,2),(2,5)];corners=list(itertools.product(*boxes))
 m=(1<<64)-1
 offers=[(u,a,b,0)for u in corners]+[((2,1,3),a,b,1),((0,0,0),a,b,0),((m,m,m),a,b,-1),((17,0,3),1,3,0),((5,6,7),1,0,0)]
 v,s=M.score(offers,mem,30);exact=[score(w,P,K,keys,u,g,h)for u,g,h,f in offers];n=0
 for z,(c,p),(u,g,h,f)in zip(v,exact,offers):
  enclosed(c,z['complete']);enclosed(p,z['censor']);enclosed(c+p,z['raw']);enclosed((c+p)/base/F(2)**(8*f),z['relative_paid']);n+=1
 U=M.upper(boxes,a,b,0,mem,30);V=M.upper([(1,None),(0,None),(2,None)],a,b,-1,mem,30);bb=0
 for (c,p),(u,g,h,f)in zip(exact,offers):
  if (g,h)!=(a,b):continue
  z=(c+p)/base/F(2)**(8*f)
  if all(lo<=x<=hi for x,(lo,hi)in zip(u,boxes)):assert z<=val(U['relative_paid_upper']);bb+=1
  if all(x>=lo for x,(lo,_)in zip(u,boxes)):assert z<=val(V['relative_paid_upper']);bb+=1
 # Exercise genuinely >128-bit exact integer sum independent of raw.
 wide=M.wide_sum([m,m,m],[m,m,m]);z=3*m*m;assert z.bit_length()>128;enclosed(z,wide)
 for x in IX:x.close()
 R.close();A.close()
 return dict(status="PASS",exact_scores=n,upper_checks=bb,wide_sum_bits=z.bit_length(),score=s,box=U,infinite=V,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_context_multi.so')))
