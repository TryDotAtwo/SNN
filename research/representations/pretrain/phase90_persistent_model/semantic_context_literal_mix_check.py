from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import subprocess,tempfile,json
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from semantic_context_literal_mix import score
from semantic_context_multi_check import enclosed,score as oldscore
def exact(w,P,K,keys,u,a,b,la,lb,alt):
 N=len(w);B=[F(1)]+[F(0)]*N;tail=F(0)
 for i in range(N):
  z=B[i];v=(la*P[i]+lb*alt[i])/(la+lb);B[i+1]+=z*v/P[i]*(F(a,a+b)if i else 1)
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
def run():
 t=perf_counter();w=b'ababcabcabababaaaaababa';N=len(w);K=5;d0=2;cap=12*(2+N*(3*d0+1));a,b=7,1;mem=1<<25;lib='./libsemantic_context_literal_mix.so'
 with tempfile.TemporaryDirectory()as tmp:
  p=Path(tmp)/'raw';p.write_bytes(w);P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d0),str(cap)],text=True).splitlines()]
 ky=([NIL]+[w[i-1]%3 for i in range(1,N)],[NIL]+[(w[i-1]+1)%3 for i in range(1,N)]);base=sum(oldscore(w,P,K,[ky],(0,),a,b));A=Prepared(lib,w,d0,cap,K,a,b,mem,30);R=RankBank(A,lib,1,mem,30);X=R.context_dual(*ky,mem,30);M=MultiIndex([X])
 alt=[F((i+1)%7+1,16)for i in range(N)];off=[((0,),7,1,1,0,0),((3,),7,1,4,1,1),((2,),1,3,0,1,-1),((7,),1,0,5,9,3),((0,),1,0,0,1,0)]
 Z,S=score(M,off,[x.numerator for x in alt],[x.denominator for x in alt],mem,30)
 for z,(u,a,b,la,lb,fee)in zip(Z,off):
  c,s=exact(w,P,K,[ky],u,a,b,la,lb,alt);enclosed(c,z['complete']);enclosed(s,z['censor']);enclosed(c+s,z['raw']);enclosed((c+s)/base/F(2)**(8*fee),z['relative_paid'])
 X.close();R.close();A.close();return {'status':'PASS','exact_enclosures':4*len(off),'scope':'constructed control only','seconds':perf_counter()-t}
if __name__=='__main__':print(json.dumps(run()))
