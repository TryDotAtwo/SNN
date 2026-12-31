from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_lift import lift
import numpy as np,json,time
def brute(raw,K,Q,D,nq,nd,L,Ld,Ls):
 A=np.zeros((nq,nd));N=len(raw)
 for i in range(N):
  a=Q[i]
  if a==NIL:continue
  for p in range(i):
   b=D[p]
   if b==NIL:continue
   h=min(K,i-p);A[a,b]-=h*Ld[i]
   for l in range(1,min(h,N-i)+1):
    if raw[p:p+l]==raw[i:i+l]:A[a,b]+=L[l-1,i]
   r=N-i
   if r<h and raw[p:p+r]==raw[i:]:A[a,b]+=Ls[i]*(h-r)
 return A
def run():
 t=time.monotonic();n=0;maxerr=0;stats=[]
 for raw in (b'abaabaabbaba',b'aaaaaaaaaaa',b'abcabc',b'xyzxy'):
  for K in range(1,len(raw)+1):
   lib='./libsemantic_context_lift.so';N=len(raw);mem=1<<27;P=Prepared(lib,raw,2,1<<18,K,7,1,mem,10);R=RankBank(P,lib,1,mem,10)
   Q=[NIL]+[(i+raw[i-1])%3 for i in range(1,N)];D=[NIL]+[(i*3+raw[i-1])%4 for i in range(1,N)]
   L=np.array([[(i+l+1)%11/16 for i in range(N)]for l in range(K)]);Ld=np.array([(i+1)%7/32 for i in range(N)]);Ls=np.array([(i+1)%5/64 for i in range(N)])
   A,s=lift(R,lib,Q,D,3,4,L,Ld,Ls,mem,10);B=brute(raw,K,Q,D,3,4,L,Ld,Ls)
   e=float(np.max(abs(A-B)));assert e==0,(K,e);maxerr=max(maxerr,e);n+=A.size;stats.append(s)
   R.close();P.close()
 print(json.dumps({'status':'PASS','exact_dyadic_cells':n,'maxerr':maxerr,'seconds':time.monotonic()-t,'controls':len(stats),'max_named':max(x['named_peak']for x in stats)}))
if __name__=='__main__':run()
