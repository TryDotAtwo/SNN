from fractions import Fraction as F
from pathlib import Path
import json,sys,subprocess,tempfile,struct
def ref(w,K,a,b):
    n=len(w);A=[F(1)]+[F(0)]*n;tail=F(0);T=a+b
    for i in range(n):
        if i==0:A[1]+=A[0];continue
        A[i+1]+=A[i]*F(a,T)
        intervals=[w[p:p+l]for p in range(i)for l in range(1,min(K,i-p)+1)]
        N=len(intervals)
        for z in intervals:
            k=min(len(z),n-i)
            if w[i:i+k]!=z[:k]:continue
            v=A[i]*F(b,T*N)*256**k
            if k==len(z):A[i+k]+=v
            else:tail+=v
    return A[n]+tail
def exact(m,e):return F(m)*(2**e if e>=0 else F(1,2**-e))
total=0
with tempfile.TemporaryDirectory() as td:
 for w in (b'a',b'abcabc',b'aaaaa',b'abaabaabb'):
  p=Path(td)/'raw';p.write_bytes(w);e=Path(td)/'events';e.write_bytes(b'CTE1'+struct.pack('<QI',8*len(w),1)+bytes(32)+struct.pack('<III',0,1,2)*(8*len(w)))
  r=subprocess.check_output(['./causal_interval_copy',str(p),str(e),str(4*len(w)*len(w)),'10','8'],text=True)
  for s in r.splitlines():
   x=json.loads(s)
   if x['kind']!='score':continue
   v=ref(w,x['K'],x['a'],x['b']);lo=exact(x['lo_m'],x['lo_e']);hi=exact(x['hi_m'],x['hi_e'])
   assert lo<=v<=hi,(w,x,v,lo,hi);total+=1
print(dict(status='PASS',exact_prefix_controls=total,scope='constructed uniform byte law, complete and censored copy'))
