from fractions import Fraction as F
from pathlib import Path
import json,sys,subprocess,tempfile,struct
def ref(w,K,a,b,c,x,y):
 n=len(w);A=[F(1)]+[F(0)]*n;tail=F(0);T=a+b+c
 tab=bytes(y if i==x else x if i==y else i for i in range(256))
 for i in range(n):
  if not i:A[1]+=A[0];continue
  A[i+1]+=A[i]*F(a,T)
  I=[w[p:p+l]for p in range(i)for l in range(1,min(K,i-p)+1)]
  for z in I:
   for u,t in ((z,b),(z.translate(tab),c)):
    k=min(len(u),n-i)
    if w[i:i+k]!=u[:k]:continue
    v=A[i]*F(t,T*len(I))*256**k
    if k==len(u):A[i+k]+=v
    else:tail+=v
 return A[n]+tail
def val(m,e):return F(m)*(2**e if e>=0 else F(1,2**-e))
N=0
with tempfile.TemporaryDirectory()as td:
 for w in (b'abbaab',b'aaaaa',b'ababa',b'aabBAaa'):
  p=Path(td)/'raw';p.write_bytes(w);e=Path(td)/'events';e.write_bytes(b'CTE1'+struct.pack('<QI',8*len(w),1)+bytes(32)+struct.pack('<III',0,1,2)*(8*len(w)))
  for K in (1,len(w)):
   for a,b,c in ((4,1,1),(1,0,2)):
    x,y=97,98
    o=json.loads(subprocess.check_output(['./causal_transform_copy',str(p),str(e),str(K),str(a),str(b),'10',str(x),str(y),str(c)],text=True));r=ref(w,K,a,b,c,x,y);assert val(o['lo_m'],o['lo_e'])<=r<=val(o['hi_m'],o['hi_e']),(w,K,a,b,c,r,o);N+=1
print(dict(status='PASS',exact_controls=N,scope='arbitrary transposition source operation, complete+censored prefix; uniform base fixture'))
