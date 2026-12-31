from fractions import Fraction as F
from pathlib import Path
import json,subprocess,tempfile,struct
def ref(w,K,a,b,c,Q):
 n=len(w);A=[F(1)]+[F(0)]*n;tail=F(0);T=a+b+c;V=sum(Q)
 for i in range(n):
  if not i:A[1]+=A[0];continue
  A[i+1]+=A[i]*F(a,T);I=[w[p:p+l]for p in range(i)for l in range(1,min(K,i-p)+1)]
  for z in I:
   k=min(len(z),n-i);obs=w[i:i+k];m=[j for j in range(k)if z[j]!=obs[j]]
   u=F(b,T*len(I))if not m else F(0);v=F(0)
   if len(m)==1:v=F(Q[obs[m[0]]],len(z)*V)
   elif not m:v=F((len(z)-k)*V+sum(Q[x]for x in obs),len(z)*V)
   u+=F(c,T*len(I))*v;p=A[i]*u*256**k
   if k==len(z):A[i+k]+=p
   else:tail+=p
 return A[n]+tail
def val(m,e):return F(m)*(2**e if e>=0 else F(1,2**-e))
N=0
with tempfile.TemporaryDirectory()as td:
 for w in (b'abbaab',b'aaaaa',b'ababa',b'aabBAaa'):
  p=Path(td)/'raw';p.write_bytes(w);e=Path(td)/'events';e.write_bytes(b'CTE1'+struct.pack('<QI',8*len(w),1)+bytes(32)+struct.pack('<III',0,1,2)*(8*len(w)));row=Path(td)/'row'
  Q=[1+(x%7)for x in range(256)];row.write_bytes(struct.pack('<256Q',*Q))
  for K in (1,len(w)):
   for a,b,c in ((4,1,1),(1,0,2)):
    o=json.loads(subprocess.check_output(['./causal_edit_copy',str(p),str(e),str(K),str(a),str(b),'10',str(c),str(row)],text=True).splitlines()[-1]);r=ref(w,K,a,b,c,Q);assert val(o['lo_m'],o['lo_e'])<=r<=val(o['hi_m'],o['hi_e']),(w,K,a,b,c,r,o);N+=1
print(dict(status='PASS',exact_controls=N,scope='full and censored arbitrary replacement row, no raw data'))
