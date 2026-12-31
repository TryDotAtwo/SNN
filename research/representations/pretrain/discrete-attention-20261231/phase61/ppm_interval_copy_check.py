from fractions import Fraction as F
from pathlib import Path
import json,subprocess,tempfile
def value(m,e):return F(m)*(2**e if e>=0 else F(1,2**-e))
def ref(w,K,a,b,P):
 n=len(w);A=[F(1)]+[F(0)]*n;tail=F(0);T=a+b
 for i in range(n):
  if not i:A[1]+=A[0];continue
  A[i+1]+=A[i]*F(a,T)
  spans=[w[p:p+l]for p in range(i)for l in range(1,min(K,i-p)+1)]
  for s in spans:
   r=min(len(s),n-i)
   if s[:r]!=w[i:i+r]:continue
   v=A[i]*F(b,T*len(spans))
   for j in range(i,i+r):v/=P[j]
   if r==len(s):A[i+r]+=v
   else:tail+=v
 return A[n]+tail
N=0
with tempfile.TemporaryDirectory()as td:
 for w in (b'abbaaab',b'aaaaaa',b'abcabcab'):
  p=Path(td)/'raw';p.write_bytes(w)
  for d in (0,1,3):
   cap=12*(2+len(w)*(3*d+1));P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d),str(cap)],text=True).splitlines()]
   r=[json.loads(s)for s in subprocess.check_output(['./ppm_interval_copy',str(p),str(d),str(cap),'frozen','10',str(4),'7:1'],text=True).splitlines()]
   base=r[0];v=F(1)
   for x in P:v/=x
   assert value(base['lo_m'],base['lo_e'])<=v<=value(base['hi_m'],base['hi_e'])
   z=r[-1];v=ref(w,4,7,1,P);assert value(z['lo_m'],z['lo_e'])<=v<=value(z['hi_m'],z['hi_e']);N+=1
print(dict(status='PASS',actual_PPM_exact_and_copy_controls=N))
