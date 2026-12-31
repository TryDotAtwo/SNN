"""Focused exact posterior/packed lambda/gradient control, no corpus."""
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import tempfile,subprocess,sys,json,resource
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from semantic_context_posterior import Posterior
def val(x):
 m,e=x;return F(m)*F(2)**e
def enclosed(x,z):assert val(z[0])<=x<=val(z[1]),(x,z)
def pair(x):return x.pair()
def integer(a,i):return sum(int(a[3*i+k])<<(64*k)for k in range(3))
def moments(w,K,keys,u,i,reserve=1):
 N=len(w);D=S=0;M={}
 for p in range(i):
  v=reserve+sum(z for z,(d,q)in zip(u,keys)if d[p]!=NIL and q[i]!=NIL and d[p]==q[i]);h=min(K,i-p)
  D+=v*h
  for l in range(1,h+1):
   r=min(l,N-i)
   if not v or w[p:p+r]!=w[i:i+r]:continue
   if l>r:S+=v
   else:M[l]=M.get(l,0)+v
 return D,M,S
def oracle(w,P,K,keys,u,a,b):
 N=len(w);E=[moments(w,K,keys,u,i)for i in range(N)]
 L=[P[i]*(F(a,a+b)if i else 1)for i in range(N)];g=F(b,a+b);A=[F(1)]+[F(0)]*N;B=[F(0)]*N+[F(1)];tail=F(0)
 for i,(D,M,S)in enumerate(E):
  z=A[i];A[i+1]+=z*L[i]
  if i and b:
   for l,m in M.items():A[i+l]+=z*g*m/D
   tail+=z*g*S/D
 for i in range(N-1,-1,-1):
  D,M,S=E[i];B[i]=L[i]*B[i+1]
  if i and b:B[i]+=g*(sum(m*B[i+l]for l,m in M.items())+S)/D
 assert A[N]+tail==B[0]
 return E,L,A,B,tail,B[0]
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
 u=(17,65536);E,L,A,B,tail,Z0=oracle(w,P,K,keys[:2],u,a,b);g=F(b,a+b)
 base=F(1)
 for p in P:base*=p
 A0=Prepared(lib,w,d0,cap,K,a,b,mem,30);R=RankBank(A0,lib,0,mem,30);IX=[R.context_dual(d,q,mem,30)for d,q in keys[:2]];M=MultiIndex(IX)
 H=Posterior(M,u,a,b,mem,30)
 enclosed(Z0,H.plan['absolute']);enclosed(Z0/base,H.plan['raw']);enclosed(A[-1]/base,H.plan['complete']);enclosed(tail/base,H.plan['censor'])
 Pk=H.export(mem,30,counts=True,arc_posterior=True,literal=True);checks=4;rows=0
 Dp=[F(0)]*(N+1);ts=F(0);dotlo=dothi=F(0)
 for i,(D,M,S)in enumerate(E):
  assert integer(Pk.current_denom,i)==D and integer(Pk.current_strict,i)==S
  lc0=A[i]*g/(D*Z0)if i else F(0)
  launch=lc0*(sum(m*B[i+l]for l,m in M.items())+S)
  enclosed(launch,pair(Pk.copy_launch[i]));enclosed(launch/D if D else 0,pair(Pk.lambda_denom[i]));enclosed(A[i]*L[i]*B[i+1]/Z0,pair(Pk.literal[i]))
  enclosed(lc0 if S else 0,pair(Pk.lambda_strict[i]));enclosed(lc0*S,pair(Pk.rho_strict[i]));checks+=5
  start,end=int(Pk.off[i]),int(Pk.off[i+1]);assert end-start==len(M)
  db,mb,sb=moments(w,K,[keys[2]],(1,),i,0)
  Dp[i+1]+=Dp[i]*L[i]
  if i:
   dd=pair(Pk.lambda_denom[i]);dotlo-=val(dd[1])*db;dothi-=val(dd[0])*db
   ss=pair(Pk.lambda_strict[i]);dotlo+=val(ss[0])*sb;dothi+=val(ss[1])*sb
   ts+=Dp[i]*g*S/D+A[i]*g*F(sb*D-S*db,D*D)
  for j in range(start,end):
   l=j-start+1;m=M[l];assert integer(Pk.current_complete,j)==m
   z=lc0*B[i+l];enclosed(z,pair(Pk.lambda_complete[j]));enclosed(z*m,pair(Pk.rho_complete[j]));checks+=2;rows+=1
   v=mb.get(l,0);ll=pair(Pk.lambda_complete[j]);dotlo+=val(ll[0])*v;dothi+=val(ll[1])*v
   Dp[i+l]+=Dp[i]*g*m/D+A[i]*g*F(v*D-m*db,D*D)
 derivative=(Dp[-1]+ts)/Z0;assert dotlo<=derivative<=dothi
 try:IX[0].close();raise AssertionError("posterior index pin")
 except ValueError:pass
 rep=dict(status="PASS",exact_enclosures=checks,arc_rows=rows,gradient_enclosed=True,posterior=H.plan,export=Pk.stats,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Pk.close();H.close()
 for x in IX:x.close()
 R.close();A0.close();return rep
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_context_posterior.so')))
