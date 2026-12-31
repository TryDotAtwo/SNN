"""Independent rational log and grouped Jensen proof controls; no corpus."""
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
from time import perf_counter
import tempfile,subprocess,sys,json,resource
from semantic_shared_renewal_io import Prepared,S,R
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from semantic_context_posterior import Posterior
from semantic_context_posterior_check import moments,oracle,val
from semantic_context_jensen import evaluate,log_bounds
def lnx(y,n):
 z=(y-1)/(y+1);assert 0<=z<=F(1,3)
 t=z;z2=z*z;s=F(0)
 for j in range(n):s+=t/(2*j+1);t*=z2
 return 2*s,2*s+2*t/((2*n+1)*(1-z2))
@lru_cache(None)
def lg(x,n):
 x=F(x);assert x>0
 e=x.numerator.bit_length()-x.denominator.bit_length()
 if x<F(2)**e:e-=1
 lo,hi=lnx(x/F(2)**e,n)
 if not hi:return F(e),F(e)
 a,b=lnx(F(2),n)
 return e+lo/b,e+hi/a
def add(z,r,u,n):
 if not r:return z
 a,b=lg(u,n);return z[0]+r*a,z[1]+r*b
def replay(w,P,K,keys,rows):
 N=len(w);A=[F(1)]+[F(0)]*N;tail=F(0)
 for i,(u,a,b)in enumerate(rows):
  d,m,s=moments(w,K,keys,u,i)
  A[i+1]+=A[i]*P[i]*(F(a,a+b)if i else 1)
  if i and b:
   for l,z in m.items():A[i+l]+=A[i]*b*z/((a+b)*d)
   tail+=A[i]*b*s/((a+b)*d)
 return A[-1]+tail
def go(lib):
 t=perf_counter();w=b'ababcabcabababaaaaababa';N=len(w);K=5;d0=2;cap=12*(2+N*(3*d0+1));mem=1<<25;p=26;g=4;scale=1<<p
 with tempfile.TemporaryDirectory()as tmp:
  f=Path(tmp)/'raw';f.write_bytes(w)
  P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(f),str(d0),str(cap)],text=True).splitlines()]
 keys=[]
 for r in range(3):
  d=[NIL if (i+r)%7==0 else ((w[i-1]if i else 0)+r+i%2)%4 for i in range(N)]
  q=[NIL if (i+2*r)%5==0 else ((w[i-1]if i else 0)+2*r+i%3)%4 for i in range(N)]
  keys.append((d,q))
 a,b=7,1;u=(17,65536);E,L,A,B,tail,Z0=oracle(w,P,K,keys[:2],u,a,b)
 X=Prepared(lib,w,d0,cap,K,a,b,mem,30);Rk=RankBank(X,lib,0,mem,30);ix=[Rk.context_dual(d,q,mem,30)for d,q in keys]
 H=Posterior(MultiIndex(ix[:2]),u,a,b,mem,30)
 M=MultiIndex(ix);prof=[(i+i//3)%g for i in range(N)]
 offers=[((17,65536,0),7,1),((2,19,31),3,5),((17,0,1<<63),31,1),((0,0,0),1,0),((17,65536,0),14,2)]
 Q,T,st=evaluate(H,M,offers,prof,g,p,64,mem,30);checks=0
 assert all(row[0]==row[-1]==(0,0)for row in Q)
 for j,((v,c,d),total)in enumerate(zip(offers,T)):
  expected=[(F(0),F(0))for _ in range(g)]
  for i,(D0,M0,S0)in enumerate(E):
   if not i:continue
   x=prof[i];q=A[i]*L[i]*B[i+1]/Z0
   if expected[x]is None:continue
   z=add(expected[x],q,F(c*(a+b),a*(c+d)),p+8)
   D1,M1,S1=moments(w,K,keys,v,i)
   if not d and (M0 or S0):expected[x]=None;continue
   for l,m in M0.items():
    rho=A[i]*b*m*B[i+l]/((a+b)*D0*Z0)
    z=add(z,rho,F(d*M1[l]*(a+b)*D0,b*m*(c+d)*D1),p+8)
   if S0:
    rho=A[i]*b*S0/((a+b)*D0*Z0)
    z=add(z,rho,F(d*S1*(a+b)*D0,b*S0*(c+d)*D1),p+8)
   expected[x]=z
  for x,z in enumerate(expected):
   q=Q[x][j]
   if z is None:assert q is None
   else:assert q[0]<=z[0]*scale<=z[1]*scale<=q[1],(x,j,q,z)
   checks+=1
  if any(z is None for z in expected):assert total is None
  else:
   l=sum(z[0]for z in expected);h=sum(z[1]for z in expected)
   assert total[0]<=l*scale<=h*scale<=total[1]
   actual=replay(w,P,K,keys,[offers[j]]*N)
   assert total[0]<=lg(actual/Z0,p+8)[0]*scale
  checks+=1
 # Independent per-profile combination, exact grouped Q lower remains
 # below exact raw gain; no assumption additive checkpoint price.
 chosen=[max((k for k in range(len(offers))if Q[j][k]is not None),key=lambda k:Q[j][k][0])for j in range(g)]
 gain=sum(Q[j][chosen[j]][0]for j in range(g));z=replay(w,P,K,keys,[offers[chosen[x]]for x in prof])
 assert gain<=lg(z/Z0,p+8)[0]*scale
 # Mantissa extremes, representation-independent integral powers of two,
 # and negative exponents; independent atanh intervals.
 mant=[1<<63,(1<<63)+1,(1<<63)+(1<<61),(1<<64)-2,(1<<64)-1]
 vals=[R(S(m,e),S(m,e))for m in mant for e in (-191,-64,0,128)]
 for bits in (4,p,55):
  bounds=log_bounds(H.lib,vals,bits)
  for q,x in zip(bounds,vals):
   y=val(x.lo.pair());nref=bits+8;tick=1<<bits
   # Refine the independent rational enclosure, not the native answer.
   # Near a power-of-two dyadic mantissa the first proof interval may
   # straddle a correct integer tick endpoint. A rational non-power
   # has irrational log2, so finite tick endpoints cannot equal it.
   while True:
    l,h=lg(y,nref);l*=tick;h*=tick
    if q[0]<=l<=h<=q[1]:break
    if h<q[0] or q[1]<l:raise AssertionError((x.pair(),bits,q,"disjoint independent log"))
    if perf_counter()-t>30:raise RuntimeError("independent scalar log proof unresolved")
    nref*=2
   checks+=1
 rep=dict(status="PASS",checks=checks,grouped_combination=True,jensen=st,posterior=H.plan,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 H.close()
 for q in ix:q.close()
 Rk.close();X.close();return rep
if __name__=='__main__':print(json.dumps(go(sys.argv[1]if len(sys.argv)>1 else './libsemantic_context_jensen.so')))
