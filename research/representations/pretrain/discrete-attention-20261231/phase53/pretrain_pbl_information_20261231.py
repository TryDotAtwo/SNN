from pbl_design import *
from pbl_test import lens,fit_providers
def ln_bracket(x,m):
 z=(x-1)/(x+1)
 if z<0:raise ValueError("scaled x >=1")
 a=sum((2*z**(2*j+1)/(2*j+1)for j in range(m)),Z)
 e=2*z**(2*m+1)/((2*m+1)*(1-z*z))
 return a,a+e
def log2_bracket(x,m):
 k=0
 while x<1:x*=2;k-=1
 while x>=2:x/=2;k+=1
 a,b=ln_bracket(x,m);c,d=ln_bracket(F(2),m)
 return k+a/d,k+b/c
def information():
 G,h,_,_=make();Q=G.inside()[0];P=G.inside((h,))[0];q=Q[1];p=P[1];fee=8*len(pack(G,(h,)));A=fit_providers()[0]
 E=Z
 for n in lens(711,16):
  B=[Z]*(n+1);B[0]=O
  for i in range(n):
   E+=B[i]*A.gain;B[i+1]+=B[i]*(1-A.gain)
   for L,w in A.duration.items():
    if i+2*L<=n:B[i+2*L]+=B[i]*A.gain*w
 m=1
 while True:
  kl0=kl1=Z
  for x,w in p.items():
   a,b=log2_bracket(w/q[x],m);kl0+=w*a;kl1+=w*b
  lo=E*kl0;hi=E*kl1
  if hi<fee or lo>fee:break
  m+=1
  if m>64:raise Refuse("fee sign not resolved")
 tv={str(t):str(sum((abs(P[t].get(v,Z)-Q[t].get(v,Z))for v in set(P[t])|set(Q[t])),Z)/2)for t in range(G.K)}
 # Integer rational exact certificate upper /2^20; display values
 d=1<<20;upper=(hi.numerator*d+hi.denominator-1)//hi.denominator
 return dict(hidden_wire=pack(G,(h,)).hex(),hidden_fee_bits=fee,exact_expected_native_starts=str(E),expected_native_starts=float(E),cert_terms=m,kl_interval=[float(kl0),float(kl1)],latent_KL_interval=[float(lo),float(hi)],latent_KL_upper_ticks=upper,latent_KL_ticks_scale=d,strictly_below_fee=upper<fee*d,semantic_TV_base_to_hidden=tv)
