"""Directed logarithm intervals for arbitrary-limb positive integer factors.
Only small leading mantissas reach exact rational atanh; no data access.
"""
from fractions import Fraction as F
from functools import lru_cache
from certified_log_accumulation import log2_bounds,canonical
from math import log2

def mantissa_bounds(n,p,m=None):
 if not isinstance(n,int)or n<1 or p<0:raise ValueError('positive integer and tick precision')
 k=n.bit_length()-1;Q=1<<p
 if n==1<<k:return k*Q,k*Q
 # Leading p+3 bits (including leading bit); normalized mantissa
 # interval log width< 2/a <=2^{-(p+1)}, < half a tick before
 # separate exact endpoint floor/ceiling. Small rational arguments.
 m=p+2 if m is None else m
 if m<0:raise ValueError('mantissa width')
 s=max(0,k-m);a=n>>s;lo=log2_bounds(a,p)[0]+s*Q
 if n==a<<s:return lo,log2_bounds(a,p)[1]+s*Q
 hi=log2_bounds(a+1,p)[1]+s*Q
 return lo,hi

def score_big(row,p):
 l=u=0
 for n,c in canonical(row):
  a,b=mantissa_bounds(n,p);l+=c*(a if c>0 else b);u+=c*(b if c>0 else a)
 return l,u

def bounded(row,error):
 """Choose tick precision from requested total interval width, not factor
 size. ≤3 ticks per directed factor with m=p+2. Exact integer arithmetic.
 """
 R=canonical(row);e=F(error);N=sum(abs(c)for n,c in R)
 if e<=0:raise ValueError('positive width requirement')
 p=0
 while F(3*N,1<<p)>e:p+=1
 l,u=score_big(R,p);assert F(u-l,1<<p)<=e
 return F(l,1<<p),F(u,1<<p),dict(tick_bits=p,total_abs_exponents=N,max_factor_bits=max((n.bit_length()for n,c in R),default=0))

def control():
 from random import Random
 r=Random(91);N=0
 for p in (4,16,32):
  for k in (5,30,100,300):
   for _ in range(4):
    n=(1<<k)+r.randrange(1<<k);a,b=mantissa_bounds(n,p);x,y=log2_bounds(n,p);assert a<=x<=y<=b and b-a<=3;N+=1
 for k in (10000,100000,1000000):
  n=(1<<k)+1;a,b=mantissa_bounds(n,32);assert a<=k*(1<<32)and b>=k*(1<<32)and b-a<=3
  z=(1<<(k+1))-1;a,b=mantissa_bounds(z,32);assert a<=(k+1)*(1<<32)and b>=(k+1)*(1<<32)and b-a<=3;N+=2
 a,b,m=bounded((((1<<1000000)+1,2),(2,-2000000)),F(1,1000));assert a<=0<=b or 0<=a<=b;print(dict(status='PASS',factor_controls=N,interval_width=str(b-a),scope='constructed source-only; no prior heldout rerun'))
if __name__=='__main__':control()
