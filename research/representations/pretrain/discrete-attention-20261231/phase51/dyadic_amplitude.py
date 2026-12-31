"""Exact paid dyadic scale selection for one active binary amplitude from zero.

alpha=4^k (a ternary amplitude times a learned power of two). Raw likelihood
gain is unimodal in alpha because its derivative sign is strictly decreasing.
Actual varint shift code is paid; no hand-tuned strength grid endpoints.
"""
from fractions import Fraction as F
from affine_address_template import uv,zig
import time
def alpha(k):return F(1<<(2*k),1)if k>=0 else F(1,1<<(-2*k))
def raw_ratio(Q,n,a):
 p=F(1)
 for q in Q:p*=1+a/q
 return p/(1+a)**n
def deriv(Q,n,a):
 return sum((1-q)/(q+a)for q in Q)-(n-len(Q))
def select(Q,n,feature_bytes,seconds=None,max_alpha_bits=None):
 Q=tuple(map(F,Q));h=len(Q)
 if not h or h>n: return None,dict(status='no_hits')
 if any(not(0<q<=1)for q in Q):raise ValueError('probability')
 if deriv(Q,n,F(0))<=0:return None,dict(status='no_positive_raw_gain')
 start=time.perf_counter();deadline=None if seconds is None else start+seconds
 best=(F(1),None,None);checks=0;complete=True
 def offer(k):
  nonlocal best,checks,complete
  if (deadline is not None and time.perf_counter()>=deadline) or (max_alpha_bits is not None and 2*abs(k)+1>max_alpha_bits):complete=False;return
  b=feature_bytes+len(uv(zig(k)));r=raw_ratio(Q,n,alpha(k));v=r/F(1<<(8*b));checks+=1
  if v>best[0]or(v==best[0]and v>1 and (abs(k),k)<(abs(best[1]),best[1])):best=v,k,r
 # Explicit best ratio upper (all active correct probabilities at most one).
 U=F(1)
 for q in Q:U/=q
 if U<=1<<(8*(feature_bytes+1)):return None,dict(status='paid_upper_excluded')
 if h==n:
  # Raw gain nondecreasing; for each actual varint length evaluate its
  # largest positive shift. Later lengths have decreasing paid upper.
  l=1
  while U/F(1<<(8*(feature_bytes+l)))>best[0]:
   if deadline is not None and time.perf_counter()>=deadline:complete=False;break
   k=((1<<(7*l))-1)//2;offer(k)
   if not complete:break
   l+=1
 else:
  # Strictly decreasing derivative sign crosses once; get consecutive shifts
  # bracketing root using exponential search then exact binary search.
  pos=deriv(Q,n,F(1))>=0
  if pos:
   lo=0;hi=1
   while True:
    if (deadline is not None and time.perf_counter()>=deadline)or(max_alpha_bits is not None and 2*abs(hi)+1>max_alpha_bits):return None,dict(status='unresolved',paid_ratio=F(1))
    if deriv(Q,n,alpha(hi))<0:break
    lo=hi;hi*=2
  else:
   hi=0;lo=-1
   while True:
    if (deadline is not None and time.perf_counter()>=deadline)or(max_alpha_bits is not None and 2*abs(lo)+1>max_alpha_bits):return None,dict(status='unresolved',paid_ratio=F(1))
    if deriv(Q,n,alpha(lo))>=0:break
    hi=lo;lo*=2
  while hi-lo>1:
   if deadline is not None and time.perf_counter()>=deadline:return None,dict(status='unresolved',paid_ratio=F(1))
   k=(lo+hi)//2
   if deriv(Q,n,alpha(k))>=0:lo=k
   else:hi=k
  K={0,lo,hi}
  if hi>0:
   l=1
   while ((1<<(7*l))-1)//2<hi:
    K.add(((1<<(7*l))-1)//2);l+=1
  if lo<0:
   l=1
   while -(1<<(7*l-1))>lo:
    K.add(-(1<<(7*l-1)));l+=1
  for k in sorted(K,key=lambda k:(abs(k),k)):
   offer(k)
   if not complete:break
 v,k,r=best
 return k,dict(status='complete'if complete else'unresolved',checks=checks,paid_ratio=v,raw_ratio=r,scale_code=None if k is None else len(uv(zig(k))))
def control():
 from random import Random
 rnd=Random(0);n=0
 for _ in range(100):
  m=rnd.randrange(1,8);h=rnd.randrange(0,m+1);Q=[F(rnd.randrange(1,100),100)for i in range(h)]
  b=rnd.randrange(0,2);k,r=select(Q,m,b,5)
  v=F(r.get('paid_ratio','1'))
  # Independent finite exhaustive control covering all one-byte shifts.
  z=max([F(1)]+[raw_ratio(Q,m,alpha(j))/F(1<<(8*(b+len(uv(zig(j))))))for j in range(-64,64)])
  assert v>=z
  if k is not None:assert v==raw_ratio(Q,m,alpha(k))/F(1<<(8*(b+len(uv(zig(k))))))
  n+=1
 Q=[F(1,100)]*100;k,r=select(Q,1000,5,5)
 return dict(controls=n,example_shift=k,example_paid_gain_bits=None if k is None else float(__import__('math').log2(F(r['paid_ratio']).numerator)-__import__('math').log2(F(r['paid_ratio']).denominator)))
if __name__=='__main__':
 import json;print(json.dumps(control()))
