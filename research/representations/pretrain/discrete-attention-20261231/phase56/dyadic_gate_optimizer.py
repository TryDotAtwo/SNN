"""Actual-byte-paid global discrete gate for a fixed positive base and
candidate normalized attention provider. Concavity plus nested dyadic grids;
no arbitrary denominator/precision menu.
"""
from fractions import Fraction as F
from collections import Counter
from signed_hankel_native import uv
from certified_log_accumulation import canonical
from gcd_product_compare import compare
from adaptive_signed_precision import ceil_log2
import time

def gate_wire(b,t):
 if not t:return b''
 if not 0<t<1<<b:raise ValueError('gate')
 return uv(b)+t.to_bytes((b+7)//8,'big')
def factors(rows,lam):
 C=Counter()
 for r,n in rows:
  q=1+lam*(r-1)
  if q<=0:raise ValueError('zero marginal')
  C[q.numerator]+=n;C[q.denominator]-=n
 return canonical(C.items())
def paid(z,n):
 return canonical(tuple(z)+((2,-8*n),))
def derivative(rows,lam):
 return sum((r-1)*n/(1+lam*(r-1))for r,n in rows)
def cmp(a,b):return compare(a,b)[0]
def best_width(rows,b):
 S=1<<b;lo=0;hi=S
 # Concavity. Find last grid point where slope nonnegative. Endpoint 1
 # may have zero probability, so derivative only evaluated in open grid.
 if derivative(rows,F(0))<=0:return 0,(),F(0),F(0),0
 calls=1
 while hi-lo>1:
  m=(lo+hi)//2;g=derivative(rows,F(m,S));calls+=1
  if g>=0:lo=m
  else:hi=m
 # If all interior slopes positive, hi remains S, valid final t=S-1.
 J=[t for t in (lo,hi)if 0<t<S]
 if not J:return 0,(),F(0),F(1),calls
 t=J[0];q=factors(rows,F(t,S))
 for k in J[1:]:
  r=factors(rows,F(k,S))
  if cmp(r,q)>0:t,q=k,r
 return t,q,F(lo,S),F(hi,S),calls
def ceilq(x):return -((-x.numerator)//x.denominator)
def optimize(ratios,embedding_bytes=0,max_gate_bytes=None,seconds=None):
 R=Counter(map(F,ratios))
 if any(r<0 for r in R)or embedding_bytes<0:raise ValueError('contract')
 rows=tuple(R.items());zero=();best=(0,0,zero);rawbest=zero;calls=0;trials=0
 upper_bits=sum(n*max(0,ceil_log2(r))for r,n in rows if r>1)
 upper=((2,upper_bits),)if upper_bits else ()
 if derivative(rows,F(0))<=0:return best,dict(status='optimal',trials=0,reason='neutral slope',upper=())
 maxm=max(0,upper_bits//8-embedding_bytes)
 if max_gate_bytes is not None:maxm=min(maxm,max_gate_bytes)
 start=time.perf_counter();end=float('inf')if seconds is None else start+seconds
 pre=0;done=True;lastfee=0
 for m in range(2,maxm+1):
  # All narrower dyadic grids of same or higher physical price included
  # by widest grid that fits actual gate header and payload.
  l=0;h=8*m+1
  while h-l>1:
   b=(l+h)//2
   if len(uv(b))+(b+7)//8<=m:l=b
   else:h=b
  b=l
  if b<=pre:continue
  pre=b;fee=embedding_bytes+len(gate_wire(b,1));lastfee=fee
  if cmp(paid(upper,fee),best[2])<=0:break
  if time.perf_counter()>=end:done=False;break
  t,q,a,c,k=best_width(rows,b);calls+=k;trials+=1
  if t:
   z=paid(q,embedding_bytes+len(gate_wire(b,t)))
   if cmp(z,best[2])>0:best=(b,t,z);rawbest=q
  # Tangent upper on continuous optimum from nonnegative left slope;
  # if true optimum lies at 1, bracket still valid. exp(u)<=2^ceil(1.5u).
  g=derivative(rows,a);u=max(F(0),g*(c-a))
  W=canonical(tuple(factors(rows,a))+((2,ceilq(F(3,2)*u)),))
  if cmp(W,upper)<0:upper=W
  if c<1 or all(r>0 for r,n in rows):
   g=derivative(rows,c);u=max(F(0),-g*(c-a))
   W=canonical(tuple(factors(rows,c))+((2,ceilq(F(3,2)*u)),))
   if cmp(W,upper)<0:upper=W
 U=best[2]if done else paid(upper,lastfee)
 if not done and cmp(U,best[2])<0:U=best[2]
 return best,dict(status='optimal'if done else'unresolved',trials=trials,derivative_calls=calls,upper=U,seconds=time.perf_counter()-start)

def control():
 from random import Random
 from certified_log_accumulation import exact
 r=Random(2);N=0;wins=0
 for j in range(12):
  R=[F(r.randrange(0,10),r.randrange(1,5))for _ in range(25)]
  best,s=optimize(R,max_gate_bytes=2);q=exact(best[2])
  # Max actual wire2 allows b up to8, all lower grids nested.
  def val(t):
   ans=F(1)
   for a in R:ans*=1+F(t,256)*(a-1)
   return ans/F(2)**16 if t else ans
  o=max(val(t)for t in range(256));assert q==o
  wins+=bool(best[1]);N+=1
 return dict(controls=N,paid_gates=wins)
if __name__=='__main__':print(control())
