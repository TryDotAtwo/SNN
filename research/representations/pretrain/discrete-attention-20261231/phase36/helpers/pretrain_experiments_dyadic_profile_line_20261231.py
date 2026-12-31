"""Exact multiplicative dyadic line search for positive affine likelihood.
No summed rational derivative, no FP acceptance. Constructed controls only.
"""
from fractions import Fraction as F
from collections import Counter
import time
from likelihood_profile import factors,direct_sign
def compare(p,q,w,cmp=direct_sign):
 C=Counter()
 for a,b,n in zip(p,q,w):factors(C,F(a)/b,n)
 return cmp(C)
def best_dyadic(p,q,w,*,positive_direction,cmp=direct_sign,deadline=None,max_exponent=None):
 """For f(t)=sum w ln((1-t)p+tq), positive derivative at zero is a
 certificated precondition. Return exact best over t=2^-k,k>=0, or unresolved.
 If an independently proved upper exponent K is available, pass it as
 max_exponent resource cap; no result claimed unless the actual sign closes.
 """
 p=tuple(map(F,p));q=tuple(map(F,q));w=tuple(w)
 assert len(p)==len(q)==len(w)>0 and all(x>0 for x in p+q)and all(isinstance(n,int)and n>0 for n in w)
 assert positive_direction
 d=tuple(y-x for x,y in zip(p,q));calls=0;signs={}
 class Limit(Exception):pass
 def vector(k):
  a=F(1,1<<k)
  return tuple(x+a*y for x,y in zip(p,d))
 def predicate(k):
  nonlocal calls
  if k in signs:return signs[k]
  if deadline is not None and time.perf_counter()>=deadline:raise Limit
  if max_exponent is not None and k+1>max_exponent:raise Limit
  s=compare(vector(k),vector(k+1),w,cmp)
  assert s in(-1,0,1)
  signs[k]=s;calls+=1
  return s
 try:
  if predicate(0)>=0:k=0
  else:
   lo=0;hi=1
   while predicate(hi)<0:
    lo=hi
    hi*=2
    if max_exponent is not None:hi=min(hi,max_exponent-1)
    if hi<=lo:raise Limit
   while hi-lo>1:
    mid=(hi+lo)//2
    if predicate(mid)>=0:hi=mid
    else:lo=mid
   k=hi
 except Limit:
  return dict(status='unresolved',comparisons=calls,exponents=tuple(sorted(signs)))
 v=vector(k);assert compare(v,p,w,cmp)>0
 return dict(status='optimal dyadic',exponent=k,step=F(1,1<<k),vector=v,comparisons=calls,exponents=tuple(sorted(signs)))
def selftest():
 import random
 R=random.Random(20261231);checks=Counter()
 for _ in range(100):
  p=tuple(F(R.randrange(1,32),32)for i in range(4));q=tuple(F(R.randrange(1,32),32)for i in range(4));w=tuple(R.randrange(1,5)for i in range(4))
  if sum(n*(b-a)/a for a,b,n in zip(p,q,w))<=0:continue
  z=best_dyadic(p,q,w,positive_direction=True)
  assert z['status']=='optimal dyadic';k=z['exponent']
  for j in range(k+4):
   a=F(1,1<<j);v=tuple((1-a)*x+a*y for x,y in zip(p,q))
   assert compare(z['vector'],v,w)>=0;checks['exact_grid']=checks.get('exact_grid',0)+1
  # Tail sign from accepted neighboring interval: all shorter dyadic
  # secants nonnegative by concavity, so no hidden later optimum.
  checks['solves']+=1
 p=(F(1,1<<160),F(1,2));q=p[::-1];w=(1,1)
 z=best_dyadic(p,q,w,positive_direction=True);assert z['exponent']==1 and z['comparisons']==2
 checks['ill_conditioned']=1
 y=best_dyadic(p,q,w,positive_direction=True,max_exponent=1)
 assert y['status']=='unresolved';checks['budget_safe']=1
 return dict(checks)
if __name__=='__main__':print(selftest())
