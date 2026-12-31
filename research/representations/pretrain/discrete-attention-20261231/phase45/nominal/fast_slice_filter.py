"""Exact common-slice substring support compiler (generic, source-only)."""
from nominal_slice import emit,inside,atomcode,bitcode
from collections import defaultdict
import time

def max_prefix_occurs(x,y):
 # Max common prefix with ANY target suffix; exact O(len(x)*len(y))
 # time, O(len(y)) rolling row, no hashes/collisions.
 n,m=len(x),len(y);prev=[0]*(m+1);out=[0]*n
 for i in range(n-1,-1,-1):
  z=[0]*(m+1)
  for j in range(m-1,-1,-1):
   if x[i]==y[j]:z[j]=1+prev[j+1]
  out[i]=max(z,default=0);prev=z
 return tuple(out)
def interval(a,n):
 _,c,rev,ab,ak,bb,bk=a
 P=lambda b,k:max(0,n-k)if b else min(n,k)
 l,r=P(ab,ak),P(bb,bk);return l,r,rev

def candidates(instances,encoding='gamma',fast=True,deadline=None):
 X=tuple((tuple(y),tuple(C))for y,C in instances);k=len(X[0][1]);code=bitcode if encoding=='gamma' else atomcode
 A={};offered=elided=mat=0;cache={};t=time.perf_counter()
 for c in range(k):
  M=max(len(C[c])for y,C in X);ep=[(b,j)for b in range(2)for j in range(M+1)]
  for ab,ak in ep:
   for bb,bk in ep:
    for rev in (0,1):
     if deadline is not None and time.perf_counter()>=deadline:return dict(status='unresolved',atoms=A,offered=offered,elided=elided,match_tables=len(cache),seconds=time.perf_counter()-t)
     a=(1,c,rev,ab,ak,bb,bk);offered+=1;E=[]
     for h,(y,C) in enumerate(X):
      u=C[c];l,r,flip=interval(a,len(u));d=max(0,r-l)
      if fast:
       if d:
        key=(h,c,flip)
        if key not in cache:
         cache[key]=max_prefix_occurs(tuple(reversed(u))if flip else u,y)
        p=len(u)-r if flip else l
        if d>cache[key][p]:break
       z=emit(a,C)
      else:
       z=emit(a,C)
       if not inside(z,y):break
      E.append(z)
     else:
      if any(E):
       E=tuple(E);w=code(a);old=A.get(E)
       if old is None or (len(w),w)<(len(code(old)),code(old)):A[E]=a
       continue
     elided+=1
 return dict(status='complete',atoms=A,offered=offered,elided=elided,match_tables=len(cache),seconds=time.perf_counter()-t)

def selftest():
 import random
 rng=random.Random(44);checks=0
 for _ in range(120):
  x=tuple(rng.randrange(4)for _ in range(rng.randrange(10)));y=tuple(rng.randrange(4)for _ in range(rng.randrange(12)))
  z=max_prefix_occurs(x,y)
  for i in range(len(x)):
   assert z[i]==max(k for k in range(len(x)-i+1)if inside(x[i:i+k],y));checks+=1
 # Generic varied opaque strings and sizes, no target dataset.
 R=[]
 for n in (8,24,48):
  X=[]
  for h in range(12):
   u=tuple(rng.randrange(10000)for _ in range(n+h%3));v=tuple(rng.randrange(10000)for _ in range(n-h%3))
   y=tuple(reversed(u))+v[1:-1]+u[:1];X.append((y,(u,v)))
  a=candidates(X,fast=False);b=candidates(X,fast=True)
  assert a['atoms']==b['atoms']and a['offered']==b['offered']and a['elided']==b['elided']
  R.append(dict(length=n,offered=a['offered'],emission_classes=len(a['atoms']),direct_s=a['seconds'],fast_s=b['seconds'],tables=b['match_tables']))
 return dict(prefix_checks=checks,controls=R)
if __name__=='__main__':print(selftest())
