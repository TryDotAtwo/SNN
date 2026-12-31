"""Limb-free equality and adaptive directed-log strict comparison of powers.
Equality uses only integer gcd splitting; no prime factorization, no giant
expanded product. Strict comparison terminates, but no polynomial guarantee.
"""
from certified_log_accumulation import canonical,score,precision
from math import gcd
import time

def gcd_cancel(row):
 P={};N={}
 def add(D,n,c):
  if n>1 and c:D[n]=D.get(n,0)+c
 for n,c in canonical(row):add(P if c>0 else N,n,abs(c))
 ops=0
 while True:
  pair=None
  for a,x in P.items():
   for b,y in N.items():
    g=gcd(a,b)
    if g>1:pair=a,b,g,x,y;break
   if pair:break
  if pair is None:break
  a,b,g,x,y=pair;del P[a];del N[b]
  add(P,a//g,x);add(N,b//g,y)
  if x>y:add(P,g,x-y)
  elif y>x:add(N,g,y-x)
  ops+=1
 return tuple(sorted(P.items()))+tuple(sorted((b,-y)for b,y in N.items())),ops

def compare(a,b,deadline=None,wordbits=64):
 R,ops=gcd_cancel(tuple(a)+tuple((n,-c)for n,c in b))
 if not R:return 0,dict(gcd_ops=ops,method='equality')
 if all(c>0 for n,c in R):return 1,dict(gcd_ops=ops,method='numerator')
 if all(c<0 for n,c in R):return -1,dict(gcd_ops=ops,method='denominator')
 p,M=precision([R],wordbits);p=max(1,p or 0);steps=0
 while deadline is None or time.perf_counter()<deadline:
  l,u=score(R,p);steps+=1
  if l>0:return 1,dict(gcd_ops=ops,method='strict log interval',precision=p,steps=steps)
  if u<0:return -1,dict(gcd_ops=ops,method='strict log interval',precision=p,steps=steps)
  p*=2
 return None,dict(gcd_ops=ops,method='unresolved',precision=p,steps=steps)

def control():
 from random import Random
 from certified_log_accumulation import exact
 from math import prod
 r=Random(7);N=0;M=0
 for _ in range(350):
  a=[(r.randrange(2,100),r.randrange(-10,11))for i in range(r.randrange(15))]
  b=[(r.randrange(2,100),r.randrange(-10,11))for i in range(r.randrange(15))]
  if r.randrange(3)==0:
   # algebraically equivalent, distinct factorizations possible
   a=[(x*y,c)for x,y,c in [(r.randrange(2,20),r.randrange(2,20),r.randrange(-10,11))for i in range(10)]]
   b=[]
   for n,c in a:
    q=next((i for i in range(2,n)if n%i==0),n);b.extend(((q,c),(n//q,c)))
  x,y=exact(canonical(a)),exact(canonical(b));k,z=compare(a,b)
  assert k==(x>y)-(x<y);N+=1;M+=z['method']=='equality'
 # Astronomical products never expanded; exact equality via gcd only.
 n=10**100
 k,z=compare([(12,n),(25,n)],[(300,n)])
 assert k==0
 return dict(controls=N,equalities=M,huge_tie_bits=n.bit_length(),huge_tie_ops=z['gcd_ops'])
if __name__=='__main__':print(control())
