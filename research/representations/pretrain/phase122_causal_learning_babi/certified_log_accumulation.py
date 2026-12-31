"""Exact selection of products of integer powers via directed fixed-point log sums.
The ordinary int-word budget determines precision from all candidate gross
absolute exponents. Sparse survivors use exact rational comparison. No FP-log
accuracy assumption; suitable integer accumulation kernel contract.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import prod
from collections import Counter
import time

def ln_bounds(q,m):
 q=F(q);r=(q-1)/(q+1)
 if not 0<=r<=F(1,3):raise ValueError('range')
 rr=r*r;u=r;s=F(0)
 for k in range(m):s+=u/(2*k+1);u*=rr
 return 2*s,2*s+2*u/((2*m+1)*(1-rr))

@lru_cache(None)
def log2_bounds(n,p):
 if n<1 or p<0:raise ValueError('contract')
 k=n.bit_length()-1;S=1<<p
 if n==1<<k:return k*S,k*S
 q=F(n,1<<k);m=1
 while True:
  a,b=ln_bounds(q,m);c,d=ln_bounds(2,m)
  if c:
   l=(k+a/d)*S;u=(k+b/c)*S
   j=l.numerator//l.denominator;h=u.numerator//u.denominator
   if j==h:return j,j+1
  m*=2 # monotone exact enclosure refinement, no heuristic cutoff

def canonical(row):
 A=Counter()
 for n,c in row:
  if int(n)!=n or int(c)!=c or n<1:raise ValueError('integer masses/exponents')
  A[int(n)]+=int(c)
 return tuple(sorted((n,c)for n,c in A.items()if n!=1 and c))

def precision(rows,wordbits):
 if wordbits<2:raise ValueError('wordbits')
 lim=(1<<(wordbits-1))-1
 M=max((sum(abs(c)*(n-1).bit_length()for n,c in row)for row in rows),default=0)
 if M>lim:return None,M
 if M==0:return wordbits-1,M
 return (lim//M).bit_length()-1,M

def score(row,p):
 l=u=0
 for n,c in row:
  a,b=log2_bounds(n,p);l+=c*(a if c>0 else b);u+=c*(b if c>0 else a)
 return l,u

def exact(row):
 return prod(F(n)**c for n,c in row)

def survivor_max(R,S,wordbits=64):
 # Import lazily: the exact comparator reuses this file's log intervals.
 from gcd_product_compare import compare
 j=S[0];steps=0
 for i in S[1:]:
  c,_=compare(R[i],R[j],wordbits=wordbits);steps+=1
  if c>0:j=i
 return j,steps

def select(rows,wordbits=64):
 R=[canonical(r)for r in rows]
 if not R:raise ValueError('empty')
 p,M=precision(R,wordbits)
 if p is None:
  j,k=survivor_max(R,list(range(len(R))),wordbits)
  return j,dict(method='gcd+refine',survivors=len(R),precision=None,comparisons=k)
 V=[score(r,p)for r in R];lo=max(a for a,b in V);S=[j for j,(a,b)in enumerate(V)if b>=lo]
 if len(S)==1:return S[0],dict(method='interval',survivors=1,precision=p,gross=M)
 j,k=survivor_max(R,S,wordbits)
 return j,dict(method='interval+gcd',survivors=len(S),precision=p,gross=M,comparisons=k)
