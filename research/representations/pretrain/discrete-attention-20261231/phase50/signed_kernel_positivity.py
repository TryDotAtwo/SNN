"""Exact sufficient/global univariate positivity certificates for signed kernels.

Universal positivity over arbitrary alphabets/orders is undecidable by the
Diophantine reduction implemented as a finite binomial-basis translation below.
No heuristic clipping, no complete general positivity claim.
"""
from collections import defaultdict
from fractions import Fraction as F
from math import comb,isqrt
from itertools import product
from commutative_kernel_compiler import group_polynomials,signature,univariate_nonnegative
def mul(P,Q):
 R=defaultdict(F)
 for a,c in P.items():
  for b,d in Q.items():R[tuple(x+y for x,y in zip(a,b))]+=c*d
 return {a:c for a,c in R.items()if c}
def sub(P,Q):
 R=defaultdict(F,P)
 for a,c in Q.items():R[a]-=c
 return {a:c for a,c in R.items()if c}
def rootq(c):
 if c<0:return None
 a,b=isqrt(c.numerator),isqrt(c.denominator)
 return F(a,b)if a*a==c.numerator and b*b==c.denominator else None
def square(P):
 if not P:return {}
 # graded lex is multiplicative and total with finite predecessor set at
 # fixed degree; degree of a rational polynomial square is exactly doubled.
 def key(a):return sum(a),a
 e=max(P,key=key);c=P[e];r=rootq(c)
 if r is None or any(x%2 for x in e):return None
 a=tuple(x//2 for x in e);Q={a:r};d=sum(a)
 while True:
  R=sub(P,mul(Q,Q))
  if not R:return Q
  b=max(R,key=key);v=tuple(x-y for x,y in zip(b,a))
  if any(x<0 for x in v)or sum(v)>d or key(v)>=key(a)or v in Q:return None
  Q[v]=R[b]/(2*r)

def certify(C,max_evaluations=None):
 G,R=C;H=group_polynomials(C);P=defaultdict(list)
 for sig,c in G.items():P[sig[:2]].append(c)
 for k,V in R.items():
  for A,c in V.items():P[signature(k,A)[:2]].append(c)
 out={}
 for key,L in P.items():
  if all(c>=0 for c in L):out[key]=dict(status='nonnegative',method='nonnegative kernel coefficients');continue
  if key not in H:out[key]=dict(status='unresolved',method='ordered noncommutative remainder');continue
  V,Q=H[key]
  if not V:
   a=Q.get((),0);out[key]=dict(status='nonnegative'if a>=0 else'negative',method='constant');continue
  if all(c>=0 for c in Q.values()):
   out[key]=dict(status='nonnegative',method='nonnegative monomials');continue
  S=square(Q)
  if S is not None:
   assert mul(S,S)==Q
   out[key]=dict(status='nonnegative',method='rational square',certificate=S);continue
  if len(V)==1:
   out[key]=dict(method='univariate exact',**univariate_nonnegative(Q,max_evaluations));continue
  out[key]=dict(status='unresolved',method='no complete multivariate certificate')
 return out

def finite_difference_coefficients(p,degrees):
 """Newton expansion of a polynomial in binomial basis with integer coefficients.
 Degree bounds are mathematical input, not estimated from samples.
 """
 R={}
 for a in product(*(range(n+1)for n in degrees)):
  c=0
  for b in product(*(range(n+1)for n in a)):
   q=(-1)**sum(x-y for x,y in zip(a,b))
   for x,y in zip(a,b):q*=comb(x,y)
   c+=q*p(*b)
  if c:R[a]=c
 return R
def commutative_value(B,N):
 return sum(c*prod_comb(N,a)for a,c in B.items())
def prod_comb(N,a):
 p=1
 for x,y in zip(N,a):p*=comb(x,y)if x>=y else 0
 return p
def control():
 # Finite constructive reduction sample: q=(n-m-1)^2-1, negative iff
 # integer polynomial P=n-m-1 vanishes. General undecidability is theorem,
 # not inferred from this finite control.
 f=lambda n,m:(n-m-1)**2-1;B=finite_difference_coefficients(f,(2,2))
 N=0
 for n,m in product(range(8),repeat=2):
  assert commutative_value(B,(n,m))==f(n,m);N+=1
 # Exact rational polynomial square recovery and negative univariate witness.
 P={(2,0):F(1),(1,1):F(-2),(0,2):F(1)};Q=square(P);assert Q is not None and mul(Q,Q)==P
 bad=univariate_nonnegative({(2,):F(1),(1,):F(-2)});assert bad['status']=='negative'
 return dict(finite_difference_controls=N,terms={str(a):c for a,c in B.items()},square={str(a):str(c)for a,c in Q.items()},negative_control=bad)
if __name__=='__main__':
 import json;print(json.dumps(control()))
