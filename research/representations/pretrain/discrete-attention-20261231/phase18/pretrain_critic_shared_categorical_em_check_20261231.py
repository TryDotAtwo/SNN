"""Exact finite independent controls for collapsed categorical EM.
No corpus access, model fit, or heldout data. Small algebraic fixtures only.
"""
from fractions import Fraction as F
from math import lcm
from itertools import product
from random import Random

def pbuild(w,Q):
 return [tuple(sum(w[h][r]*Q[r][y] for r in range(len(Q))) for y in range(3)) for h in range(len(w))]
def factors_cmp(a,b,W):
 # Compare sum W log(a/b) exactly by clearing positive rational exponents.
 l=lcm(*(n.denominator for n in W.values())) if W else 1
 z=F(1)
 for k,n in W.items():
  if n:
   z*=(a[k]/b[k])**int(n*l)
 return z
def compositions(D,k=3):
 if k==1:yield (D,);return
 for x in range(D+1):
  for y in compositions(D-x,k-1):yield (x,)+y
def check():
 rng=Random(90);n=0;strict=0;zero=0;cmp=0
 for trial in range(24):
  def dist(k):
   a=[1]*k; a[rng.randrange(k)]+=1;return tuple(F(x,k+1) for x in a)
  Q=[dist(3),dist(3),dist(3)]
  w=[(F(1,3),F(1,3),F(1,3)) for _ in range(2)]
  P=pbuild(w,Q);H=len(w);G=(1,2)
  A={(h,y):w[h][0]*Q[0][y] for h in range(H) for y in range(3)}
  B=[w[h][1]+w[h][2] for h in range(H)]
  # One ordinary draw and one success conditioned on S. Native alternative
  # has fixed probability g for this actual whole raw observation.
  y0=rng.randrange(3);S={rng.randrange(3),rng.randrange(3)};y1=min(S)
  g=F(1,3);native_const=P[0][y0]*P[1][y1]/sum(P[1][y] for y in S)
  def obs(T):
   return g*native_const+(1-g)*T[0][y0]*T[1][y1]/sum(T[1][y] for y in S)
  old=obs(P);pb=(old-g*native_const)/old
  W={(h,y):F(0) for h in range(H) for y in range(3)}
  W[0,y0]+=pb;W[1,y1]+=pb
  for y in set(range(3))-S:W[1,y]+=pb*P[1][y]/sum(P[1][z] for z in S)
  # Original row-complete counts for strength comparison.
  U={(h,r,y):W[h,y]*w[h][r]*Q[r][y]/P[h][y] for h in range(H) for r in range(3) for y in range(3)}
  oldmap={(h,y):P[h][y] for h in range(H) for y in range(3)}
  D=rng.randint(1,5)
  def val(m):return {(h,y):A[h,y]+B[h]*F(m[y],D) for h in range(H) for y in range(3)}
  def exact_score(m):return factors_cmp(val(m),oldmap,W)
  # Greedy separable marginal versus all ticket assignments.
  m=[0]*3
  for _ in range(D):
   scores=[]
   for y in range(3):
    M=m.copy();M[y]+=1
    scores.append(factors_cmp(val(M),val(m),W))
   y=max(range(3),key=lambda y:(scores[y],-y));m[y]+=1
  best=exact_score(m)
  for q in compositions(D):
   C=val(q);co=factors_cmp(C,oldmap,W);assert co<=best;cmp+=1
   T=[tuple(C[h,y] for y in range(3)) for h in range(H)]
   L=lcm(*(u.denominator for u in W.values()))
   actual=(obs(T)/old)**L
   assert actual>=co
   strict+=actual>co
   # Compare the two surrogate bounds on a common integer exponent if finite.
   Dq=tuple(F(t,D) for t in q)
   u0={(h,r,y):Q[r][y] for h in range(H) for r in range(3) for y in range(3)}
   u1={(h,r,y):(Q[r][y] if r==0 else Dq[y]) for h in range(H) for r in range(3) for y in range(3)}
   if any(U[k] and not u1[k] for k in U):zero+=1
   else:
    # Test Jensen at the individual old context/label categorical emission.
    # This avoids excessive denominators from redundant global common powers.
    for h,y in W:
     if not W[h,y]:continue
     post=[w[h][r]*Q[r][y]/P[h][y] for r in range(3)]
     K=lcm(*(v.denominator for v in post));z=F(1)
     for r,v in enumerate(post):z*=(u1[h,r,y]/Q[r][y])**int(v*K)
     assert (C[h,y]/P[h][y])**K>=z
   n+=1
 return dict(fixtures=24,assignments=n,greedy_exhaustive_comparisons=cmp,strict_marginal_certificate=strict,finite_collapsed_but_infinite_row_certificate=zero)
if __name__=='__main__':print(check())
