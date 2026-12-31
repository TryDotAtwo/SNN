"""Select complete algebraic metric synthesis where structure permits.
No presumed common metric for arbitrary noncommuting contractions.
"""
from signed_hankel_native import F,mm,tr,det,spd,contractive,solve,shared_metric,nullspace
from single_operator_metric import I,add,lyap_matrix,factors,schur_stable,unit_factor,poly_eval,compile as single
from joint_unit_metric import compile as unit
from rational_positional_shift import inverse
from itertools import product
import sympy as S
from single_operator_metric import x

def split(A):
 d=len(A);P=S.Poly(1,x,domain=S.QQ);Q=P
 for p,k in factors(A):
  if schur_stable(p):P*=p**k
  elif unit_factor(p):
   if len(nullspace(poly_eval(p,A),d))!=p.degree()*k:raise ValueError('not power bounded')
   Q*=p**k
  else:raise ValueError('not power bounded')
 B=nullspace(poly_eval(P,A),d);C=nullspace(poly_eval(Q,A),d);assert len(B)+len(C)==d
 return B,C

def transform(As,X):
 Y=inverse(X)
 return tuple(mm(mm(Y,A),X)for A in As),Y

def common_commuting(As):
 """Exact rational common metric iff all commuting maps power bounded."""
 d=len(As[0])
 # Recurse on rational joint stable/peripheral invariant blocks.
 for A in As:
  B,C=split(A)
  if B and C:
   s=len(B);n=len(C);X=tuple(zip(*(B+C)));T,Y=transform(As,X)
   assert all(A[i][j]==0 for A in T for i in range(d)for j in range(d)if (i<s)!=(j<s))
   L=tuple(tuple(tuple(A[i][j]for j in range(s))for i in range(s))for A in T)
   R=tuple(tuple(tuple(A[s+i][s+j]for j in range(n))for i in range(n))for A in T)
   G=common_commuting(L);H=common_commuting(R)
   K=tuple(tuple(G[i][j]if i<s and j<s else H[i-s][j-s]if i>=s and j>=s else F(0)for j in range(d))for i in range(d))
   return mm(mm(tr(Y),K),Y)
 G=I(d);n=d*d;J=I(n);Z=(F(0),)*n
 for A in As:
  B,C=split(A);L=lyap_matrix(A);b=tuple(v for r in G for v in r)
  if B:
   q=solve(L,b,n);assert q is not None
  else:
   q=solve([r+Z for r in L]+[r+s for r,s in zip(J,L)],Z+b,2*n);assert q is not None
  G=tuple(tuple(q[i*d+j]for j in range(d))for i in range(d))
 assert spd(G)and all(contractive(G,A)for A in As)
 return G

def choose(As,d):
 A=tuple(tuple(tuple(map(F,r))for r in m)for m in As)
 if not A:return I(d),dict(method='empty identity',status='exact')
 if len(A)==1:
  try:G,k=single(A[0]);return G,dict(method='single minimum slack',status='exact',details=k)
  except ValueError:return None,dict(method='single',status='infeasible')
 if all(abs(det(a))==1 for a in A):
  G=unit(A);return G,dict(method='unit determinant common',status='exact'if G is not None else'infeasible')
 if all(mm(a,b)==mm(b,a)for a,b in product(A,repeat=2)):
  try:G=common_commuting(A);return G,dict(method='commuting common',status='exact')
  except ValueError:return None,dict(method='commuting common',status='infeasible')
 G=shared_metric(A,d);return G,dict(method='generic rational witness',status='exact'if G is not None else'unresolved')
