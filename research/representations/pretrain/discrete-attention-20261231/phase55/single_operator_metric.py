"""Exact rational one-map contraction metric with minimal slack rank.
No approximate eigendecomposition. Schur stability and reciprocal unit
factors are certified over Q; observability on irreducible fields.
"""
from signed_hankel_native import F,mm,tr,spd,psd,nullspace,solve,contractive
from rational_positional_shift import inverse,mv
from itertools import product
import sympy as S
x=S.Symbol('x');y=S.Symbol('y')
def I(n):return tuple(tuple(F(i==j)for j in range(n))for i in range(n))
def mat(A):return tuple(tuple(map(F,r))for r in A)
def add(A,B,sgn=1):return tuple(tuple(a+sgn*b for a,b in zip(u,v))for u,v in zip(A,B))
def mscale(A,q):return tuple(tuple(q*a for a in r)for r in A)
def rank(A):
 if not A:return 0
 from signed_hankel_native import rref
 return len(rref(A,len(A[0]))[1])
def char(A):return S.Poly(S.Matrix(A).charpoly(x).as_expr(),x,domain=S.QQ)
def schur_stable(p):
 a=list(map(F,p.all_coeffs()))
 while len(a)>1:
  if abs(a[-1])>=abs(a[0]):return False
  q=[a[0]*u-a[-1]*v for u,v in zip(a,reversed(a))];assert q[-1]==0
  a=q[:-1]
 return bool(a[0])
def unit_factor(p):
 a=list(map(F,p.all_coeffs()));n=p.degree()
 if n==1:return abs(a[1])==abs(a[0])
 if n%2 or a!=a[::-1]:return False
 h=n//2;u=S.Poly(2,y,domain=S.QQ);v=S.Poly(y,y,domain=S.QQ);q=S.Poly(a[h],y,domain=S.QQ)
 for k in range(1,h+1):
  q+=v*S.Rational(a[h-k].numerator,a[h-k].denominator)
  u,v=v,S.Poly(y,y,domain=S.QQ)*v-u
 return q.degree()==h and q.count_roots(-2,2)==h
def poly_eval(p,A):
 n=len(A);J=I(n);R=mscale(J,0)
 for q in p.all_coeffs():R=add(mm(R,A),mscale(J,F(q)))
 return R
def factors(A):return S.factor_list(char(A))[1]
def field_rank(A,C,p):
 d=len(A);Q=S.Poly(x,x,domain=S.QQ)
 def P(q):return S.Poly(q,x,domain=S.QQ)
 W=[[P(S.Rational(a.numerator,a.denominator))-(Q if i==j else P(0))for j,a in enumerate(r)]for i,r in enumerate(A)]
 W+=[[P(S.Rational(a.numerator,a.denominator))for a in r]for r in C]
 W=[[v.rem(p)for v in r]for r in W]
 k=0
 for j in range(d):
  i=next((i for i in range(k,len(W))if not W[i][j].is_zero),None)
  if i is None:continue
  W[i],W[k]=W[k],W[i];q=S.invert(W[k][j],p);W[k]=[(v*q).rem(p)for v in W[k]]
  for i in range(k+1,len(W)):
   u=W[i][j]
   if not u.is_zero:W[i]=[(a-u*b).rem(p)for a,b in zip(W[i],W[k])]
  k+=1
 return k
def lyap_matrix(A):
 d=len(A);idx=list(product(range(d),repeat=2))
 return tuple(tuple(F((i,j)==(u,v))-A[u][i]*A[v][j]for u,v in idx)for i,j in idx)
def stable_metric(A):
 d=len(A)
 if not d:return (),0,dict(observer=())
 if not schur_stable(char(A)):raise ValueError('not stable')
 fs=[p for p,_ in factors(A)];R=[field_rank(A,(),p)for p in fs];m=max(d-r for r in R);C=[];trials=0
 # Deterministic moment curve hits a generic row on every residual eigenspace.
 # Each nonzero eigenspace gives <=d-1 forbidden integer t, total <=s(d-1).
 for _ in range(m):
  found=False
  for t in range(len(fs)*(d-1)+1):
   c=tuple(F(t)**j for j in range(d));K=[field_rank(A,C+[c],p)for p in fs];trials+=1
   if all(a==d or b==a+1 for a,b in zip(R,K)):
    C.append(c);R=K;found=True;break
  assert found
 assert all(r==d for r in R)
 D=mm(tr(C),C);L=lyap_matrix(A);v=solve(L,tuple(a for row in D for a in row),d*d);assert v is not None
 G=tuple(tuple(v[i*d+j]for j in range(d))for i in range(d))
 assert spd(G)and add(G,mm(mm(tr(A),G),A),-1)==D and rank(D)==m
 return G,m,dict(observer=tuple(C),trials=trials,irreducible_factors=len(fs))
def peripheral_metric(A):
 d=len(A)
 if not d:return ()
 L=lyap_matrix(A);n=d*d;E=I(n);Z=(F(0),)*n
 # Cesaro projection I onto ker L along im L: G in ker L, G+L H=I.
 A1=[a+Z for a in L]+[a+b for a,b in zip(E,L)]
 b=Z+tuple(F(i==j)for i in range(d)for j in range(d))
 v=solve(A1,b,2*n);assert v is not None
 G=tuple(tuple(v[i*d+j]for j in range(d))for i in range(d))
 assert spd(G) and mm(mm(tr(A),G),A)==G
 return G
def compile(A):
 A=mat(A);d=len(A)
 if not d:return (),dict(slack_rank=0)
 if any(len(r)!=d for r in A):raise ValueError('square')
 fs=factors(A);P=S.Poly(1,x,domain=S.QQ);Q=P
 for p,k in fs:
  if schur_stable(p):P*=p**k
  elif unit_factor(p):
   if len(nullspace(poly_eval(p,A),d))!=p.degree()*k:raise ValueError('unit eigenvalue not semisimple')
   Q*=p**k
  else:raise ValueError('not power bounded')
 B=nullspace(poly_eval(P,A),d);C=nullspace(poly_eval(Q,A),d);s=len(B);n=len(C);assert s+n==d
 X=tuple(zip(*(B+C)));Y=inverse(X);T=mm(mm(Y,A),X)
 U=tuple(tuple(T[i][j]for j in range(s))for i in range(s));V=tuple(tuple(T[s+i][s+j]for j in range(n))for i in range(n))
 assert all(T[i][j]==0 for i in range(d)for j in range(d)if (i<s)!=(j<s))
 G,m,stats=stable_metric(U);H=peripheral_metric(V)
 K=tuple(tuple(G[i][j]if i<s and j<s else H[i-s][j-s]if i>=s and j>=s else F(0)for j in range(d))for i in range(d))
 Z=mm(mm(tr(Y),K),Y)
 D=add(Z,mm(mm(tr(A),Z),A),-1)
 assert spd(Z) and psd(D)and rank(D)==m
 return Z,dict(stable_dimension=s,peripheral_dimension=n,slack_rank=m,stable=stats)
def control():
 # Arbitrary similarity of stable distinct+repeated and rational rotation.
 A=((F(1,2),F(0),F(0),F(0),F(0)),(F(0),F(1,3),F(0),F(0),F(0)),(F(0),F(0),F(1,3),F(0),F(0)),(F(0),F(0),F(0),F(3,5),F(-4,5)),(F(0),F(0),F(0),F(4,5),F(3,5)))
 X=tuple(tuple(F(1 if i==j else 1 if j==i+1 else 0)for j in range(5))for i in range(5))
 A=mm(mm(X,A),inverse(X));G,r=compile(A);assert r['slack_rank']==2
 for A in (((F(2),),),((F(1),F(1)),(F(0),F(1)))):
  try:compile(A)
  except ValueError:pass
  else:raise AssertionError('not power bounded')
 return r
if __name__=='__main__':print(control())
