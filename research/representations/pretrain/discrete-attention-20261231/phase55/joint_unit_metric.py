"""Complete rational common metric solver for finite unit-determinant maps.
If a common SPD contraction metric exists these maps are all isometries.
Exact averaged conjugation/Cesaro projection, no nullspace sampling.
"""
from signed_hankel_native import F,mm,tr,det,spd,solve
from single_operator_metric import I,add,mscale
from itertools import product

def compile(As):
 As=tuple(tuple(tuple(map(F,r))for r in A)for A in As)
 if not As:raise ValueError('dimension required for empty menu')
 d=len(As[0]);n=d*d
 if any(len(A)!=d or any(len(r)!=d for r in A)or abs(det(A))!=1 for A in As):raise ValueError('unit-determinant class')
 idx=list(product(range(d),repeat=2));J=I(n);Z=(F(0),)*n
 L=tuple(tuple(F((i,j)==(u,v))-sum(A[u][i]*A[v][j]for A in As)/len(As)for u,v in idx)for i,j in idx)
 A1=[a+Z for a in L]+[a+b for a,b in zip(J,L)]
 b=Z+tuple(F(i==j)for i,j in idx);v=solve(A1,b,2*n)
 if v is None:return None
 G=tuple(tuple(v[i*d+j]for j in range(d))for i in range(d))
 return G if spd(G)and all(mm(mm(tr(A),G),A)==G for A in As)else None

def control():
 from rational_positional_shift import inverse
 X=((F(2),F(1)),(F(0),F(1)));Y=inverse(X)
 R=((F(3,5),F(-4,5)),(F(4,5),F(3,5)));S=((F(1),F(0)),(F(0),F(-1)))
 As=tuple(mm(mm(X,A),Y)for A in (R,S))
 G=compile(As);assert G is not None
 bad=(((F(1),F(1)),(F(0),F(1))),)
 assert compile(bad) is None
 return dict(noncommuting_positive=True,unit_shear_negative=True,metric=G)
if __name__=='__main__':print(control())
