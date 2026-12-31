"""Exact finite controls for reduction of PFA threshold emptiness to
all-word multiplicative predictive-law dominance. No data.
The undecidability is from the cited PFA theorem, not these finite tests."""
from fractions import Fraction as F
from itertools import product
from random import Random

def build(M,accept,pi,theta=F(1,2),lam=F(1,2),eps=F(1,4)):
 n=len(pi);a=len(M);sigma=F(1,2);kappa=(1-sigma)/a;c=lam*theta
 assert lam>0 and lam<1 and 0<theta<1 and 1-c>=lam and 0<eps<1
 assert len(accept)==n and sum(pi)==1 and min(pi)>=0 and all(0<=x<=1 for x in accept)
 assert all(len(A)==n and all(len(r)==n and min(r)>=0 and sum(r)==1 for r in A)for A in M)
 # Raw alphabet: valid PFA symbols 0..a-1, accept A=a, reject R=a+1,
 # reserved common-tail symbol Z=a+2. Generator states include PFA,
 # constant-accept comparator, shared tail, full-support iid, z-only.
 Q,T,N,S=n,n+1,n+2,n+3;K=n+4;Y=a+3;A0=a;R0=a+1;Z0=a+2
 D=[[[F(0) for _ in range(K)]for _ in range(Y)]for _ in range(K)]
 for i in range(n):
  for y in range(a):
   for j,x in enumerate(M[y][i]):D[i][y][j]=kappa*x
  D[i][A0][T]=sigma*accept[i];D[i][R0][T]=sigma*(1-accept[i])
 for y in range(a):D[Q][y][Q]=kappa
 D[Q][A0][T]=sigma*c;D[Q][R0][T]=sigma*(1-c)
 D[T][Z0][T]=F(1);D[S][Z0][S]=F(1)
 prob=(kappa/2,)*a+((1-a*kappa/2)/3,)*3
 for y,x in enumerate(prob):D[N][y][N]=x
 assert all(sum(x for row in h for x in row)==1 for h in D)
 p=[(1-eps)*x for x in pi]+[F(0)]*4;p[N]=eps
 q=[F(0)]*K;q[Q]=1-eps;q[N]=lam*eps;q[S]=(1-lam)*eps
 assert sum(p)==sum(q)==1
 return tuple(tuple(tuple(r)for r in h)for h in D),tuple(p),tuple(q),(A0,R0,Z0)

def law(T,p,w):
 for y in w:
  p=tuple(sum(p[i]*T[i][y][j]for i in range(len(T)))for j in range(len(T)))
 return sum(p)

def acc(M,f,pi,w):
 p=tuple(pi)
 for y in w:
  p=tuple(sum(p[i]*M[y][i][j]for i in range(len(p)))for j in range(len(p)))
 return sum(x*y for x,y in zip(p,f))

def test():
 R=Random(20261231);checks=0;violations=0;lam=F(1,2);theta=F(1,2)
 for i in range(8):
  M=tuple(tuple((x/4,1-x/4) for x in map(F,(R.randrange(1,4),R.randrange(1,4))))for _ in range(2))
  pi=(F(R.randrange(1,4),4),);pi=pi+(1-pi[0],);f=(F(1),F(0))
  T,p,q,(A,B,Z)=build(M,f,pi,theta,lam)
  for h in range(5):
   for w in product(range(5),repeat=h):
    x=law(T,p,w);y=law(T,q,w);assert x>0 and y>0
    j=next((j for j,x0 in enumerate(w)if x0>=2),None)
    bad=(j is not None and w[j]==A and all(x==Z for x in w[j+1:]) and acc(M,f,pi,w[:j])>theta)
    assert (y<lam*x)==bad
    checks+=1;violations+=bad
 # Identity padding retains acceptance and suppresses common full-support noise.
 M=(((F(1),F(0)),(F(0),F(1))),);f=(F(1),F(0));pi=(F(1),F(0))
 T,p,q,(A,B,Z)=build(M,f,pi)
 v=[law(T,q,(0,)*h+(A,))/law(T,p,(0,)*h+(A,)) for h in (0,2,8,32)]
 assert all(F(1,4)<b<a for a,b in zip(v,v[1:])) and v[-1]-F(1,4)<F(1,1<<30)
 print(dict(prefix_controls=checks,precisely_predicted_violations=violations,
   padded_ratios=list(map(str,v))))
if __name__=="__main__":test()
