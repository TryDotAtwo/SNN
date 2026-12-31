"""Exact combinadic codec and precision-cover certificates for finite
predictive convex hulls. Source independent; no fitted data."""
from fractions import Fraction as F
from itertools import combinations,product
from math import comb,factorial

def subset_rank(S):
 S=tuple(S);assert tuple(sorted(set(S)))==S and (not S or S[0]>=0)
 return sum(comb(i,j+1) for j,i in enumerate(S))

def subset_unrank(n,k,z):
 assert 0<=k<=n and 0<=z<comb(n,k)
 O=[];hi=n-1
 for j in range(k,0,-1):
  lo=j-1
  while lo<hi:
   m=(lo+hi+1)//2
   if comb(m,j)<=z:lo=m
   else:hi=m-1
  z-=comb(lo,j);O.append(lo);hi=lo-1
 assert z==0
 return tuple(reversed(O))

class Codec:
 def __init__(self,m,d,D):
  assert m>=1 and d>=1 and D>=1
  self.m=m;self.D=D;self.k=min(m,d,D)
  self.blocks=tuple(comb(m,k)*comb(D-1,k-1)for k in range(1,self.k+1))
  self.size=sum(self.blocks);self.bits=(self.size-1).bit_length()
 def encode(self,S,t):
  S=tuple(S);t=tuple(t);k=len(S)
  assert 1<=k<=self.k and tuple(sorted(set(S)))==S and 0<=S[0]<=S[-1]<self.m
  assert len(t)==k and all(isinstance(x,int)and x>0 for x in t) and sum(t)==self.D
  p=[];x=0
  for a in t[:-1]:x+=a;p.append(x-1)
  return sum(self.blocks[:k-1])+subset_rank(S)*comb(self.D-1,k-1)+subset_rank(p)
 def decode(self,z):
  assert isinstance(z,int)and 0<=z<self.size
  k=1
  for b in self.blocks:
   if z<b:break
   z-=b;k+=1
  a,b=divmod(z,comb(self.D-1,k-1))
  S=subset_unrank(self.m,k,a);p=subset_unrank(self.D-1,k-1,b)
  cuts=(0,)+tuple(x+1 for x in p)+(self.D,)
  t=tuple(v-u for u,v in zip(cuts,cuts[1:]))
  return S,t

def determinant(A):
 n=len(A);a=[list(map(F,r))for r in A];assert all(len(r)==n for r in a)
 v=F(1)
 for j in range(n):
  h=next((i for i in range(j,n)if a[i][j]),None)
  if h is None:return F(0)
  if h!=j:a[h],a[j]=a[j],a[h];v=-v
  r=a[j][j];v*=r
  for i in range(j+1,n):
   q=a[i][j]/r
   if q:a[i]=[x-q*y for x,y in zip(a[i],a[j])]
 return v

def ceil_log2(x):
 assert x>0
 a,b=x.numerator,x.denominator;e=a.bit_length()-b.bit_length()
 if e>=0:v=F(1<<e)
 else:v=F(1,1<<-e)
 return e+int(v<x)

def precision_bound(vertices,epsilon,horizon=None,basis_max_len=None):
 """Vertices represented by d exact independent word coordinates, first 1.
 A positive-volume simplex yields universal deterministic/query-law lower.
 horizon controls uniform finite-horizon repeated rounding upper
 (must cover all selected word lengths for matching lower).
 """
 V=tuple(tuple(map(F,x))for x in vertices);eps=F(epsilon)
 assert V and 0<eps<1
 # Static exact-continuation TV or finite dynamically re-rounded horizon.
 if horizon is None:horizon=1
 else:assert isinstance(horizon,int)and horizon>=1 and isinstance(basis_max_len,int)and 0<=basis_max_len<=horizon
 d=len(V[0]);assert all(len(x)==d and x[0]==1 for x in V)
 # Reference chooses first independent simplex; no need optimum volume.
 witness=None
 for I in combinations(range(len(V)),d):
  v=abs(determinant([V[i]for i in I]))
  if v:witness=I,v;break
 assert witness is not None
 I,det=witness;r=d-1
 if not r:return dict(rank=d,dim=r,lower_bits=0,upper_bits=0,denominator=1,volume_simplex=F(1),witness=I,states=1)
 vol=det/factorial(r);ratio=vol/(2*eps)**r
 L=max(0,ceil_log2(ratio))
 q=F(horizon*r)/eps;D=max(d,(q.numerator+q.denominator-1)//q.denominator)
 C=Codec(len(V),d,D)
 assert F(horizon*r,D)<=eps
 return dict(rank=d,dim=r,lower_bits=L,upper_bits=C.bits,denominator=D,
   volume_simplex=vol,witness=I,states=C.size,upper_tv=F(horizon*r,D))

def test():
 n=0
 for m,D in product(range(1,7),range(1,9)):
  for d in range(1,m+1):
   C=Codec(m,d,D);seen=set()
   for k in range(1,C.k+1):
    for S in combinations(range(m),k):
     for p in combinations(range(1,D),k-1):
      cut=(0,)+p+(D,);t=tuple(b-a for a,b in zip(cut,cut[1:]))
      z=C.encode(S,t);assert z not in seen and C.decode(z)==(S,t);seen.add(z);n+=1
   assert seen==set(range(C.size))
 V=((F(1),F(1,6),F(1,3)),(F(1),F(1,6),F(1,2)),(F(1),F(1,3),F(1,6)),
    (F(1),F(1,3),F(1,2)),(F(1),F(1,2),F(1,6)),(F(1),F(1,2),F(1,3)))
 R=[]
 for k in (4,8,12,16):
  eps=F(1,1<<k);a=precision_bound(V,eps);b=precision_bound(V,eps,horizon=16,basis_max_len=1)
  assert a['lower_bits']<=a['upper_bits'] and b['lower_bits']<=b['upper_bits'];R.append((k,a['lower_bits'],a['upper_bits'],b['upper_bits']))
 print(dict(exhaustive_codec_states=n,precision_examples=R))
if __name__=='__main__':test()
