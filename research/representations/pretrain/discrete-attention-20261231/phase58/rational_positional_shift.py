"""Exact minimal rational shift realization of a real rational PSD Toeplitz Gram.
No Fourier angle, predefined operator, or position-specific fit. Positive
metric is part of representation; rational reflection list implements shift.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
from adaptive_signed_precision import delta_len,ceil_log2,round_dyadic

def dot(x,y):return sum((a*b for a,b in zip(x,y)),F(0))
def mv(A,x):return tuple(dot(row,x)for row in A)
def inverse(A):
 n=len(A);B=[list(map(F,row))+[F(i==j)for j in range(n)]for i,row in enumerate(A)]
 for j in range(n):
  k=next((i for i in range(j,n)if B[i][j]),None)
  if k is None:raise ValueError('singular')
  B[j],B[k]=B[k],B[j];q=B[j][j];B[j]=[x/q for x in B[j]]
  for i in range(n):
   if i!=j and B[i][j]:
    q=B[i][j];B[i]=[a-q*b for a,b in zip(B[i],B[j])]
 return tuple(tuple(row[n:])for row in B)
def metric(G,x,y):return dot(x,mv(G,y))
def reflection(x,w,l):return tuple(a-dot(l,x)*b for a,b in zip(x,w))
class LinearSpan:
 def __init__(self):self.P={}
 def add(self,x):
  v=list(map(F,x))
  for j,row in sorted(self.P.items()):
   q=v[j]
   if q:v=[a-q*b for a,b in zip(v,row)]
  j=next((j for j,a in enumerate(v)if a),None)
  if j is None:return False
  q=v[j];self.P[j]=tuple(a/q for a in v);return True

def nullspace(A,n):
 A=[list(map(F,row))for row in A];J=[];k=0
 for j in range(n):
  i=next((i for i in range(k,len(A))if A[i][j]),None)
  if i is None:continue
  A[i],A[k]=A[k],A[i];q=A[k][j];A[k]=[x/q for x in A[k]]
  for i in range(len(A)):
   if i!=k and A[i][j]:
    q=A[i][j];A[i]=[x-q*y for x,y in zip(A[i],A[k])]
  J.append(j);k+=1
 R=[]
 for j in range(n):
  if j in J:continue
  x=[F(0)]*n;x[j]=1
  for i,h in enumerate(J):x[h]=-A[i][j]
  R.append(tuple(x))
 return R

def partial_reflections(G,pairs):
 """Minimum # rational metric reflections extending a partial isometry.
 Start with its fixed domain ker(F-I), then any rational complement.
 """
 S=LinearSpan();P=[]
 for x,y in pairs:
  if S.add(x):P.append((x,y))
 n=len(P);d=len(G)
 D=tuple(tuple(x[i]-y[i]for x,y in P)for i in range(d))
 N=nullspace(D,n);k=n-len(N);J=LinearSpan();B=[]
 for c in N+[tuple(F(i==j)for i in range(n))for j in range(n)]:
  if J.add(c):B.append(c)
 R=[]
 for c in B:
  x=tuple(sum(q*v[i]for q,(v,w)in zip(c,P))for i in range(d))
  y=tuple(sum(q*w[i]for q,(v,w)in zip(c,P))for i in range(d));v=x
  for w,l in R:v=reflection(v,w,l)
  if v==y:continue
  w=tuple(a-b for a,b in zip(v,y));den=metric(G,w,w)
  assert den>0 and metric(G,v,v)==metric(G,y,y)
  l=tuple(2*a/den for a in mv(G,w));R.append((w,l))
 assert len(R)==k
 return tuple(R)

class Positional:
 def __init__(self,G,v,V,reflections):
  self.G=G;self.v=v;self.V=V;self.R=tuple(reflections);self.rank=len(v)
 def apply(self,x,inverse=False):
  for w,l in (reversed(self.R)if inverse else self.R):x=reflection(x,w,l)
  return x
 def signed_kernel(self,n):
  x=self.v
  for _ in range(abs(n)):x=self.apply(x,n<0)
  return metric(self.G,self.v,x)
 def rounded_step(self,x,t,eps,H=None,inverse=False):
  # ||round error||_G^2 <= rank*trace(G)*2^(-2p-2).
  if self.rank==0:return (),0
  eps=F(eps)
  if eps<=0 or t<1:raise ValueError('precision contract')
  q=self.rank*sum(self.G[i][i]for i in range(self.rank))/(4*eps*eps)
  if H is None:p=max(0,(ceil_log2(q)+1)//2+delta_len(t))
  else:
   if not 1<=t<=H:raise ValueError('horizon')
   p=max(0,(ceil_log2(q*H*H)+1)//2)
  return tuple(round_dyadic(z,p)for z in self.apply(x,inverse)),p

def realize_gram(T,pairs):
 """Any rational symmetric PSD Gram and isometric correspondence pairs.
 Returns minimal ambient metric, coordinates, and reflection word; validates
 the full pair-subspace Gram equality, not just individual norms."""
 T=tuple(tuple(map(F,row))for row in T);n=len(T)
 if not n or any(len(row)!=n for row in T)or any(T[i][j]!=T[j][i]for i,j in product(range(n),repeat=2)):raise ValueError('Gram')
 pairs=tuple(pairs)
 if any(not 0<=a<n or not 0<=b<n for a,b in pairs):raise ValueError('pair index')
 if any(T[a][b]!=T[c][d]for a,c in pairs for b,d in pairs):raise ValueError('not isometric')
 J=[];G=();I=()
 for i in range(n):
  b=tuple(T[j][i]for j in J);x=mv(I,b);r=T[i][i]-dot(x,b)
  if r<0:raise ValueError('not PSD')
  if r>0:
   J.append(i);G=tuple(tuple(T[a][b]for b in J)for a in J);I=inverse(G)
 V=tuple(mv(I,tuple(T[j][i]for j in J))for i in range(n))
 if any(metric(G,V[i],V[j])!=T[i][j]for i,j in product(range(n),repeat=2)):raise ValueError('not PSD')
 R=partial_reflections(G,((V[a],V[b])for a,b in pairs))
 M=Positional(G,V[0],V,R)
 assert all(M.apply(V[a])==V[b]for a,b in pairs)
 assert len(R)<=len(G)
 return M

def realize(K):
 K=tuple(map(F,K));n=len(K)
 if not n:raise ValueError('empty')
 T=tuple(tuple(K[abs(i-j)]for j in range(n))for i in range(n))
 return realize_gram(T,((i,i+1)for i in range(n-1)))

def block_realize(K):
 """K[n]_(a,b)=<v_(0,a),v_(n,b)> for n>=0, K[-n]=K[n]^T.
 General rational block Toeplitz PSD; all content channels share U.
 """
 K=tuple(tuple(tuple(map(F,row))for row in A)for A in K)
 if not K or not K[0]:raise ValueError('empty')
 d=len(K[0]);H=len(K)-1
 if any(len(A)!=d or any(len(row)!=d for row in A)for A in K):raise ValueError('shape')
 idx=list(product(range(H+1),range(d)))
 T=tuple(tuple(K[s-t][a][b]if s>=t else K[t-s][b][a]for s,b in idx)for t,a in idx)
 return realize_gram(T,((t*d+a,(t+1)*d+a)for t in range(H)for a in range(d)))
