"""Exact commutative quotient for signed ordered-subsequence interaction kernels.

When every distinct within-gap permutation is present with the same weight,
replace all ordered embeddings by products of binomial counts. Otherwise retain
exact ordered fallback. Visible positions and their order are unchanged.
"""
from collections import defaultdict,Counter
from math import factorial,comb
from bisect import bisect_left
from natural_relational_kernel import positions,occurrences,fact_render
from fractions import Fraction as F
def signature(k,A):
 V=tuple(sorted({a[2]for a in A if a[0]==1}));I={r:i for i,r in enumerate(V)}
 B=tuple(a if a[0]==0 else(1,a[1],I[a[2]])for a in A)
 L=tuple(k[r]for r in V);P=(-1,)+V+(len(k),)
 G=tuple(tuple(sorted(Counter(k[a+1:b]).items()))for a,b in zip(P,P[1:]))
 return L,B,G
def nperms(G):
 q=1
 for g in G:
  r=factorial(sum(n for _,n in g))
  d=1
  for _,n in g:d*=factorial(n)
  q*=r//d
 return q
def compile(K):
 H=defaultdict(list)
 for k,V in K.items():
  for A,c in V.items():H[signature(k,A)].append((k,A,c))
 G={};R=defaultdict(dict)
 for sig,M in H.items():
  if len(M)==nperms(sig[2]) and len({c for k,A,c in M})==1:G[sig]=M[0][2]
  else:
   for k,A,c in M:R[k][A]=c
 return G,dict(R)
def grouped_counts(C,x,g):
 G,R=C;D=positions(x);out=Counter();represented=0;evaluated=0
 for (key,A,gaps),c in G.items():
  for S in occurrences(D,key):
   P=(-1,)+S+(len(x),);m=1
   for a,b,H in zip(P,P[1:],gaps):
    for t,k in H:
     Z=D.get(t,());n=bisect_left(Z,b)-bisect_left(Z,a+1)
     if n<k:m=0;break
     m*=comb(n,k)
    if not m:break
   evaluated+=1
   if m:represented+=m;out[fact_render(S,A,g)]+=c*m
 for k,V in R.items():
  for S in occurrences(D,k):
   for A,c in V.items():out[fact_render(S,A,g)]+=c
 return {z:c for z,c in out.items()if c},dict(group_evaluations=evaluated,represented_embeddings=represented)

def polynomial(terms):
 """Exact multivariate ordinary polynomial dictionary from binomial basis.
 terms: iterable (tuple of nonnegative exponents, integer coefficient).
 """
 terms=tuple(terms);m=len(terms[0][0])if terms else 0;out=defaultdict(F)
 def mul(P,Q):
  R=defaultdict(F)
  for a,c in P.items():
   for b,d in Q.items():R[tuple(x+y for x,y in zip(a,b))]+=c*d
  return {k:v for k,v in R.items()if v}
 zero=(0,)*m
 for ex,c in terms:
  P={zero:F(c)}
  for i,k in enumerate(ex):
   e=tuple(int(j==i)for j in range(m))
   for j in range(k):P=mul(P,{e:F(1),zero:F(-j)})
   z=factorial(k);P={a:v/z for a,v in P.items()}
  for a,v in P.items():out[a]+=v
 return {k:v for k,v in out.items()if v}
def univariate_nonnegative(P,max_evaluations=None):
 """Exact Cauchy-bound integer check; a resource cap can return unresolved."""
 if not P:return dict(status='nonnegative',checks=0,bound=0)
 if max_evaluations is not None and max_evaluations<1:return dict(status='unresolved',checks=0)
 if any(len(a)!=1 for a in P):return dict(status='not_univariate')
 d=max(a[0]for a in P);a=P[(d,)]
 def val(n):return sum(c*n**k for (k,),c in P.items())
 if d==0:return dict(status='nonnegative'if a>=0 else'negative',witness=None if a>=0 else 0,checks=1,bound=0)
 C=1+max((abs(c/a)for (k,),c in P.items()if k<d),default=F(0));bound=-(-C.numerator//C.denominator)
 if a<0:
  n=bound+1;assert val(n)<0;return dict(status='negative',witness=n,checks=1,bound=bound)
 checked=0
 for n in range(bound+1):
  if max_evaluations is not None and checked>=max_evaluations:return dict(status='unresolved',checks=checked,bound=bound)
  checked+=1
  if val(n)<0:return dict(status='negative',witness=n,checks=checked,bound=bound)
 return dict(status='nonnegative',checks=checked,bound=bound)

def group_polynomials(C):
 G,R=C;M=defaultdict(list);blocked={signature(k,A)[:2]for k,V in R.items()for A in V}
 for (key,A,g),c in G.items():M[key,A].append((g,c))
 out={}
 for key,L in M.items():
  if key in blocked:continue
  variables=tuple(sorted({(i,t)for g,c in L for i,H in enumerate(g)for t,k in H}))
  T=[]
  for g,c in L:
   z={(i,t):k for i,H in enumerate(g)for t,k in H}
   T.append((tuple(z.get(v,0)for v in variables),c))
  out[key]=(variables,polynomial(T))
 return out
def control():
 from signed_relational_mobius import fit,counts
 from itertools import product
 import time
 def target(x):
  Y=[];m=0
  for i,a in enumerate(x):
   if a=='b':m+=1
   if a=='a':
    for _ in range((m-1)**2):
     if Y:Y.append(';')
     Y.extend(('u','p'+str(i)))
  return tuple(Y)
 P=[(x,target(x))for n in range(4)for x in product('ab',repeat=n)]
 M,r=fit(P,30);d,g,K,o=M;C=compile(K);H=group_polynomials(C)
 assert not C[1] and len(H)==1
 V,Q=next(iter(H.values()));cert=univariate_nonnegative(Q);assert cert['status']=='nonnegative'
 x=tuple('ba'*64)
 t=time.perf_counter();a=counts(K,x,g);t0=time.perf_counter()-t
 t=time.perf_counter();b,stats=grouped_counts(C,x,g);t1=time.perf_counter()-t
 assert a==b
 return dict(groups=len(C[0]),ordered_fallback=len(C[1]),variables=V,polynomial={str(k):str(v)for k,v in Q.items()},certificate=cert,input=len(x),raw_facts=sum(a.values()),direct_seconds=t0,grouped_seconds=t1,**stats)
if __name__=='__main__':
 import json;print(json.dumps(control()))
