"""Exact all-ordered hidden-support count compilation, avoiding latent embeddings.

Every concrete visible embedding admits a product of ordered subsequence counts
in disjoint gaps. Coefficients may be signed; aggregate before validity test.
Uses actual sorted source occurrence lists, sparse prefix accumulation, exact
binomial specialization for repeated labels, and per-call memoized identical queries.
"""
from collections import Counter
from bisect import bisect_left,bisect_right
from math import comb
from natural_relational_kernel import positions,occurrences,fact_render

def normalize(k,A):
 V=tuple(sorted({a[2]for a in A if a[0]==1}));I={r:i for i,r in enumerate(V)}
 B=tuple(a if a[0]==0 else(1,a[1],I[a[2]])for a in A)
 P=(-1,)+V+(len(k),)
 return tuple(k[r]for r in V),B,tuple(k[a+1:b]for a,b in zip(P,P[1:]))
def compile(K):return [(normalize(k,A),c)for k,V in K.items()for A,c in V.items()]
def subsequence_count(D,key,l,r):
 if not key:return 1
 def loc(w):
  Z=D.get(w,());return Z[bisect_left(Z,l):bisect_left(Z,r)]
 if len(set(key))==1:
  n=len(loc(key[0]));return comb(n,len(key))if n>=len(key)else 0
 P=loc(key[0]);W=[1]*len(P)
 for t in key[1:]:
  Q=loc(t);Z=[];j=0;s=0
  for q in Q:
   while j<len(P)and P[j]<q:s+=W[j];j+=1
   Z.append(s)
  P,W=Q,Z
  if not any(W):return 0
 return sum(W)
def compiled_counts(C,x,g):
 D=positions(x);memo={};out=Counter();v=represented=0
 for (key,A,segments),c in C:
  for S in occurrences(D,key):
   P=(-1,)+S+(len(x),);n=1;v+=1
   for a,b,w in zip(P,P[1:],segments):
    if not w:continue
    q=w,a+1,b
    if q not in memo:memo[q]=subsequence_count(D,*q)
    n*=memo[q]
    if n==0:break
   if n:represented+=n;out[fact_render(S,A,g)]+=c*n
 return {z:c for z,c in out.items()if c},dict(visible_evaluations=v,hidden_embeddings_represented=represented,distinct_gap_queries=len(memo))
def control():
 from itertools import product,combinations
 from signed_relational_mobius import fit,counts
 import time
 checks=0
 for x in (x for n in range(5)for x in product('ab',repeat=n)):
  D=positions(x)
  for l in range(len(x)+1):
   for r in range(l,len(x)+1):
    for k in (k for m in range(4)for k in product('ab',repeat=m)):
     n=sum(tuple(x[j]for j in S)==k for S in combinations(range(l,r),len(k)))
     assert subsequence_count(D,k,l,r)==n;checks+=1
 def target(x):
  Y=[];b=bc=0
  for i,a in enumerate(x):
   if a=='b':b+=1
   elif a=='c':bc+=b
   elif a=='a':
    for _ in range(bc):
     if Y:Y.append(';')
     Y.extend(('u','p'+str(i)))
  return tuple(Y)
 P=[(x,target(x))for n in range(5)for x in product('abc',repeat=n)]
 M,r=fit(P,30);assert M is not None
 d,g,K,o=M;C=compile(K)
 assert K=={('b','c','a'):{((0,'u'),(1,('p',''),2)):1}}
 x=tuple('bca'*40)
 t=time.perf_counter();a=counts(K,x,g);t0=time.perf_counter()-t
 t=time.perf_counter();b,s=compiled_counts(C,x,g);t1=time.perf_counter()-t
 assert a==b
 return dict(controls=checks,wire=r['wire'],input=len(x),raw_facts=sum(a.values()),direct_seconds=t0,compiled_seconds=t1,**s)
if __name__=='__main__':
 import json;print(json.dumps(control()))
