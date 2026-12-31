"""Overlap shuffle algebra of subsequence counts, triangular Lyndon compiler.

The leading shuffle term yields a graded-lex triangular polynomial conversion.
Lower-length overlap terms are exact, not dropped. A budgeted caller can retain
the direct ordered kernel; source reference has no universal cost claim.
"""
from functools import lru_cache
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import product,combinations

@lru_cache(None)
def star(u,v):
 if not u:return {v:1}
 if not v:return {u:1}
 a,b=u[0],v[0];R=Counter()
 for w,c in star(u[1:],v).items():R[(a,)+w]+=c
 for w,c in star(u,v[1:]).items():R[(b,)+w]+=c
 if a==b:
  for w,c in star(u[1:],v[1:]).items():R[(a,)+w]+=c
 return dict(R)
def series_mul(P,Q):
 R=defaultdict(F)
 for u,c in P.items():
  for v,d in Q.items():
   for w,k in star(u,v).items():R[w]+=c*d*k
 return {w:c for w,c in R.items()if c}
def factors(w):
 # Duval Chen-Fox-Lyndon factorization, nonincreasing lexical factors.
 i=0;R=[]
 while i<len(w):
  j=i+1;k=i
  while j<len(w)and w[k]<=w[j]:
   if w[k]<w[j]:k=i
   else:k+=1
   j+=1
  p=j-k
  while i<=k:R.append(w[i:i+p]);i+=p
 return tuple(R)
def grade(w):return len(w),w
def poly_mul(P,Q):
 R=defaultdict(F)
 for u,c in P.items():
  for v,d in Q.items():R[tuple(sorted(u+v))]+=c*d
 return {w:c for w,c in R.items()if c}
@lru_cache(None)
def word_polynomial(w):
 if not w:return {():F(1)}
 L=factors(w)
 if len(L)==1:return {(w,):F(1)}
 S={():F(1)}
 for l in L:S=series_mul(S,{l:F(1)})
 c=S[w];assert c>0 and all(grade(v)<grade(w)for v in S if v!=w)
 R=defaultdict(F,{tuple(sorted(L)):1/c})
 for v,a in S.items():
  if v==w:continue
  for m,b in word_polynomial(v).items():R[m]-=a*b/c
 return {m:a for m,a in R.items()if a}
def decode_series(P):
 R=defaultdict(F)
 for m,c in P.items():
  S={():F(1)}
  for l in m:S=series_mul(S,{l:F(1)})
  for v,a in S.items():R[v]+=c*a
 return {v:c for v,c in R.items()if c}
def anchored_polynomial(K):
 # Each visible signature groups its hidden ordered segment kernels, then
 # exact product of independently tagged gap-polynomials.
 from hidden_support_count_compiler import normalize
 R=defaultdict(lambda:defaultdict(F))
 for k,V in K.items():
  for A,c in V.items():
   key,B,segments=normalize(k,A);P={():F(c)}
   for i,w in enumerate(segments):
    Q={tuple((i,v)for v in m):a for m,a in word_polynomial(w).items()}
    P=poly_mul(P,Q)
   for m,a in P.items():R[key,B][m]+=a
 return {k:{m:c for m,c in P.items()if c}for k,P in R.items()}

def as_exponents(P):
 V=tuple(sorted({a for m in P for a in m}))
 R={}
 for m,c in P.items():
  C=Counter(m);R[tuple(C.get(v,0)for v in V)]=c
 return V,R

def control():
 from hidden_support_count_compiler import subsequence_count
 from natural_relational_kernel import positions
 A=tuple('ab');W=[x for n in range(5)for x in product(A,repeat=n)]
 N=0
 for u in W:
  P=word_polynomial(u);assert decode_series(P)=={u:F(1)};N+=1
 for x in W:
  D=positions(x)
  for u in W[:7]:
   for v in W[:7]:
    z=sum(c*subsequence_count(D,w,0,len(x))for w,c in star(u,v).items())
    assert z==subsequence_count(D,u,0,len(x))*subsequence_count(D,v,0,len(x));N+=1
 # Order-sensitive nonnegative count identity, no commutative-letter assumption.
 U={tuple('ab'):F(1),tuple('ba'):F(-1)};Z=series_mul(U,U)
 K={w+('v',):{((0,'fact'),(1,('p',''),len(w))):c}for w,c in Z.items()}
 from signed_kernel_positivity import square,mul
 P=next(iter(anchored_polynomial(K).values()));V,Q=as_exponents(P);S=square(Q);assert S is not None and mul(S,S)==Q
 return dict(controls=N,ordered_kernel_terms=len(Z),lyndon_polynomial_terms=len(Q),square_terms=len(S),variables=[(i,''.join(w))for i,w in V])
if __name__=='__main__':
 import json;print(json.dumps(control()))

def polynomial_counts(P,x,grid):
 from hidden_support_count_compiler import subsequence_count
 from natural_relational_kernel import positions,occurrences,fact_render
 from signed_kernel_positivity import square
 D=positions(x);memo={};R=Counter();cost=0;squares=0
 for (key,A),p in P.items():
  V,Q=as_exponents(p);S=square(Q)
  if S is not None:squares+=1
  for I in occurrences(D,key):
   bounds=(-1,)+I+(len(x),);Z=[]
   for g,w in V:
    q=w,bounds[g]+1,bounds[g+1]
    if q not in memo:memo[q]=subsequence_count(D,*q)
    Z.append(memo[q])
   val=F(0)
   for e,c in (S if S is not None else Q).items():
    t=c
    for n,k in zip(Z,e):t*=n**k
    val+=t;cost+=1
   if S is not None:val*=val
   assert val.denominator==1
   if val:R[fact_render(I,A,grid)]+=val.numerator
 return {z:c for z,c in R.items()if c},dict(gap_queries=len(memo),monomials=cost,square_certificates=squares)
