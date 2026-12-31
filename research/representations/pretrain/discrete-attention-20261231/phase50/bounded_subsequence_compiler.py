"""Resource-bounded symbolic conversion with exact ordered-count fallback.

Term-update budget is an explicit mathematical work contract, not a GPU-time or
RAM prediction. Atomic rational arithmetic/bit growth must be separately priced.
No partial symbolic model is used on failure.
"""
from collections import defaultdict
from fractions import Fraction as F
from subsequence_algebra import factors,grade,polynomial_counts
from hidden_support_count_compiler import normalize,compile as ordered_compile,compiled_counts
class Exhausted(Exception):pass
def compile(K,max_term_updates):
 if max_term_updates<0:raise ValueError('budget')
 used=0;S={};W={}
 def charge():
  nonlocal used
  if used>=max_term_updates:raise Exhausted()
  used+=1
 def star(u,v):
  key=u,v
  if key in S:return S[key]
  charge()
  if not u:return {v:1}
  if not v:return {u:1}
  a,b=u[0],v[0];R=defaultdict(int)
  for T,c in star(u[1:],v).items():charge();R[(a,)+T]+=c
  for T,c in star(u,v[1:]).items():charge();R[(b,)+T]+=c
  if a==b:
   for T,c in star(u[1:],v[1:]).items():charge();R[(a,)+T]+=c
  S[key]=dict(R);return S[key]
 def smul(P,Q):
  R=defaultdict(F)
  for a,c in P.items():
   for b,d in Q.items():
    for z,k in star(a,b).items():charge();R[z]+=c*d*k
  return {k:v for k,v in R.items()if v}
 def word(w):
  if w in W:return W[w]
  charge()
  if not w:return {():F(1)}
  L=factors(w)
  if len(L)==1:return {(w,):F(1)}
  Z={():F(1)}
  for l in L:Z=smul(Z,{l:F(1)})
  a=Z[w];R=defaultdict(F,{tuple(sorted(L)):1/a})
  for v,c in Z.items():
   if v==w:continue
   assert grade(v)<grade(w)
   for m,b in word(v).items():charge();R[m]-=c*b/a
  W[w]={m:c for m,c in R.items()if c};return W[w]
 def pmul(P,Q):
  R=defaultdict(F)
  for a,c in P.items():
   for b,d in Q.items():charge();R[tuple(sorted(a+b))]+=c*d
  return {k:v for k,v in R.items()if v}
 try:
  R=defaultdict(lambda:defaultdict(F))
  for k,V in K.items():
   for A,c in V.items():
    charge();key,B,segments=normalize(k,A);P={():F(c)}
    for i,w in enumerate(segments):P=pmul(P,{tuple((i,v)for v in m):a for m,a in word(w).items()})
    for m,a in P.items():charge();R[key,B][m]+=a
  model={k:{m:c for m,c in P.items()if c}for k,P in R.items()}
  return ('polynomial',model),dict(status='complete',term_updates=used)
 except Exhausted:
  return ('ordered',ordered_compile(K)),dict(status='unresolved_symbolic_exact_fallback',term_updates=used)
def run(model,x,grid):
 kind,M=model
 return polynomial_counts(M,x,grid)if kind=='polynomial'else compiled_counts(M,x,grid)
def control():
 from subsequence_algebra import series_mul
 u={tuple('ab'):F(1),tuple('ba'):F(-1)}
 Z=series_mul(u,u);K={w+('v',):{((0,'fact'),(1,('p',''),len(w))):c}for w,c in Z.items()}
 a,r=compile(K,0);b,s=compile(K,100000)
 assert a[0]=='ordered'and b[0]=='polynomial'
 x=tuple('abvbaav');g={('p',''):(1,0)}
 assert run(a,x,g)[0]==run(b,x,g)[0]
 return dict(capped=r,complete=s)
if __name__=='__main__':
 import json;print(json.dumps(control()))
