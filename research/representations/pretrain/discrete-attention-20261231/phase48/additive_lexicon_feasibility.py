"""Exact necessary additive-feature invariant for tied positional lexicons.
A contradiction rejects this hypothesis only, not arbitrary typed grammars.
"""
from fractions import Fraction as F
from collections import Counter
import time,json

def certificate(pairs,feature=lambda y:len(y),deadline=None):
 """Sparse rational elimination, independent left-nullspace witness."""
 rows=tuple(pairs);basis={};visited=0;peaks=0
 for i,(x,y) in enumerate(rows):
  if deadline is not None and time.perf_counter()>=deadline:return dict(status='unresolved',visited=visited,rank=len(basis))
  v={w:F(n)for w,n in Counter(x).items()};b=F(feature(y));w={i:F(1)};visited+=1
  while v:
   k=min(v)
   if k not in basis:
    a=v[k];v={q:z/a for q,z in v.items()};b/=a;w={q:z/a for q,z in w.items()}
    basis[k]=(v,b,w);peaks=max(peaks,len(v));break
   u,c,z=basis[k];a=v[k]
   for q,r in u.items():
    v[q]=v.get(q,F())-a*r
    if not v[q]:del v[q]
   b-=a*c
   for q,r in z.items():
    w[q]=w.get(q,F())-a*r
    if not w[q]:del w[q]
  else:
   if b:
    # Independent exact witness verification of A^T w=0, b·w !=0.
    S=Counter();h=F()
    for j,a in w.items():
     x0,y0=rows[j]
     for q,n in Counter(x0).items():S[q]+=a*n
     h+=a*feature(y0)
    assert all(z==0 for z in S.values())and h==b and h
    return dict(status='infeasible_rational',visited=visited,rank=len(basis),witness=tuple(sorted((i,str(a))for i,a in w.items())),contradiction=str(b),peak_row_nonzero=peaks)
 return dict(status='not_excluded_by_rational_invariant',visited=visited,rank=len(basis),peak_row_nonzero=peaks)

def feature_counts(y):
 from affine_address_template import numeric
 C=Counter()
 for z in y:
  q=numeric(z)
  C[(1,q[0]) if q is not None else (0,z)]+=1
 return C

if __name__=='__main__':
 A=[(('a','b'),('x','y')), (('b','a'),('x',))]
 r=certificate(A);assert r['status']=='infeasible_rational'
 B=[(('a','b'),('x0','z')), (('b','a','a'),('z','x1','x2'))]
 q=certificate(B);assert q['status']=='not_excluded_by_rational_invariant'
 print(json.dumps(dict(contradiction=r,consistent=q)))
