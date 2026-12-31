"""Source-only opaque positional representation acquisition. Generic
least-complexity homogeneous relation proposals, exact modular exclusion
and rational kernel; symbolic determinant yields necessary radix roots.
No numeral values, known operator names, generator or test imported."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from collections import Counter,defaultdict
from time import perf_counter
from math import gcd,lcm
from functools import reduce
import json,hashlib
import sympy as sp
from dm_math_phase69_schema import Grammar,Num,records,discover
PRIME=2147483647 # exact prime field rank certificate

def fieldvec(G,n,B,reverse=False):
 A=[F(0)]*len(G.D);I={x:i for i,x in enumerate(G.D)}
 for x,k,s in n.terms(reverse):A[I[x]]+=s*(F(B)**k)
 return tuple(A)
def relation_rows(G,T,B,reverse,a,b):
 V={};R=[]
 def cv(n):
  if n not in V:V[n]=fieldvec(G,n,B,reverse)
  return V[n]
 for i,x,y,z in T:
  q=tuple(a*u+b*v-w for u,v,w in zip(cv(x),cv(y),cv(z)));D=lcm(*(v.denominator for v in q));R.append(tuple(int(v*D)for v in q))
 return R

def modular_basis(R,C,p=PRIME):
 A={};ids=[]
 for i,row in enumerate(R):
  x=[a%p for a in row]
  for j,v in sorted(A.items()):
   if x[j]:q=x[j];x=[(a-q*b)%p for a,b in zip(x,v)]
  if not any(x):continue
  j=next(i for i,a in enumerate(x)if a);q=pow(x[j],-1,p);A[j]=[a*q%p for a in x];ids.append(i)
  if len(A)==C:break
 return len(A),ids

def exact_map(R,C,B):
 rank,I=modular_basis(R,C)
 if rank==C:return None,dict(status='certified full rank mod prime')
 # Rank-one kernel candidate from modular independent equations; verify
 # every source equation exactly; ambiguous rank falls back full exact.
 M=sp.Matrix([R[i]for i in I])if I else sp.zeros(0,C);K=M.nullspace()
 if len(K)!=1:
  K=sp.Matrix(R).nullspace()
 if len(K)!=1:return None,dict(status='unresolved kernel dimension',dimension=len(K),rank_mod=rank)
 q=[F(x)for x in K[0]];D=lcm(*(v.denominator for v in q));x=[int(v*D)for v in q];g=reduce(gcd,x);x=[v//abs(g)for v in x]if g else x
 if any(v<0 for v in x):x=[-v for v in x]
 if any(v<0 or v>=B for v in x)or len(set(x))!=C or any(sum(a*b for a,b in zip(r,x))for r in R):return None,dict(status='kernel primitive vector not injective full digit encoding',rank_mod=rank)
 if B==C and set(x)!=set(range(B)):return None,dict(status='not full radix alphabet')
 return tuple(x),dict(status='exact all-source homogeneous equations',rank_mod=rank,dimension=1)

def pos_row_poly(G,x,y,z,a,b,rev,B):
 I={v:i for i,v in enumerate(G.D)};S=[{}for _ in I];V=[(x,a),(y,b),(z,-1)];k0=min(k for n,c in V if c for v,k,s in n.terms(rev));shift=max(0,-k0)
 for n,c in V:
  if not c:continue
  for v,k,s in n.terms(rev):
   u=S[I[v]];u[k+shift]=u.get(k+shift,0)+c*s
 return tuple(sp.Poly(sum(c*B**k for k,c in u.items()),B,domain=sp.ZZ).as_expr()for u in S)

def radix_proof(G,T,rev,a,b,base,deadline):
 C=len(G.D);B=sp.Symbol('B');t=perf_counter();ids=None;probe=None
 # Any nonzero evaluated minor modulo prime supplies a nonzero symbolic
 # minor. Search neighboring admissible bases as discovery, not exclusion.
 # If no minor found within actual budget, unknown unbounded radix.
 k=base+1
 while perf_counter()<deadline:
  R=relation_rows(G,T,k,rev,a,b);rank,I=modular_basis(R,C)
  if rank==C:ids=I;probe=k;break
  k+=1
 if ids is None:return dict(status='unresolved symbolic full rank minor')
 A=[pos_row_poly(G,*T[i][1:],a,b,rev,B)for i in ids];D=sp.polys.matrices.DomainMatrix.from_Matrix(sp.Matrix(A)).convert_to(sp.ZZ.poly_ring(B));det=D.det();p=sp.Poly(det.as_expr(),B,domain=sp.ZZ);assert not p.is_zero
 roots=[int(x)for x,n in p.ground_roots().items()if x.q==1 and x>=C];assert base in roots;J=[]
 for k in roots:
  r=relation_rows(G,T,k,rev,a,b);m,s=exact_map(r,C,k);J.append(dict(radix=k,map=list(m)if m else None,status=s['status']))
 return dict(status='necessary nonzero polynomial minor, all admissible integer roots checked in this relation',probe=probe,degree=p.degree(),polynomial_coefficients=[str(x)for x in p.all_coeffs()],radix_roots=J,seconds=perf_counter()-t)

def main():
 raw=Path('dm_math_phase69_fit.raw').read_bytes();R=list(records(raw));t=perf_counter();Q=discover(R);end=t+83.846;offers=[];rejected=0;resolved=[]
 # Primitive unit coefficient shapes are explicit minimal nonzero integer
 # relation family, not named arithmetic. More complex affine terms may
 # be needed; do not exclude them from the task.
 AB=sorted([(a,b)for a,b in product((-1,0,1),repeat=2)if a or b],key=lambda x:(sum(abs(v)for v in x),x))
 for G,T,meta in Q:
  # Full observed digit inventory hypothesis has radix=alphabet size;
  # selected relation gets separate exact unbounded radix certificate.
  C=len(G.D);B=C
  for rev in (False,True):
   for t0,V in sorted(T.items(),key=lambda x:(-len(x[1]),x[0])):
    if perf_counter()>=end:break
    # Insufficient rows cannot identify full C-1 latent coordinates by
    # homogeneous equations; leave unresolved, not refute.
    if len(V)<C-1:continue
    for a,b in AB:
     if perf_counter()>=end:break
     rows=relation_rows(G,V,B,rev,a,b);m,s=exact_map(rows,C,B);rejected+=1
     if m is None:continue
     key=(G.wire(),B,rev,m);z=dict(grammar=G.wire().hex(),radix=B,reverse=rev,digit_map=list(m),relation_coeff=[a,b],template=[x.hex()for x in t0],records=len(V),status=s['status']);offers.append(z);resolved.append((G,B,rev,m,meta,t0,V,a,b));print(z,flush=True)
     # First exact representation within this grammar/orientation is
     # sufficient proposal; all template ops will be checked together.
     break
    if resolved and resolved[-1][0]==G and resolved[-1][2]==rev:break
   if perf_counter()>=end:break
  if perf_counter()>=end:break
 if not resolved:raise RuntimeError('no exact source relation proposal')
 # Keep all actual candidate representations; subsequent generic
 # operation fitting chooses by source coverage/code, not expected base.
 # First best structural coverage/short code is only a proposal.
 J=dict(scope='source-only full observed digit alphabet and primitive homogeneous coefficient proposals; no numeral meanings or test',offers=offers,checks=rejected,seconds=perf_counter()-t,complete=perf_counter()<end)
 Path('dm_math_phase69_representation_candidates.json').write_text(json.dumps(J,indent=2));print('done',len(offers),rejected,J['seconds'])
if __name__=='__main__':main()
