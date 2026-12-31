"""One source-only exhaustive quantized-row/topology comparison."""
from ctw_quant_joint import *
from ctw_core import rolling
from itertools import product
from random import Random
from functools import lru_cache
from time import perf_counter
import json,resource
def p(C,w):
 a,b=w;s=a+b
 return F(a,s)**C[0]*F(b,s)**C[1]
def paid(q,lam=8):return q[0]/(1<<(lam*q[1]))
def best(Q,lam=8):return max(Q,key=lambda q:(paid(q,lam),-q[1]))
def combine(Q,fee=0):
 from math import prod
 return prod((x[0]for x in Q),start=O),sum(x[1]for x in Q)+fee
def reference(A):
 # independent enumeration: all 127 positive denominator128 rows
 # and all local leaf/full-child/terminal choices, no pruning.
 @lru_cache(None)
 def row(C):return max(p(C,(128-t,t))for t in range(1,128)),1
 @lru_cache(None)
 def visit(j):
  c=A.counts(j);l=combine((row(c),),1);D=[[(None,(O,0))]]
  T=A.term(j)
  if sum(T):D[0].append((T,row(T)))
  for b,k,L,key in compressed_children(A,j):
   x,y=visit(k);V=[(None,(O,0)),(A.counts(k),combine((x,),edgecost(1)))]
   if y is not None:V.append((A.counts(k),combine((y,),edgecost(L))))
   D.append(V)
  R=[]
  for V in product(*D):
   if not any(v is not None for v,q in V):continue
   a,b=c
   for v,q in V:
    if v is not None:a-=v[0];b-=v[1]
   R.append(combine((row((a,b)),*(q for v,q in V)),1))
  return l,best(R)if R else None
 return combine(tuple(best(tuple(q for q in visit(j)if q is not None))for j in A.roots),4)
def main():
 start=perf_counter();R=Random(20261231);n=0
 # Lattice oracle vs direct grid and both exact mechanisms.
 for _ in range(100):
  A=R.randrange(1,40);B=R.randrange(1,40);r=F(R.randrange(0,100),R.randrange(1,100))
  for s in(1,2):
   V=[F(b,a)for a in range(1,A+1,s)for b in range(1,B+1,s)]
   assert lattice_count(A,B,r,s)==sum(x<=r for x in V)
   assert lattice_count(A,B,r,s,True)==sum(x<r for x in V)
   v=max((x for x in V if x<=r),default=None)
   for m in('scan','floor'):
    w=predecessor(A,B,r,s,force=m);assert (None if w is None else F(w[1],w[0]))==v
    if w:
     mode,x=row_wire(w);assert read_row(x,0,mode)==(w,len(x))
   n+=1
 # Real two-byte mode union exhaustive oracle, not just odds subset.
 C=(3,11);S=ScaledScorer(sum(C),0);Q=RowOptimizer(S,2);q,w=Q.fit(C)
 V=[]
 for D in (128,16384):
  for t in range(1,D):V.append(normalize((D-t,t)))
 for s,A in ((1,128),(2,255)):
  for a in range(1,A+1,s):
   for b in range(1,A+1,s):V.append(normalize((a,b)))
 V=set(V);v=max(p(C,x)for x in V if len(row_wire(x)[1])<=2);assert p(C,w)==v
 # Large count precision decision, no table enumeration/exponent expansion.
 S0=ScaledScorer(3_000_000_000,8);q0,w0=RowOptimizer(S0).fit((1_000_000_000,2_000_000_000));assert w0==(1,2)and q0.byte==2
 # Whole actual joint topology, proper wire and independent exhaustive.
 docs=(bytes([0,255])*32,bytes([64,255])*3);A=rolling(docs,2)
 w,q,S,L=fit_joint(A,8,row_byte_cap=1,allow_off=False);u=reference(A);assert paid((S.probability(q),q.byte))==paid(u)
 M=QModel(w);v,T,_=M.score(docs);assert S.probability(q)==T.probability(v)
 assert sum(M.vec(),Z)==O;mask=(1<<4)|(1<<255)|(1<<128);X=M.vec();assert M.mask_mass(mask)==sum((X[i]for i in(4,255,128)),Z)
 # Pooled predecessor law under same byte format conversion (manufactured).
 from ctw_mdl import fit_arena
 t,r,_,_=fit_arena(A,reduced=True,allow_off=False);z=convert_ctp(t);P=Model(t);Q=QModel(z)
 for d in docs:
  P.reset();Q.reset()
  for b in bits(d):
   assert P.predict_bit()==Q.predict_bit();P.observe_bit(b);Q.observe_bit(b)
 assert len(z)<=len(t)
 print(json.dumps(dict(lattice_cases=n,unique_two_byte_candidates=len(V),large_row={"w":w0,"bytes":q0.byte},joint_cp_hex=w.hex(),joint=L,independent_exact_paid=True,independent_raw_replay=True,converted_bytes=[len(t),len(z)],seconds=perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
if __name__=="__main__":main()

