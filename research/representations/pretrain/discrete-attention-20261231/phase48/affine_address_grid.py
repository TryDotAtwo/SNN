"""Exact discovery of candidate numeric-address grids from paired raw strings."""
from affine_address_template import numeric,spelling,encstr,uv,zig
from collections import defaultdict
import json,time

def candidates(rows):
 # Every family token value in each target must be in one global affine
 # image of valid raw source positions. This is a hypothesis, not role proof.
 O=defaultdict(list)
 for x,y in rows:
  by=defaultdict(set)
  for t in y:
   z=numeric(t)
   if z is not None:by[z[0]].add(z[1])
  for f,V in by.items():O[f].append((len(x),tuple(sorted(V))))
 R={}
 for f,Z in O.items():
  values={v for n,V in Z for v in V}
  if any(n==0 and V for n,V in Z):R[f]=dict(status='infeasible_empty_source',observations=len(Z),values=len(values));continue
  if len(values)<2:R[f]=dict(status='unidentified_single_value',observations=len(Z),values=len(values));continue
  # Choose two distinct actual values with smallest product of their source
  # length supports to minimize complete pairwise candidate enumeration.
  W=[]
  for n,V in Z:
   for v in V:W.append((n,v))
  W.sort();n,a=W[0];m,b=next((m,b)for m,b in W if b!=a)
  Q=set()
  for i in range(n):
   for j in range(m):
    d=j-i
    if d and (b-a)%d==0:
     k=(b-a)//d
     if k:Q.add((k,a-k*i))
  proposed=len(Q)
  # Complete candidate set from two observed values. Exact all rows check.
  for n,V in Z:
   Q={ (k,b)for k,b in Q if all((v-b)%k==0 and 0<=(v-b)//k<n for v in V)}
   if not Q:break
  R[f]=dict(status='compatible'if Q else'infeasible',observations=len(Z),values=len(values),offered=proposed,grids=tuple(sorted(Q)))
 return R

def selftest():
 R=[(('a','b','c'),('p3','p7','q-2')), (('b','a','c','d'),('p5','p9','q-2','q-3'))]
 z=candidates(R);assert (2,3)in z[('p','')]['grids'];assert (-1,-2)in z[('q','')]['grids']
 # Exact support can reject every affine grid.
 x=candidates([(('a','b'),('p0','p1','p2'))]);assert x[('p','')]['status']=='infeasible'
 # Test actual finite menu vs independent small coefficient/offset search.
 P=[(('a','b','c'),('z1','z3')), (('d','e'),('z1','z5'))]
 w=candidates(P)[('z','')]['grids'];ref={(k,b)for k in range(-8,9)if k for b in range(-12,13)if all(all(v in {b+k*i for i in range(len(x))}for v in [numeric(s)[1]for s in y])for x,y in P)}
 assert set(w)==ref
 return dict(two_families={str(k):v for k,v in z.items()},exact_menu=True)
if __name__=='__main__':print(json.dumps(selftest()))
