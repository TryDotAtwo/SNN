"""Finite raw-pair transduction: exact residual minimization after coordinate chart discovery.

No claim of finite-domain extrapolation. All charts are generated from TRAIN.
The exact finite function domain is retained. Only equal chart-labelled residual
subgraphs are merged; choosing another chart can induce different sharing.
"""
from affine_onward_transducer import prefix_tree
from affine_address_grid import candidates
from latent_hard_selector import atom_code,emits
from selector_onward_transducer import canonical,wire,decode
from affine_address_template import numeric
from itertools import product
import time

def express(t,anchor,grid,coordinate):
 if coordinate=='literal':return (0,t)
 p=numeric(t)
 if p is None or p[0] not in grid:return (0,t)
 fam,v=p;k,b=grid[fam]
 if (v-b)%k:return (0,t)
 j=(v-b)//k
 # The coordinate chart is applied only to explicitly representable numbers.
 # Source validity follows exact grid membership checked across all rows.
 s=(0,j-anchor)if coordinate=='relative'else (1,j)
 return (1,fam,s)

def quotient(I,E,F,grid,coordinate):
 # E prefix trie: every child has greater ID. Exact bottom-up signatures.
 Q=[];G=[];ids={};occ={}
 def frag(a,z):return tuple(express(t,a,grid,coordinate)for t in z)
 for q in reversed(range(len(E))):
  f=F[q];g=None if f is None else frag(*f)
  e=tuple((w,occ[r],frag(a,z))for w,(r,a,z) in sorted(E[q].items()))
  key=(g,e)
  if key not in ids:
   ids[key]=len(Q);Q.append({w:(r,T)for w,r,T in e});G.append(g)
  occ[q]=ids[key]
 A,B=canonical(Q,G,occ[0]);return I,A,B,grid

def fit(pairs,seconds,known_grids=None):
 P=tuple(pairs);start=time.perf_counter();I,E,F,T=prefix_tree(P)
 G=candidates(P) if known_grids is None else known_grids
 # Full finite menu of each compatible family plus literal omission.
 families=tuple(sorted(f for f,z in G.items()if z['status']=='compatible'))
 choices=[(None,)+tuple(G[f]['grids'])for f in families]
 R=[];best=None;complete=True
 for V in product(*choices):
  if time.perf_counter()-start>=seconds:complete=False;break
  grid={f:z for f,z in zip(families,V)if z is not None}
  for chart in ('relative','absolute')if grid else ('literal',):
   if time.perf_counter()-start>=seconds:complete=False;break
   Q=quotient(I,E,F,grid,chart);w=wire(*Q)
   # Candidate semantics follow the chart/signature invariant; replay winner once.
   R.append(dict(chart=chart,grid=tuple(sorted(grid.items())),states=len(Q[1]),wire=len(w),edges=sum(map(len,Q[1]))))
   z=(len(w),w,Q)
   if best is None or z[:2]<best[:2]:best=z
 if best is not None:
  from selector_onward_transducer import read
  w=best[1];Q=read(w);assert wire(*Q)==w and all(decode(*Q,x)==y for x,y in T.items())
 return None if best is None else best[2],dict(source_rows=len(T),initial_states=len(E),menu=R,complete=complete,seconds=time.perf_counter()-start)
def control():
 P=[(tuple(x.split()),tuple(y.split()))for x,y in [('a q','p0'),('b a q','p1'),('b b a q','p2'),('b b b a q','p3')]]
 m,r=fit(P,30);assert m is not None
 return r
if __name__=='__main__':
 import json;print(json.dumps(control()))
