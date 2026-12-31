"""Failure-aware operation birth/edits from induced raw match targets.
All target counts are proposal surrogate only if used in raw LM; actual
full causal renewal checkpoint likelihood remains final authority."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import perf_counter
from math import lcm
from functools import reduce
from success_composition import SuccessModel,SuccessRules
from binary_composition_learning import reduced
from raw_graph_role_fit import rscore
from big_factor_log_intervals import bounded
from raw_record_schema import field

def propose(D,M,seed):
 C=len(M.symbols);R=defaultdict(lambda:[F(0)]*C)
 for d,n in D.items():
  if len(d[0][0])!=2:continue
  N=sum(k for w,k in d)
  for w,k in d:
   for c,x in enumerate(n):R[w][c]+=F(k*x,N)
 E=defaultdict(set)
 for p,v in R.items():
  if min(p)<0 or max(p)>=C or not sum(v):continue
  # No target-specific subset mask; observed positive raw target support
  # is the candidate sparse row. Actual physical tickets charged.
  y=max(range(C),key=lambda y:(v[y],-y));E[p].add((0,((y,1),)))
  z=reduced(v);E[p].add((0,tuple((i,x)for i,x in enumerate(z)if x)))
 # Positive full-chart learned row bank provides joint candidate support
 # for otherwise disconnected deep derivations; not the true objective.
 if seed is not None:
  assert seed.symbols==M.symbols
  for p in seed.rows:
   v=seed.law(*p);y=max(range(C),key=lambda y:(v[y],-y));E[p].add((0,((y,1),)))
   z=reduced(v);E[p].add((0,tuple((i,x)for i,x in enumerate(z)if x)))
 return E
def laws(M,D,deadline):
 R=SuccessRules(M);P={}
 for d in D:
  if perf_counter()>=deadline:return None
  P[d]=R.law(d)[0]
 return P
def fit(M,D,raw_atoms,N,seed,seconds):
 t=perf_counter();end=t+seconds;P=laws(M,D,end)
 if P is None:return M,None,dict(status='unresolved initial')
 cost=rscore(D,P,M,raw_atoms,N);initial=bounded(cost.items(),F(1,4))[:2];basebytes=len(M.wire());E=propose(D,M,seed);moves=[];checks=0
 # Joint full sparse deterministic bank then joint empirical-density
 # bank, followed by individual birth/edit/deletion. Missing candidates
 # remain unresolved; no universal optimality claim.
 def try_rows(R):
  nonlocal M,P,cost,checks
  X=SuccessModel.read(SuccessModel(M.symbols,M.base,R).wire());Q=laws(X,D,end)
  if Q is None:return False
  L=rscore(D,Q,X,raw_atoms,N);g=cost.copy();g.subtract(L);g[2]-=8*(len(field(X.wire()))-len(field(M.wire())));l,u,_=bounded(g.items(),F(1,4));checks+=1
  if l>0:
   moves.append(dict(bytes=len(X.wire()),rows=len(R),changed=sum(M.rows.get(p)!=R.get(p)for p in set(M.rows)|set(R)),paid_gain=[str(l),str(u)]));M,P,cost=X,Q,L;return True
  return False
 for sparse in (True,False):
  if perf_counter()>=end:break
  R=dict(M.rows)
  for p,A in E.items():
   if sparse:R[p]=min(A,key=lambda x:(len(x[1]),x))
   else:R[p]=max(A,key=lambda x:(len(x[1]),x))
  try_rows(R)
 order=sorted(set(M.rows)|set(E),key=lambda p:(-sum(sum(c)for d,c in D.items()if any(len(w)==2 and tuple(w)==p for w,n in d)),p))
 complete=True
 for p in order:
  if perf_counter()>=end:complete=False;break
  for r in [None]+sorted(E.get(p,())):
   if perf_counter()>=end:complete=False;break
   if M.rows.get(p)==r:continue
   A=dict(M.rows)
   if r is None:A.pop(p,None)
   else:A[p]=r
   try_rows(A)
 return M,P,dict(status='complete offered menu'if complete else 'unresolved budget',candidate_pairs=len(E),checks=checks,accepted=moves,initial_NLL=list(map(str,initial)),final_NLL=list(map(str,bounded(cost.items(),F(1,4))[:2])),initial_bytes=basebytes,final_bytes=len(M.wire()),seconds=perf_counter()-t)
