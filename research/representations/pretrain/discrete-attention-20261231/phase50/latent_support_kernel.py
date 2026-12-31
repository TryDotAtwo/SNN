"""Learn hidden relational fact supports with exact nonnegative all-use constraints.

A candidate fact kernel uses an ordered local source subword; printed addresses
may refer to only some positions. Each concrete embedding contributes one raw
fact. All observed fact multiplicities are exact, including absent negatives.
The finite offered chart/superset menu is explicit; exponential worst case.
"""
from collections import defaultdict,Counter
from itertools import product,combinations
from natural_relational_kernel import parsed,raw_split,positions,occurrences,fact_render,wire,decode_model
from affine_address_grid import candidates
import time

def candidate_atoms(P,d,g,deadline):
 rows=[];B=Counter();Q=set();complete=True
 for n,(x,y)in enumerate(P):
  F=parsed(x,y,d,g);Y=raw_split(y,d)
  if F is None or Y is None:return None,None,None,True
  assert len(F)==len(Y)
  for z in Y:B[n,z]+=1
  rows.append((x,F))
 for x,F in rows:
  for S,A in F:
   remain=tuple(i for i in range(len(x))if i not in S)
   for k in range(len(remain)+1):
    for Z in combinations(remain,k):
     if time.perf_counter()>=deadline:return None,B,None,False
     T=tuple(sorted(S+Z));I={j:i for i,j in enumerate(T)}
     V=tuple(a if a[0]==0 else(1,a[1],I[S[a[2]]])for a in A)
     Q.add((tuple(x[j]for j in T),V))
 # Positive sparse columns with no excess contribution; each candidate run
 # evaluated once. No omitted candidate can be used in a nonnegative solution.
 D=[positions(x)for x,y in P];R={}
 for k,A in sorted(Q):
  if time.perf_counter()>=deadline:return R,B,len(Q),False
  C=Counter();ok=True
  for n,Z in enumerate(D):
   for S in occurrences(Z,k):
    z=fact_render(S,A,g);p=n,z;C[p]+=1
    if C[p]>B[p]:ok=False;break
   if not ok:break
  if ok and C:R[k,A]=C
 return R,B,len(Q),complete

def solve_chart(P,d,g,deadline,incumbent=None):
 R,B,offered,complete=candidate_atoms(P,d,g,deadline)
 if R is None:return None,dict(complete=complete,offered=offered,columns=0,nodes=0)
 inverted=defaultdict(list)
 for c,V in R.items():
  for p in V:inverted[p].append(c)
 best=incumbent;found=None;nodes=0
 K=defaultdict(list);seen=set()
 def go(C):
  nonlocal best,found,nodes,complete
  if time.perf_counter()>=deadline:complete=False;return
  key=tuple((k,tuple(sorted(v)))for k,v in sorted(K.items())if v)
  if key in seen:return
  seen.add(key);nodes+=1;D=dict(key);q=wire((d,g,D,0));lb=len(q)
  if best is not None and lb>best[0]:return
  if not C:
   for o in range(4):
    M=d,g,D,o
    if all(decode_model(M,x)==y for x,y in P):
     w=wire(M);z=(len(w),w,M)
     if best is None or z[:2]<best[:2]:best=z;found=z
   return
  # Any remaining concrete fact must be covered by a column fitting all
  # remaining multiplicities; choose the most constrained actual witness.
  p=None;choices=None
  for a in C:
   L=[c for c in inverted[a]if all(k<=C[z]for z,k in R[c].items())]
   if not L:return
   if choices is None or len(L)<len(choices):p=a;choices=L
   if len(choices)==1:break
  for k,A in choices:
   K[k].append(A);go(C-R[k,A]);K[k].pop()
   if not complete and time.perf_counter()>=deadline:return
 if complete:go(B)
 return found,dict(complete=complete,offered=offered,columns=len(R),nodes=nodes)
def fit(pairs,seconds):
 P=tuple((tuple(x),tuple(y))for x,y in pairs);start=time.perf_counter();end=start+seconds
 G=candidates(P);fs=sorted(f for f,z in G.items()if z['status']=='compatible')
 M=[(None,)+tuple(G[f]['grids'])for f in fs]
 D=[None]+sorted({t for _,y in P for t in y});reports=[];best=None;complete=True
 for Q in product(*M):
  g={f:z for f,z in zip(fs,Q)if z is not None}
  for d in D:
   if time.perf_counter()>=end:complete=False;break
   q,r=solve_chart(P,d,g,end,best);reports.append(dict(delimiter=d,grid=tuple(sorted(g.items())),**r))
   if not r['complete']:complete=False
   if q is not None:best=q
  if time.perf_counter()>=end:complete=False;break
 return None if best is None else best[2],dict(complete=complete,reports=reports,wire=None if best is None else best[0],seconds=time.perf_counter()-start)
def control():
 from itertools import product
 from natural_relational_kernel import fit as visible,read
 def target(x):
  F=[]
  for i,a in enumerate(x):
   for j in range(i+1,len(x)):
    if a=='b'and x[j]=='a':F.append(((i,j),('u','p'+str(j))))
    if a=='a'and x[j]=='c':F.append(((i,j),('v','p'+str(i),'p'+str(j))))
  F.sort();Y=[]
  for j,(_,v)in enumerate(F):
   if j:Y.append(';')
   Y.extend(v)
  return tuple(Y)
 P=[(x,target(x))for n in range(4)for x in product('abc',repeat=n)]
 A,a=visible(P,30);M,r=fit(P,30);assert M is not None and A is None
 z=tuple('bbaacbacabca');assert decode_model(M,z)==target(z)
 w=wire(M);assert wire(read(w))==w
 r['visible_feasible']=A is not None;r['unseen_exact']=True;r['kernel']=repr(M);r['rows']=len(P)
 return r
if __name__=='__main__':
 import json;print(json.dumps(control()))
