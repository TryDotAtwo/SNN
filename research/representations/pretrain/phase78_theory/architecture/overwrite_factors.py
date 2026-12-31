"""Discover independent operand factors from learned finite overwrite
transformation algebra, no declared factor names/arity.
"""
from itertools import product
from collections import deque,defaultdict
from math import prod

def factor(writes,initial):
 """Total deterministic candidate overwrite maps. Exact on their
 reachable orbit; pure generator premise checked, not inferred from labels.
 Returns unavailable if this algebra is not a full product of left-zero
 overwrite groups (possibly one not-yet-written unset value).
 """
 W={k:tuple(v)for k,v in writes.items()}
 if not W:raise ValueError("write bank")
 N=len(next(iter(W.values())))
 if not 0<=initial<N or any(len(f)!=N or any(not isinstance(x,int)or isinstance(x,bool)or not 0<=x<N for x in f)for f in W.values()):raise ValueError("maps")
 R={initial};todo=[initial]
 while todo:
  x=todo.pop()
  for f in W.values():
   y=f[x]
   if y not in R:R.add(y);todo.append(y)
 states=tuple(sorted(R));index={x:i for i,x in enumerate(states)};s0=index[initial];m=len(states)
 aliases=defaultdict(list)
 for k,f in W.items():aliases[tuple(index[f[x]]for x in states)].append(k)
 ids=tuple(range(m));maps=tuple(f for f in aliases if f!=ids)
 if any(any(f[f[x]]!=f[x]for x in range(m))for f in maps):return {"status":"unavailable","why":"not idempotent"}
 A=[set()for f in maps]
 for i,f in enumerate(maps):
  for j in range(i):
   g=maps[j]
   if any(f[g[x]]!=g[f[x]]for x in range(m)):A[i].add(j);A[j].add(i)
 parts=[];left=set(range(len(maps)))
 while left:
  i=min(left);C={i};Q=[i];left.remove(i)
  while Q:
   x=Q.pop()
   for y in A[x]&left:left.remove(y);C.add(y);Q.append(y)
  C=tuple(sorted(C))
  # Distinct single-coordinate full overwrite operations form a
  # left-zero band: applying v after u equals v, and vice versa.
  if any(any(maps[a][maps[b][x]]!=maps[a][x]for x in range(m))for a in C for b in C):return {"status":"unavailable","why":"not grouped overwrite band"}
  # Across connected components commute by construction.
  parts.append(C)
 values=[];defaults=[];full=True
 for C in parts:
  D=tuple(a for a in C if maps[a][s0]==s0)
  if not D:
   values.append((None,)+C);defaults.append(None);full=False
  else:
   values.append(C);defaults.append(D[0])
 # Every reachable write word reduces to at most one final member
 # per commuting group. Product therefore surjects onto orbit.
 size=prod(map(len,values))
 if size!=m:return {"status":"unavailable","why":"nontrivial cross-factor collision","product_size":size,"orbit":m}
 coords={};inverse={}
 for t in product(*(range(len(V))for V in values)):
  q=s0
  for i,j in enumerate(t):
   a=values[i][j]
   if a is not None:q=maps[a][q]
  x=states[q]
  if x in coords:raise AssertionError("product not injective")
  coords[x]=t;inverse[t]=x
 if set(coords)!=R:raise AssertionError("product not onto")
 return {"status":"exact","states":states,"coord":coords,"inverse":inverse,
         "values":tuple(tuple(None if a is None else tuple(aliases[maps[a]])for a in V)for V in values),
         "defaults":tuple(None if a is None else tuple(aliases[maps[a]])for a in defaults),
         "complete_overwrites":full,"identity_aliases":tuple(aliases.get(ids,()))}

def dependencies(F,transition,observer):
 """Exact semantic read/write coordinate sets of a deterministic
 operation and observable output law on an actual full product.
 Untouched coordinates are passthrough, not gratuitous read inputs."""
 if F["status"]!="exact":raise ValueError("product")
 C=F["coord"];I=F["inverse"];N=len(F["values"])
 if any(transition[x]not in C for x in C):raise ValueError("effect outside orbit")
 W={j for x,t in C.items()for j in range(N)if C[transition[x]][j]!=t[j]}
 sig={t:(observer[x],tuple(C[transition[x]][j]for j in sorted(W)))for x,t in C.items()}
 R=set()
 for j in range(N):
  D={}
  for t,y in sig.items():
   h=t[:j]+t[j+1:]
   if h in D and D[h]!=y:R.add(j);break
   D[h]=y
 return tuple(sorted(R)),tuple(sorted(W))

def observable_quotient(F,observers):
 """Exact per-factor contextual classes for all supplied queries and
 independently replaceable other factors. Product minimal for query+
 full overwrite ABI, lower for any additional operations. If unset is
 not writable, report no independent-replacement necessity claim."""
 if F["status"]!="exact":raise ValueError("product")
 C=F["coord"];I=F["inverse"];sizes=tuple(map(len,F["values"]));out=[]
 for j,n in enumerate(sizes):
  others=tuple(product(*(range(k)for i,k in enumerate(sizes)if i!=j)))
  groups={}
  for v in range(n):
   sig=[]
   for t in others:
    q=t[:j]+(v,)+t[j:];x=I[q]
    sig.extend(O[x]for O in observers)
   key=tuple(sig)
   if key not in groups:groups[key]=len(groups)
   # Keep signatures only here for exact finite equality; full actual
   # query bank law must be supplied.
   if v==0:a=[]
   a.append(groups[key])
  out.append(tuple(a))
 size=prod(len(set(a))for a in out)
 return tuple(out),size,F["complete_overwrites"]
