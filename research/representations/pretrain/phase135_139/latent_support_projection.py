"""Exact observed-state support projection for proper causal factors.

For every fixed realized public graph, strict positive priors and
conditionals give a positive joint latent mass on every assignment.
Observed unary evidence is nonnegative; hence total posterior support
is exactly the Cartesian product of its nonzero local supports.
Restrict arbitrary finite factor domains to proven support without
dropping their likelihood values. Online use only after observing
the corresponding emission. No use of future data for dispatch.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import product
from math import prod

@dataclass(frozen=True)
class Domain:
 states:tuple
 def __post_init__(self):
  if not self.states or len(self.states)!=len(set(self.states)):raise ValueError('actual nonempty distinct state support')

def directed_support(boxes):
 """A state may be removed only when its certified evidence upper
 is zero. Positive lower certifies presence under proper factors.
 At uncertain zero endpoints conservatively retain the state."""
 boxes=tuple(boxes)
 if any(a<0 or b<a for a,b in boxes):raise ValueError('actual nonnegative evidence intervals')
 return Domain(tuple(i for i,(_,b)in enumerate(boxes)if b>0))

@dataclass(frozen=True)
class Projection:
 full_scope:tuple
 scope:tuple
 domains:tuple
 fixed:tuple
 def arguments(self,x):
  if len(x)!=len(self.scope):raise ValueError('actual projected factor argument count')
  D=dict(self.fixed)
  for s,v,A in zip(self.scope,x,self.domains):
   if v not in A.states:raise ValueError('actual projected state')
   D[s]=v
  return tuple(D[s]for s in self.full_scope)
 def evaluate(self,f,x):return f(self.arguments(x))
 @property
 def assignments(self):return prod(len(A.states)for A in self.domains)

def project(scope,domains):
 # Same latent variable may appear repeatedly in an argument list;
 # one assignment is shared, never independent copies.
 S=tuple(dict.fromkeys(scope));D=tuple(domains[x]for x in S)
 V=tuple(x for x,A in zip(S,D)if len(A.states)>1);A=tuple(d for d in D if len(d.states)>1)
 fixed=tuple((x,d.states[0])for x,d in zip(S,D)if len(d.states)==1)
 return Projection(tuple(scope),V,A,fixed)

def forest_geometry(parent,domains):
 """Exact source schedule work geometry, no claimed measured speed.
 Role birth i, its own conditional factor at i, descendants use
 actual parent later. Offline last use from full observed source;
 never a predictor of unseen future liveness."""
 N=len(parent)
 if len(domains)!=N:raise ValueError('actual same forest support')
 last=list(range(N));edges=Counter();roots=Counter();adj=defaultdict(list)
 for i,p in enumerate(parent):
  if p>=i or p < -1:raise ValueError('actual causal forest')
  z=project((i,)if p<0 else(p,i),domains);k=len(z.scope)
  if p<0:roots[k]+=1
  else:
   edges[k]+=1;last[p]=max(last[p],i)
   if k==2:a,b=z.scope;adj[a].append(b);adj[b].append(a)
 unknown={i for i,A in enumerate(domains)if len(A.states)>1}
 seen=set();sizes=[]
 for i in sorted(unknown):
  if i in seen:continue
  stack=[i];seen.add(i);n=0
  while stack:
   x=stack.pop();n+=1
   for y in adj[x]:
    if y not in seen:seen.add(y);stack.append(y)
  sizes.append(n)
 # Live state immediately after a role's emitted evidence, before
 # the next invocation. Remove roles whose final actual use is i.
 births=[0]*(N+1);birthu=[0]*(N+1)
 for i,e in enumerate(last):
  if e>i:
   births[i]+=1;births[e]-=1
   if i in unknown:birthu[i]+=1;birthu[e]-=1
 a=b=peak=up=0
 for x,y in zip(births,birthu):a+=x;b+=y;peak=max(peak,a);up=max(up,b)
 return dict(roles=N,forced_roles=N-len(unknown),nontrivial_support_roles=len(unknown),
   conditional_factor_arity=dict(edges),root_factor_arity=dict(roots),
   stochastic_components=len(sizes),max_stochastic_component=max(sizes,default=0),
   original_offline_peak_live_roles=peak,projected_offline_peak_live_stochastic_roles=up,
   scope='actual observed-source support geometry; fixed-state values still stored when needed; no runtime or unseen-future memory claim')
