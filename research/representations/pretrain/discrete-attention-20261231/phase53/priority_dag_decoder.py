"""Compile a generic observed-priority grammar rule into a compact parse DAG.

All candidate child outputs use the same memoized recursive semantics. Each
literal advances one input position; each hole consumes a nonempty, proper
contiguous child. No parse enumeration is required by the DAG backend.
"""
from observed_priority_grammar import Model,matches
from observed_macro_template import apply
from priority_consensus_dag import Arc,consensus

class DagModel(Model):
 def __init__(self,*args,backend='auto'):
  super().__init__(*args);self.backend=backend
  self.counts={'enumeration':0,'dag':0,'absent':0}
 def graph(self,x,P):
  N=len(x);W=N+1;K=len(P)
  E=[];valid={0};h=0
  for i,a in enumerate(P):
   future=set()
   for j in valid:
    if j>=N:continue
    u=i*W+j
    if not a[0]:
     if x[j]==a[1]:
      v=(i+1)*W+j+1;future.add(j+1);E.append(Arc(u,v,None))
    else:
     for k in range(j+1,N-(K-i-1)+1):
      if k-j>=N:continue
      z=self.decode(x[j:k])
      if z is not None:
       future.add(k);E.append(Arc(u,(i+1)*W+k,h,z))
   valid=future
   if a[0]:h+=1
   if not valid:break
  return (K+1)*W,E,0,K*W+N,h
 def rule(self,x,P,T):
  n,E,s,t,h=self.graph(x,P)
  F=[[]for _ in range(n)]
  for e in E:F[e.u].append(e)
  count=[0]*n;count[s]=1
  for i in range(n):
   for e in F[i]:count[e.v]+=count[i]
  q=count[t]
  if not q:self.counts['absent']+=1;return None
  # A *single* successful path needs no consensus work. For higher path counts
  # default DAG avoids enumerating complete parses. No unmeasured speed claim
  # on multiple-path crossover; explicit backend for reproducible comparison.
  if self.backend=='enumerate' or (self.backend=='auto' and q==1):
   # Enumerate the already valid DAG, not failed child combinations.
   B=[0]*n;B[t]=1
   for i in range(t-1,-1,-1):B[i]=sum(B[e.v]for e in F[i])
   def go(i,C):
    if i==t:yield apply(T,C);return
    for e in F[i]:
     if B[e.v]:yield from go(e.v,C if e.hole is None else C+(e.word,))
   G=go(s,());y=next(G);self.counts['enumeration']+=1
   return None if any(z!=y for z in G)else y
  self.counts['dag']+=1
  z,y,_=consensus(n,E,s,t,T,h)
  return y if z=='singleton'else None
 def _decode(self,x):
  if x in self.L:return self.L[x]
  for p,t in self.R:
   y=self.rule(x,p,t)
   if y is not None:return y
  return None
