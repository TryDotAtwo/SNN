"""Unknown sharing partition of observable/latent native context IDs.
Proper explicit partition prior; group-specific semantic DP draws.
Raw latent graph couples group states; no product of per-context
marginals unless actual document/parse factorization supports it."""
from shared_dp_core import *
from shared_dp_adaptive import reuse_bound,regret
from math import log2
def labels(n):
 # Canonical restricted growth labels (Bell many).
 if n<1:raise ValueError("contexts")
 def rec(x,m):
  if len(x)==n:yield x
  else:
   for i in range(m+2):yield from rec(x+(i,),max(m,i))
 yield from rec((0,),0)
def partition_weight(pi,beta):
 beta=F(beta)
 if beta<=0:raise ValueError("partition prior")
 C=Counter(pi);n=len(pi)
 return beta**len(C)*prod((factorial(c-1)for c in C.values()),start=1)/rising(beta,n)
class Grouped:
 """One declared context partition, each group gets own independent
 DP(α,H). Context IDs must be causal observed-state functions or
 supplied by actual latent generative graph, not a gold outcome label."""
 def __init__(self,H,alpha,pi):
  self.pi=tuple(pi);self.G=tuple(Cluster(H,alpha)for i in range(max(pi)+1));self.zero=tuple(()for g in self.G)
 def step(self,state,E):
  if E is None:return ((state,O),)
  c,S=E;k=self.pi[c];R=[]
  for q,p in self.G[k].step(state[k],S):
   s=list(state);s[k]=q;R.append((tuple(s),p))
  return tuple(R)
class Structure:
 """Global Bayesian sharing architecture. Exact finite menu of
 partitions or all partitions via CRP prior. One commitment of
 architecture prior across entire raw path, no per-launch redraw."""
 def __init__(self,H,alpha,n,beta=1,menu=None):
  self.pi=tuple(labels(n)if menu is None else menu)
  self.G=tuple(Grouped(H,alpha,p)for p in self.pi)
  if menu is None:w=tuple(partition_weight(p,beta)for p in self.pi);assert sum(w,Z)==1
  else:
   # Caller must provide explicit nonnegative actual normalized prior,
   # rather than silently conditioning away absent architectures.
   raise ValueError("use explicit prior via mixture")
  self.prior={(i,g.zero):p for i,(g,p)in enumerate(zip(self.G,w))}
 @classmethod
 def mixture(cls,H,alpha,partitions,weights):
  a=object.__new__(cls);a.pi=tuple(partitions);w=tuple(map(F,weights))
  if len(a.pi)!=len(w)or any(x<0 for x in w)or sum(w,Z)!=1:raise ValueError("explicit mixture prior")
  a.G=tuple(Grouped(H,alpha,p)for p in a.pi);a.prior={(i,g.zero):p for i,(g,p)in enumerate(zip(a.G,w))if p};return a
 def step(self,state,E):
  i,s=state;return tuple(((i,t),p)for t,p in self.G[i].step(s,E))
def control():
 H=ProductBase(({0:F(1,2),1:F(1,2)},));M=Structure(H,O,3)
 for n in range(1,7):
  for b in (F(1,2),O,F(3,2)):
   assert sum((partition_weight(x,b)for x in labels(n)),Z)==1
 # Fixed synthetic event DAG includes latent alternative native
 # contexts, no observed partition label. Test exact mixture identity.
 a=((0,1),);b=((0,0),)
 X=Charts(3,(((1,F(1,2),(0,a)),(2,F(1,2),(1,b))),((2,O,(2,a)),),((3,O,(1,a)),)))
 Q,iv,L=forward(X,M.prior,M);U=defaultdict(F)
 for (i,s),p in Q.items():U[i]+=p
 for i,G in enumerate(M.G):
  W,v,_=forward(X,{G.zero:O},G);assert U[i]==v[0]*partition_weight(M.pi[i],1)
 assert iv[0]==iv[1]==sum(U.values(),Z)
 # Robust two-architecture prior, best complete model loses ≤1 bit,
 # even when contexts favor different semantic programs.
 A=Structure.mixture(H,O,((0,0),(0,1)),(F(1,2),F(1,2)))
 out={}
 for name,x in (("shared",a),("conflict",b)):
  Y=Charts(2,(((1,O,(0,a)),),((2,O,(1,x)),)))
  _,v,_=forward(Y,A.prior,A)
  s=[]
  for G in A.G:
   _,q,_=forward(Y,{G.zero:O},G);s.append(q[0])
  assert v[0]==sum(s,Z)/2 and v[0]>=max(s)/2
  out[name]=dict(complete_mixture=str(v[0]),per_architecture=tuple(map(str,s)))
 return dict(partition_priors=18,context_partitions=len(M.pi),latent_graph_likelihood=str(iv[0]),latent_graph_states=len(Q),comparators=out)
