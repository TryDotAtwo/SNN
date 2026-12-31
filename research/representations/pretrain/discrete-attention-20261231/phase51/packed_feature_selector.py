"""Admissible exact first insertion over packed causal parity/presence/even features.

No maximum pattern/gate length chosen by hand. Candidate supports shrink under
extension; paid positive-hit bounds prune whole branches. Resource deadline
returns a feasible incumbent and honest incomplete search.
"""
from causal_feature_bitsets import Tape
from causal_squared_features import feature_code
from fractions import Fraction as F
from collections import defaultdict
import time
def indices(x):
 while x:
  l=x&-x;yield l.bit_length()-1;x^=l
def paid(r,b):return r/F(1<<(8*b))
def selector(docs,targets,probs,seconds):
 T=Tape(docs);end=time.perf_counter()+seconds
 assert len(targets)==T.n and len(probs)==T.n
 assert all(0<p<=1 for p in probs)
 Y=defaultdict(int)
 for i,y in enumerate(targets):Y[y]|=1<<i
 ylist=tuple(sorted(Y));Fhit=[1+1/p for p in probs]
 best=(F(1),None,None,None);gates=patterns=evals=pruned=0;complete=True
 allmask=(1<<T.n)-1;root=T.root()
 # Cache only for this finite invocation, charged in reported key count.
 H={}
 def hitprod(m):
  if m in H:return H[m]
  z=F(1)
  for i in indices(m):z*=Fhit[i]
  H[m]=z;return z
 def gain(a,y):
  return hitprod(a&Y[y])/F(1<<a.bit_count())
 def upper(S,G,y,modes,b):
  h=S&Y[y];U=hitprod(h)/F(1<<h.bit_count()) # all possible target hits, no false hits
  # Even mode = gate constant with selected odd events deactivated;
  # removing true hits can only hurt, removing non-target hits doubles gain.
  V=gain(G,y)*(1<<(S&~Y[y]&allmask).bit_count())
  return paid(max(U,V)if modes else U,b)
 def offer(u,h,m,a,y):
  nonlocal best,evals
  if not a:return
  f=u,h,m;code=feature_code(f,y,1);b=len(code);r=gain(a,y);s=paid(r,b);evals+=1
  if s>best[0]or(s==best[0]and s>1 and (len(code),code)<(len(best[3]),best[3])):
   best=s,f,y,code
 def pattern(u,P,Q,h,G,g,y):
  nonlocal patterns,pruned,complete
  if time.perf_counter()>=end:complete=False;return
  S=T.feature(P,G,'presence')
  if not S:
   # All even descendants equal the shorter constant gate.
   return
  b=min(len(feature_code((u,h,m),y,1))for m in(1,2,3))
  if upper(S,g,y,True,b)<=best[0]:pruned+=1;return
  patterns+=1
  offer(u,h,1,T.feature(Q,G,'parity'),y)
  offer(u,h,2,S,y)
  offer(u,h,3,T.feature(Q,G,'even'),y)
  for a in T.A:
   PP=T.extend(P,a,False)
   if not T.feature(PP,G,'presence'):continue
   QQ=T.extend(Q,a,True)
   pattern(u+(a,),PP,QQ,h,G,g,y)
   if not complete:return
 def gate(h,G,y):
  nonlocal gates,pruned,complete
  if time.perf_counter()>=end:complete=False;return
  g=T.concatenate(G);h0=g&Y[y]
  if not h0:return
  b=min(len(feature_code(((),h,m),y,1))for m in(1,2,3))
  # Any descendant gate and activation is a subset of G, even complement too.
  U=paid(hitprod(h0)/F(1<<h0.bit_count()),b)
  if U<=best[0]:pruned+=1;return
  gates+=1
  pattern((),root,root,h,G,g,y)
  if not complete:return
  for a in T.A:
   GG=T.extend_gate(G,a,len(h))
   if T.concatenate(GG)&Y[y]:gate((a,)+h,GG,y)
   if not complete:return
 # Actual upper bound ordering, not a probability estimate.
 order=sorted(ylist,key=lambda y:hitprod(Y[y])/F(1<<Y[y].bit_count()),reverse=True)
 for y in order:
  gate((),root,y)
  if not complete:break
 s,f,y,code=best
 return (f,y),dict(complete=complete,gate_nodes=gates,pattern_nodes=patterns,evaluations=evals,pruned=pruned,hit_product_cache=len(H),paid_ratio=str(s))
def control():
 from causal_squared_features import feature_code,subcounts
 from itertools import product
 import random
 # A proper local exact exhaustive comparison, tiny feature menu independent
 # of previous heldout. Price includes actual record bytes, no assumed gain.
 docs=[(1,2,1),(2,1),(1,1,2),(2,2)]
 T=Tape(docs);Y=[];Q=[]
 for x in docs:
  for t in x+(0,):Y.append(t);Q.append(F(1,3))
 r,z=selector(docs,Y,Q,30)
 U={u for x in docs for u in subcounts(x)};G={x[-k:]if k else()for x in docs for k in range(len(x)+1)}
 best=F(1)
 for u,h in product(U,G):
  for m in(1,2,3):
   P=T.pattern(u,m!=2);M=T.gate(h);a=T.feature(P,M,'even'if m==3 else'parity')
   for y in range(3):
    h0=sum(Y[i]==y for i in indices(a));ratio=F(4**h0,1<<a.bit_count());b=len(feature_code((u,h,m),y,1));best=max(best,paid(ratio,b))
 assert F(z['paid_ratio'])==best
 # Positive gain case with same raw docs and unusually small declared base
 # observed-target probability, not a fitted LM.
 Q=[F(1,10000)]*len(Y);r,z=selector(docs,Y,Q,30);best=F(1)
 for u,h in product(U,G):
  for m in(1,2,3):
   P=T.pattern(u,m!=2);M=T.gate(h);a=T.feature(P,M,'even'if m==3 else'parity')
   for y in range(3):
    h0=sum(Y[i]==y for i in indices(a));ratio=F(10001**h0,1<<a.bit_count());b=len(feature_code((u,h,m),y,1));best=max(best,paid(ratio,b))
 assert F(z['paid_ratio'])==best
 return dict(positive=z,selector=r)
if __name__=='__main__':
 import json;print(json.dumps(control()))
