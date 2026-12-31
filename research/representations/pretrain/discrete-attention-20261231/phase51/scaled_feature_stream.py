"""Resource-bounded cost-ordered feature+dyadic arithmetic search.

First explore exact suffix-only gates, then breadth by actual increasing
subsequence pattern length, with admissible positive-hit upper. No hand-set
maximum pattern length; code and resource bounds decide. Incomplete frontier
is explicit. Only first insertion from zero amplitudes.
"""
from causal_feature_bitsets import Tape
from causal_squared_features import feature_code
from packed_feature_selector import indices
from dyadic_amplitude import select
from fractions import Fraction as F
from collections import defaultdict,deque
import time,math
def ceil_log_inv(q):
 n,d=q.numerator,q.denominator;k=max(0,d.bit_length()-n.bit_length())
 return k if n<<k>=d else k+1
def fit(doc,targets,probs,seconds,max_live=None,max_alpha_bits=None):
 T=Tape([doc]);start=time.perf_counter();end=start+seconds
 allowed=(1<<len(doc))-1;assert len(targets)==T.n==len(probs)
 Y=defaultdict(int)
 for t,y in enumerate(targets):
  if allowed>>t&1:Y[y]|=1<<t
 B=[ceil_log_inv(p)for p in probs];best=(F(1),None,None,None);ev=excluded=gate_nodes=pattern_nodes=0;complete=True
 root=T.root();gates=[];queue=deque([((),root,tuple(sorted(Y)))])
 def possible(mask,y,b):
  # ceil log2(1/q) yields integer safe upper on even perfect target gain.
  h=mask&Y[y];z=0
  for i in indices(h):
   z+=B[i]
   if z>8*b:return True
  return False
 def offer(f,y,mask):
  nonlocal best,ev,excluded,complete
  if not mask:return
  b=len(feature_code(f,y,1));h=mask&Y[y]
  if not possible(mask,y,b+1):excluded+=1;return
  Q=[probs[i]for i in indices(h)];k,r=select(Q,mask.bit_count(),b,max(0,end-time.perf_counter()),max_alpha_bits)
  ev+=1
  if r.get('status')=='unresolved':complete=False
  v=F(r.get('paid_ratio','1'))
  if k is not None and v>best[0]:best=v,f,y,k
 # Exact all observed suffix gates until resource exhausted; safe output-level
 # pruning inherited by every descendant gate.
 while queue:
  if time.perf_counter()>=end:complete=False;break
  h,G,O=queue.popleft();g=T.concatenate(G)&allowed
  if not g:continue
  Ys=tuple(y for y in O if possible(g,y,len(feature_code(((),h,1),y,1))+1))
  if not Ys:continue
  gate_nodes+=1;gates.append((h,G,g,Ys))
  for y in Ys:
   offer(((),h,1),y,g)
   if time.perf_counter()>=end:complete=False;break
  if not complete:break
  for a in T.A:
   GG=T.extend_gate(G,a,len(h));m=T.concatenate(GG)&allowed
   if m:queue.append(((a,)+h,GG,Ys))
   if max_live is not None and len(queue)+len(gates)>max_live:complete=False;break
  if not complete:break
 # Progressively expand actual supported subsequences. Each pattern mask
 # computed once and reused across all surviving gates.
 Q=deque()
 if complete:
  for a in T.A:
   P=T.extend(root,a,False);R=T.extend(root,a,True)
   if T.concatenate(P)&allowed:Q.append(((a,),P,R))
 while complete and Q:
  if time.perf_counter()>=end:complete=False;break
  u,P,R=Q.popleft();pattern_nodes+=1
  for h,G,g,Ys in gates:
   S=T.feature(P,G,'presence')&allowed
   # If absent, every parity/presence descendant inactive and even equals
   # cheaper already-tested gate. Neither improves the incumbent.
   if not S:continue
   masks=(T.feature(R,G,'parity')&allowed,S,T.feature(R,G,'even')&allowed)
   for y in Ys:
    for m,a in zip((1,2,3),masks):
     offer((u,h,m),y,a)
     if time.perf_counter()>=end:complete=False;break
    if not complete:break
   if not complete:break
  if not complete:break
  # Pattern growth remains data-derived. No presence of child => no further
  # descendants. General positive-hit bounds at gate limit actual scoring.
  for a in T.A:
   PP=T.extend(P,a,False)
   if T.concatenate(PP)&allowed:Q.append((u+(a,),PP,T.extend(R,a,True)))
   if max_live is not None and len(Q)+len(gates)>max_live:complete=False;break
 v,f,y,k=best
 return (f,y,k),dict(complete=complete,gate_nodes=gate_nodes,pattern_nodes=pattern_nodes,exact_scales=ev,upper_excluded=excluded,remaining_gate_frontier=len(queue),remaining_pattern_frontier=len(Q),paid_ratio=v,seconds=time.perf_counter()-start)
