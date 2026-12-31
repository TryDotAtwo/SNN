"""Joint exact discovery of a shared lexical edit map from raw contrast relations."""
from all_use_rewrite_learner import source_contrasts,intersect,apply,rule_code
from affine_address_template import uv,encstr
from collections import defaultdict
import time
def paircode(w,z):return encstr(w)+uv(len(z))+b''.join(map(encstr,z))
def wire(H):return b'LOG1'+uv(len(H))+b''.join(paircode(w,z)for w,z in sorted(H.items()))
def solve(pairs,seconds):
 start=time.perf_counter();end=start+seconds
 E,_=source_contrasts(pairs);rels={};identity={}
 for (a,b),P in sorted(E.items()):
  if time.perf_counter()>=end:return None,dict(status='unresolved_generation')
  S=intersect(P)
  if S is None:identity[a,b]=P
  elif not S:return None,dict(status='infeasible',edge=(a,b))
  else:rels[a,b]=S
 if not rels:return None,dict(status='unidentified',unknown_identity_edges=len(identity))
 D={}
 for (a,b),S in rels.items():
  for w,K in ((a,{u for u,v in S}),(b,{v for u,v in S})):
   # Each graph node is used as both source and destination. An empty
   # right-hand fragment cannot be a valid nonempty source of another edit.
   D[w]=K if w not in D else D[w]&K
 # Identity-only edge does not bound unknown symbols. For known nodes, use
 # actual invariance constraints on the finite domains, no inferred rule.
 for (a,b),P in identity.items():
  if a in D and b in D:
   rels[a,b]=frozenset((u,v)for u in D[a]for v in D[b]if u and all(apply(y,u,v)==z for y,z in P))
 # Enforce source fragment nonempty for every actual rule use.
 for a,b in rels:D[a]={u for u in D[a]if u}
 def prop(A):
  A={w:set(K)for w,K in A.items()};change=True
  while change:
   change=False
   for (a,b),S in rels.items():
    R={(u,v)for u,v in S if u in A[a]and v in A[b]}
    if not R:return None
    for w,K in ((a,{u for u,v in R}),(b,{v for u,v in R})):
     if K!=A[w]:A[w]=K;change=True
  return None if any(not K for K in A.values())else A
 D=prop(D)
 if D is None:return None,dict(status='infeasible',edge=None)
 # Full finite optimum within known nontrivial graph; no claim unknown nodes.
 best=None;nodes=0;complete=True;nties=0
 def go(A):
  nonlocal best,nodes,complete,nties
  if time.perf_counter()>=end:complete=False;return
  A=prop(A);nodes+=1
  if A is None:return
  L=4+len(uv(len(A)))+sum(min(len(paircode(w,z))for z in K)for w,K in A.items())
  if best is not None and L>best[0]:return
  choices=[w for w,K in A.items()if len(K)>1]
  if not choices:
   H={w:next(iter(K))for w,K in A.items()};b=wire(H);assert len(b)==L
   q=(L,b,H)
   if best is None or L<best[0]:best=q;nties=1
   elif L==best[0]:
    nties+=1
    if b<best[1]:best=q
   return
  w=min(choices,key=lambda w:(len(A[w]),w))
  for z in sorted(A[w],key=lambda z:(len(paircode(w,z)),paircode(w,z))):
   go(A|{w:{z}})
   if not complete:return
 go(D)
 if best is None:return None,dict(status='infeasible'if complete else'unresolved',nodes=nodes)
 H=best[2]
 for (a,b),P in E.items():
  if a in H and b in H:
   assert H[a]and all(apply(y,H[a],H[b])==z for y,z in P)
 independent=4+len(uv(len(rels)))+sum(len(encstr(a))+len(encstr(b))+len(rule_code(*min(R,key=lambda t:(len(rule_code(*t)),rule_code(*t)))))for (a,b),R in rels.items())
 return H,dict(status='optimal'if complete else'unresolved',nodes=nodes,wire=best[0],optimal_assignments=nties if complete else None,independent_edge_wire=independent,edges=len(rels),unknown_identity_edges=sum(a not in H or b not in H for a,b in identity))
def selftest():
 P=[]
 def target(x):
  L,w,R=x;return (L,w.upper(),R)
 for L,R,W in [('l','r','ab'),('m','n','bc')]:
  for w in W:
   x=L,w,R;P.append((x,target(x)))
 E,_=source_contrasts(P);sizes={k:len(intersect(v))for k,v in E.items()}
 assert all(n>1 for n in sizes.values())
 H,r=solve(P,30);assert H=={w:(w.upper(),)for w in 'abc'}
 x=('other','a','context');z=('other','c','context')
 assert apply(target(x),H['a'],H['c'])==target(z)
 return dict(edge_ambiguity=list(sizes.values()),joint=r,unobserved_edge_exact=True)
if __name__=='__main__':
 import json;print(json.dumps(selftest()))
