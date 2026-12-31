"""Counterexample-guided input-only context refinement for additive invariants."""
from additive_lexicon_feasibility import certificate
from affine_address_template import uv,encstr
from collections import defaultdict
from fractions import Fraction as F
import time,json

def context(x,i):
 # Canonical alternating left/right outward context with explicit boundaries.
 # Once one side ends, continue the other. No semantic role assumed.
 L=list(reversed(x[:i]));R=list(x[i+1:]);out=[]
 for j in range(max(len(L),len(R))+1):
  if j<len(L):out.append((0,L[j]))
  elif j==len(L):out.append((2,''))
  if j<len(R):out.append((1,R[j]))
  elif j==len(R):out.append((3,''))
 return tuple(out)
def matches(x,i,p):
 q=context(x,i);return q[:len(p)]==p
def keys(x,splits):
 K=[]
 for i,w in enumerate(x):
  k=(w,())
  for parent,p in splits:
   if k==parent:k=(k[0],k[1]+(int(matches(x,i,p)),))
  K.append(k)
 return tuple(K)
def pred_wire(parent,p):
 w,bits=parent
 return encstr(w)+uv(len(bits))+bytes(bits)+uv(len(p))+b''.join(bytes([tag])+encstr(t)for tag,t in p)
def witness_splits(rows,splits,witness):
 # Original signed row combination cancels each current key.
 # Nonzero weighted count for one child subtype is exactly the condition
 # for a split to invalidate this witness (not sufficient for feasibility).
 M=defaultdict(F);totals=defaultdict(F)
 for j,a in witness:
  a=F(a);x,y=rows[j];K=keys(x,splits)
  for i,k in enumerate(K):
   totals[k]+=a;q=context(x,i)
   for n in range(1,len(q)+1):M[(k,q[:n])]+=a
 assert all(z==0 for z in totals.values())
 return [(k,p,z)for (k,p),z in M.items()if z]
def refine(pairs,deadline=None,max_wire=None):
 rows=tuple(pairs);splits=[];spent=0;steps=[]
 while True:
  if deadline is not None and time.perf_counter()>=deadline:return dict(status='unresolved',splits=splits,wire=spent,steps=steps)
  R=certificate([(keys(x,splits),y)for x,y in rows],deadline=deadline)
  if R['status']!='infeasible_rational':return dict(status=R['status'],splits=splits,wire=spent,steps=steps,last=R)
  S=witness_splits(rows,splits,R['witness'])
  if not S:return dict(status='no_context_prefix_can_split_witness',splits=splits,wire=spent,steps=steps,last=R)
  k,p,z=min(S,key=lambda q:(len(pred_wire(q[0],q[1])),pred_wire(q[0],q[1])))
  c=len(pred_wire(k,p))
  if max_wire is not None and spent+c>max_wire:return dict(status='unresolved_code_budget',splits=splits,wire=spent,steps=steps,last=R)
  splits.append((k,p));spent+=c
  steps.append(dict(witness_rows=len(R['witness']),candidate_splits=len(S),split_cost=c,weighted_new_count=str(z),certificate_rank=R['rank']))

if __name__=='__main__':
 # Only the input context changes output length; no labels on occurrences.
 X=[('a','x'),('b','x'),('x','a'),('x','b'),('a','x','b'),('b','x','a')]
 def y(x):return tuple('o' for i,w in enumerate(x)for _ in range(2 if w=='x' and i and x[i-1]=='a' else 1))
 data=[(x,y(x))for x in X]
 r=refine(data,deadline=time.perf_counter()+10)
 assert r['status']=='not_excluded_by_rational_invariant'
 print(json.dumps(r))
