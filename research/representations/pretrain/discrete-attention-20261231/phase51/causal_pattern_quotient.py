"""Exact TRAIN-state right-congruence for packed pattern extensions.

Full per-document (presence,parity) masks determine every future extension.
Keep Pareto of token count and total token varint bytes: common continuation
preserves cost dominance. This is a TRAIN likelihood quotient, not equality
on unseen raw streams. Exact-count features need a different state.
"""
from causal_feature_bitsets import Tape
from affine_address_template import uv
from collections import defaultdict,deque
import time
def enumerate_states(docs,seconds,max_labels=None):
 T=Tape(docs);start=time.perf_counter();end=start+seconds;D=defaultdict(dict);Q=deque();n=pruned=0;complete=True
 def insert(u,P,R):
  nonlocal n,pruned,complete
  if not any(P):return
  key=P,R;z=(len(u),sum(len(uv(a))for a in u));A=D[key]
  if any(a<=z[0]and b<=z[1]for a,b in A):pruned+=1;return
  if max_labels is not None and n>=max_labels:complete=False;return
  for b in tuple(A):
   if z[0]<=b[0]and z[1]<=b[1]:del A[b]
  A[z]=u;Q.append((u,P,R,z));n+=1
 root=T.root();insert((),root,root)
 while Q:
  if time.perf_counter()>=end:complete=False;break
  u,P,R,z=Q.popleft()
  if D[P,R].get(z)!=u:continue
  for a in T.A:
   PP=T.extend(P,a,False)
   if any(PP):insert(u+(a,),PP,T.extend(R,a,True))
   if not complete:break
  if not complete:break
 return dict(D),dict(complete=complete,states=len(D),labels=sum(map(len,D.values())),offered_labels=n,dominated=pruned,remaining=len(Q),seconds=time.perf_counter()-start)
def control():
 from causal_squared_features import subcounts
 from itertools import product
 X=[tuple(x)for n in range(4)for x in product((1,2),repeat=n)];T=Tape(X)
 R,s=enumerate_states(X,30)
 E=defaultdict(list)
 for u in {u for x in X for u in subcounts(x)}:
  z=T.pattern(u,False),T.pattern(u,True);E[z].append((len(u),sum(len(uv(a))for a in u)))
 for z,L in E.items():
  A=set(l for l in L if not any(k!=l and k[0]<=l[0]and k[1]<=l[1]for k in L))
  assert set(R[z])==A
 assert set(R)==set(E)
 # Highly repetitive input exhibits right-congruence collapse.
 _,r=enumerate_states([tuple((1,2)*8)],30)
 return dict(reference_patterns=sum(map(len,E.values())),quotient=s,repetitive=r)
if __name__=='__main__':
 import json;print(json.dumps(control()))
