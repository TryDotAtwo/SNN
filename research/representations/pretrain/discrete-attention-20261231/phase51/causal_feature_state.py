"""Compile causal selected subsequence states into mixed exact/parity/presence trie.

Only required semiring states are kept; exact-count ancestor subsumes parity and
presence where necessary. Suffix gates and base share a bounded tail derived
from learned model. The declared logical bits exclude Python metadata.
"""
from collections import defaultdict,deque
from fractions import Fraction as F
from causal_squared_features import base_counts,transform

class State:
 def __init__(self,model):
  self.M,self.q,self.W=model
  req=defaultdict(set)
  for (f,y),w in self.W.items():
   u,h,m=f;k=0 if m==0 else 1 if m in(1,3)else 2
   for j in range(len(u)+1):req[u[:j]].add(k)
  self.req={u:({0}if 0 in K else K)for u,K in req.items()}
  self.count={u:{k:int(not u)for k in K}for u,K in self.req.items()}
  self.up=defaultdict(list)
  for u in self.req:
   if u:self.up[u[-1]].append(u)
  for t in self.up:self.up[t].sort(key=lambda u:-len(u))
  self.tail=deque(maxlen=max([self.M[0]]+[len(f[1])for f,y in self.W]))
 def get(self,u,k):
  if not u:return 1
  R=self.count[u]
  if 0 in R:
   v=R[0]
   if k==0:return v
   return v&1 if k==1 else int(v>0)
  return R[k]
 def push(self,t):
  if not t:raise ValueError('STOP terminates chain, not a raw symbol')
  for u in self.up.get(t,()):
   R=self.count[u]
   for k in R:
    v=self.get(u[:-1],k)
    if k==0:R[k]+=v
    elif k==1:R[k]^=v
    else:R[k]|=v
  self.tail.append(t)
 def probs(self):
  x=tuple(self.tail);D=base_counts(self.M,x,self.q);den=sum(D);A=[0]*self.q
  for (f,y),w in self.W.items():
   u,h,m=f
   if h and (len(h)>len(x)or x[-len(h):]!=h):continue
   n=self.get(u,0 if m==0 else 1 if m in(1,3)else 2)
   A[y]+=w*(1-n if m==3 else n)
  Z=den*(1+sum(a*a for a in A))
  return tuple(F(n+den*a*a,Z)for n,a in zip(D,A))
 def logical_bits(self):
  counts=sum(max(1,v.bit_length())if k==0 else 1 for u,R in self.count.items()if u for k,v in R.items())
  return dict(state_count_bits=counts,tail_bits=len(self.tail)*(self.q-1).bit_length(),states=sum(len(R)for u,R in self.count.items()if u))
def control():
 from causal_squared_features import base_fit,events,predict
 from itertools import product
 # Independent mixed semiring control: multiple modes share actual prefixes,
 # including exact count child, repeated symbols and suffix gates.
 docs=[x for n in range(4)for x in product((1,2),repeat=n)]
 M=base_fit(events(docs),3,2)
 W={(((1,1,2),(1,),0),1):1,(((1,1),(2,),1),2):-1,(((2,1),(),2),0):1,(((1,2),(),3),2):1,(((),(),0),1):1}
 model=M,3,W;n=0
 for x in (x for j in range(7)for x in product((1,2),repeat=j)):
  S=State(model);u=()
  assert S.probs()==predict(model,u)
  for t in x:S.push(t);u+=(t,);assert S.probs()==predict(model,u);n+=1
 return dict(prefix_controls=n,bits=S.logical_bits())
if __name__=='__main__':
 import json;print(json.dumps(control()))
