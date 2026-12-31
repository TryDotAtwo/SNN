"""Exact packed causal subsequence parity/presence and suffix-gate feature masks.

Each document has event bits t=0..len(doc) (before raw token t; terminal included).
No history crosses document boundaries. Pattern/gate extension uses parallel
prefix scans and bitwise operations, not explicit subsequence enumeration.
"""
from collections import defaultdict
from functools import lru_cache
def prefix_scan(x,n,parity):
 M=(1<<n)-1;d=1
 while d<n:
  x=(x^(x<<d)if parity else x|(x<<d))&M;d*=2
 return x
class Tape:
 def __init__(self,docs):
  self.docs=tuple(tuple(x)for x in docs);self.full=[];self.token=[];self.offsets=[];self.n=0
  for x in self.docs:
   m=len(x)+1;self.full.append((1<<m)-1);D=defaultdict(int)
   for t,a in enumerate(x):D[a]|=1<<t
   self.token.append(dict(D));self.offsets.append(self.n);self.n+=m
  self.A=tuple(sorted({a for d in self.token for a in d}))
 def root(self):return tuple(self.full)
 def concatenate(self,M):
  r=0
  for x,k in zip(M,self.offsets):r|=x<<k
  return r
 def extend(self,P,a,parity):
  R=[]
  for x,D,M,w in zip(P,self.token,self.full,self.docs):
   z=prefix_scan(x&D.get(a,0),len(w)+1,parity)
   R.append((z<<1)&M)
  return tuple(R)
 def extend_gate(self,G,a,length):
  # Gate h of length length, extend by a on the left (a+h).
  return tuple(g&(D.get(a,0)<<(length+1))&M for g,D,M in zip(G,self.token,self.full))
 def feature(self,P,G,mode):
  if mode=='even':return self.concatenate(tuple(g&~p for g,p in zip(G,P)))
  return self.concatenate(tuple(g&p for g,p in zip(G,P)))
 def pattern(self,u,parity):
  P=self.root()
  for a in u:P=self.extend(P,a,parity)
  return P
 def gate(self,h):
  G=self.root()
  for i,a in enumerate(reversed(h)):G=self.extend_gate(G,a,i)
  return G
def control():
 from itertools import product
 from causal_squared_features import count_word
 docs=[x for n in range(5)for x in product((1,2),repeat=n)]
 T=Tape(docs);n=0
 W=[x for m in range(4)for x in product((1,2),repeat=m)]
 for u in W:
  p=T.pattern(u,True);q=T.pattern(u,False)
  for h in W:
   g=T.gate(h)
   for k,mode in ((p,'parity'),(q,'presence'),(p,'even')):
    z=T.feature(k,g,mode);ref=0;i=0
    for x in docs:
     for j in range(len(x)+1):
      y=x[:j];v=count_word(y,u);ok=not h or(len(y)>=len(h)and y[-len(h):]==h)
      b=(v&1)if mode=='parity'else int(v>0)if mode=='presence'else 1-(v&1)
      if ok and b:ref|=1<<i
      i+=1
    assert z==ref;n+=1
 return dict(feature_masks=n,event_bits=T.n,docs=len(docs))
if __name__=='__main__':
 import json;print(json.dumps(control()))
