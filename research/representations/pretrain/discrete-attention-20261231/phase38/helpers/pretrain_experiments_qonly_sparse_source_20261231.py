"""Exact sparse occurrence/ordinal-trie source compiler.
No empirical fitting. Removes candidate×question full scans for literal and
copy banks, keeps explicit invalid fallback masks separate from valid zero.
"""
from fractions import Fraction as F
from collections import defaultdict,deque,Counter
from qonly_stop_launch import Observer
from qonly_bank_fit import FastObs,LiteralTrie

class Aho:
 def __init__(self,words):
  self.words=frozenset(map(bytes,words));assert all(self.words)
  self.edge=[{}];self.fail=[0];self.out=[[]]
  for w in sorted(self.words):
   j=0
   for x in w:
    if x not in self.edge[j]:
     self.edge[j][x]=len(self.edge);self.edge.append({});self.fail.append(0);self.out.append([])
    j=self.edge[j][x]
   self.out[j].append(w)
  Q=deque(self.edge[0].values())
  while Q:
   j=Q.popleft()
   for x,k in self.edge[j].items():
    h=self.fail[j]
    while h and x not in self.edge[h]:h=self.fail[h]
    f=self.edge[h].get(x,0);self.fail[k]=f;self.out[k]+=self.out[f];Q.append(k)
 def match(self,raw):
  D=defaultdict(list);j=0
  for i,x in enumerate(raw,1):
   while j and x not in self.edge[j]:j=self.fail[j]
   j=self.edge[j].get(x,0)
   for w in self.out[j]:D[w].append((i-len(w),i))
  return dict(D)

class IndexedObs(FastObs):
 def __init__(self,a,b,t,A):
  super().__init__(a,b,t);self.A=A;self.occ=A.match(a)
 def matches(self,s):
  if s not in self.A.words:return super().matches(s)
  if s not in self.M:
   R=[]
   for u,e in self.occ.get(s,()):
    w=self.t[u]
    for b in self.b[u:e]:w/=b
    R.append((u,e,w))
   self.M[s]=R
  return self.M[s]

class IndexedLiteral:
 def __init__(self,P):
  self.T=[{}];self.I=[[]];words=set()
  for i,p in enumerate(P):
   j=0
   for s in p[1]:
    words.add(s)
    if s not in self.T[j]:self.T[j][s]=len(self.T);self.T.append({});self.I.append([])
    j=self.T[j][s]
   self.I[j].append(i)
  self.A=Aho(words)
 def score(self,O):
  assert O.A is self.A;stack=[(0,[(0,F(1))])];R=[];cnt=0
  while stack:
   j,z=stack.pop()
   if self.I[j]:
    x=sum((w for _,w in z),F(0));R.extend((k,x)for k in self.I[j])
   child=self.T[j]
   # Intersect smaller dictionary with larger, no full literal root scan.
   if len(child)<len(O.occ):it=((s,k)for s,k in child.items()if s in O.occ)
   else:it=((s,child[s])for s in O.occ if s in child)
   for s,k in it:
    y=Observer.propagate(z,O.matches(s));cnt+=1
    if y:stack.append((k,y))
  return R,cnt

class CopyTrie:
 def __init__(self,P):
  self.P=tuple(P);self.T=[{}];self.I=[[]];self.required=[]
  for j,(_,t) in enumerate(P):
   assert t and all(isinstance(i,int)and i>=0 for i in t)
   self.required.append(max(t)+1);q=0
   for i in t:
    if i not in self.T[q]:self.T[q][i]=len(self.T);self.T.append({});self.I.append([])
    q=self.T[q][i]
   self.I[q].append(j)
 def invalid_masks(self,counts):
  # All invalid rows for any provider solely by maximum required ordinal.
  D=defaultdict(int)
  for j,n in enumerate(counts):D[n]|=1<<j
  S=0;R={};mx=max(self.required,default=0)
  for m in range(mx+1):R[m]=S;S|=D[m]
  # provider required=m, invalid if count<m -> R[m].
  return tuple(R[m]for m in self.required)
 def score(self,Q,O):
  stack=[(0,[(0,F(1))])];R=[];cnt=0
  while stack:
   j,z=stack.pop()
   if self.I[j]:
    s=sum((w for _,w in z),F(0));R.extend((k,s)for k in self.I[j])
   for i,k in self.T[j].items():
    if i<len(Q):
     y=Observer.propagate(z,O.matches(Q[i]));cnt+=1
     if y:stack.append((k,y))
  return R,cnt
def selftest():
 import random,itertools
 R=random.Random(20261231);C=Counter();V=(b'a',b'b',b'ab',b'ba',b'aba',b'aa')
 L=[('L',x)for k in range(1,4)for x in itertools.product(V,repeat=k)]
 Q=[('Q',x)for k in range(1,4)for x in itertools.product(range(4),repeat=k)]
 I=IndexedLiteral(L);T=LiteralTrie(L);K=CopyTrie(Q)
 D=[tuple(V[R.randrange(len(V))]for _ in range(R.randrange(5)))for _ in range(20)]
 masks=K.invalid_masks([len(q)for q in D])
 for i,q in enumerate(D):
  a=bytes(R.choice(b'ab')for _ in range(R.randrange(10)));b=[F(R.randrange(1,5),6)for _ in a];t=[F(1,6)]*(len(a)+1)
  O=IndexedObs(a,b,t,I.A);base=FastObs(a,b,t)
  for s in V:assert O.matches(s)==base.matches(s);C['overlap_occurrences']+=1
  x,_=I.score(O);y=T.score(base);assert dict(x)==dict(y);C['literal_score_cells']+=len(L)
  x,_=K.score(q,O);x=dict(x)
  for j,(_,p) in enumerate(Q):
   invalid=any(h>=len(q)for h in p);assert bool(masks[j]>>i&1)==invalid
   if not invalid:assert x.get(j,F(0))==base.ratio(tuple(q[h]for h in p))
   else:assert j not in x
   C['copy_score_and_invalid']+=1
 return dict(C)
if __name__=='__main__':print(selftest())
