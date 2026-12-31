"""Approximate log-semiring proposal scoring on exact source syntax/index.
Not a likelihood acceptance oracle: every committed edit needs exact replay.
Compact per-provider append-only arrays preserve full score rows/missing zeros.
"""
from fractions import Fraction as F
from array import array
from collections import defaultdict,Counter
import math
from qonly_sparse_source import Aho,IndexedLiteral,CopyTrie
from qonly_bank_fit import FastObs,logF

NEG=-math.inf
def logadd(a,b):
 if a==NEG:return b
 if b==NEG:return a
 if b>a:a,b=b,a
 return a+math.log1p(math.exp(b-a))
def logsum(x):
 a=NEG
 for b in x:a=logadd(a,b)
 return a
class LogObs:
 def __init__(self,raw,b,t,A):
  self.raw=raw;self.A=A;self.occ=A.match(raw);self.logt=[logF(x)for x in t]
  self.prefix=[0.]
  for x in b:
   assert x>0;self.prefix.append(self.prefix[-1]+logF(x))
  self.M={};self.S={():[(0,0.)]}
 def matches(self,s):
  if s not in self.M:
   if s in self.A.words:D=self.occ.get(s,())
   else:
    D=[];u=self.raw.find(s)
    while u>=0:D.append((u,u+len(s)));u=self.raw.find(s,u+1)
   self.M[s]=[(u,e,self.logt[u]-(self.prefix[e]-self.prefix[u]))for u,e in D]
  return self.M[s]
 @staticmethod
 def propagate(prev,matches):
  out=[];j=0;c=NEG
  for p,e,w in matches:
   while j<len(prev)and prev[j][0]<=p:c=logadd(c,prev[j][1]);j+=1
   if c!=NEG:out.append((e,c+w))
  return out
 def state(self,A):
  if A not in self.S:
   x=self.state(A[:-1]);self.S[A]=self.propagate(x,self.matches(A[-1]))if x else[]
  return self.S[A]
 def ratio_log(self,A):
  return logsum(w for _,w in self.state(A))
def literal_scores(I,O):
 stack=[(0,[(0,0.)])];R=[];cnt=0
 while stack:
  j,z=stack.pop()
  if I.I[j]:
   x=logsum(w for _,w in z);R.extend((k,x)for k in I.I[j])
  C=I.T[j]
  if len(C)<len(O.occ):it=((s,k)for s,k in C.items()if s in O.occ)
  else:it=((s,C[s])for s in O.occ if s in C)
  for s,k in it:
   y=O.propagate(z,O.matches(s));cnt+=1
   if y:stack.append((k,y))
 return R,cnt
def copy_scores(K,Q,O):
 stack=[(0,[(0,0.)])];R=[];cnt=0
 while stack:
  j,z=stack.pop()
  if K.I[j]:
   x=logsum(w for _,w in z);R.extend((k,x)for k in K.I[j])
  for i,k in K.T[j].items():
   if i<len(Q):
    y=O.propagate(z,O.matches(Q[i]));cnt+=1
    if y:stack.append((k,y))
 return R,cnt
class SparseScores:
 def __init__(self,K):
  self.ids=[array('I')for _ in range(K)];self.logs=[array('d')for _ in range(K)]
 def add(self,j,i,x):
  assert math.isfinite(x)and 0<=i<1<<32
  assert not self.ids[j]or self.ids[j][-1]<i
  self.ids[j].append(i);self.logs[j].append(x)
 def items(self,j):return zip(self.ids[j],self.logs[j])
 def payload(self):return sum(x.itemsize*len(x)for X in(self.ids,self.logs)for x in X)

def selftest():
 import itertools,random
 from qonly_sparse_source import IndexedObs
 R=random.Random(20261231);V=(b'a',b'b',b'ab',b'ba',b'aba');L=[('L',a)for n in range(1,4)for a in itertools.product(V,repeat=n)]
 Q=[('Q',a)for n in range(1,4)for a in itertools.product(range(3),repeat=n)]
 I=IndexedLiteral(L);K=CopyTrie(Q);C=Counter();max_abs=0.
 for i in range(15):
  q=V[:R.randrange(4)];a=bytes(R.choice(b'ab')for _ in range(R.randrange(9)));b=[F(R.randrange(1,5),6)for _ in a];t=[F(1,6)]*(len(a)+1)
  O=LogObs(a,b,t,I.A);E=IndexedObs(a,b,t,I.A);X,_=literal_scores(I,O);Y,_=I.score(E);assert set(dict(X))==set(dict(Y))
  for j,x in X:
   v=dict(Y)[j];want=math.log(float(v));max_abs=max(max_abs,abs(x-want));assert math.isfinite(x);C['literal_nonzero_support']+=1
  X,_=copy_scores(K,q,O);Y,_=K.score(q,E);assert set(dict(X))==set(dict(Y))
  for j,x in X:
   v=dict(Y)[j];want=math.log(float(v));max_abs=max(max_abs,abs(x-want));assert math.isfinite(x);C['copy_nonzero_support']+=1
  for seq in itertools.product(V,repeat=2):
   e=E.ratio(seq);z=O.ratio_log(seq);assert bool(e)==(z!=NEG)
   if e:max_abs=max(max_abs,abs(z-math.log(float(e))))
   C['dynamic_sequence_support']+=1
 S=SparseScores(1);S.add(0,0,0.);S.add(0,3,1.);assert list(S.items(0))==[(0,0.),(3,1.)]and S.payload()==2*(S.ids[0].itemsize+S.logs[0].itemsize)
 C['compact_storage']=1
 # Numerical error is reported, never used as a true acceptance threshold.
 return dict(checks=dict(C),observed_max_abs_log_difference=max_abs)
if __name__=='__main__':print(selftest())
