"""Exact finite transduction compiler and equivalence on a regular admitted domain.

Conventional subsequential transducers, applied to learned all-use string edits.
Witnesses come from live product states and uniquely constrained output delays,
not a guessed word-length test horizon.
"""
from collections import deque

class T:
 def __init__(self,A,E,F,start=0):
  self.A=tuple(A);self.E=E;self.F=F;self.start=start
 def feed(self,q,x):
  Y=[]
  for a in x:
   q,z=self.E[q][a];Y.extend(z)
  return q,tuple(Y)
 def run(self,x):
  q,y=self.feed(self.start,x);z=self.F[q]
  return None if z is None else y+z

def edit(A,u,v):
 u,v=tuple(u),tuple(v)
 if not u:raise ValueError('pattern must be nonempty')
 E=[];F=[u[:i]for i in range(len(u))]
 for i in range(len(u)):
  e={}
  for a in A:
   B=u[:i]+(a,);Y=[]
   while B and B!=u[:len(B)]:
    Y.append(B[0]);B=B[1:]
   if B==u:Y.extend(v);B=()
   e[a]=(len(B),tuple(Y))
  E.append(e)
 return T(A,E,F)

def identity(A):return T(A,[{a:(0,(a,))for a in A}],[()])
def compose(P,Q):
 if P.A!=Q.A:raise ValueError('declare common actual symbol universe')
 S=[(P.start,Q.start)];idx={S[0]:0};E=[];F=[]
 for a,b in S:
  e={}
  for w in P.A:
   r,z=P.E[a][w];s,y=Q.feed(b,z);p=r,s
   if p not in idx:idx[p]=len(S);S.append(p)
   e[w]=idx[p],y
  E.append(e)
  if P.F[a] is None:F.append(None)
  else:
   q,y=Q.feed(b,P.F[a]);z=Q.F[q];F.append(None if z is None else y+z)
 return T(P.A,E,F)
def edits(A,R):
 P=identity(A)
 for u,v in R:P=compose(P,edit(A,u,v))
 return P
def cancel(x,y):
 i=0
 while i<min(len(x),len(y))and x[i]==y[i]:i+=1
 return x[i:],y[i:]

class DFA:
 def __init__(self,A,E,F,start=0):
  self.A=tuple(A);self.E=E;self.F=set(F);self.start=start
 def accept(self,x):
  d=self.start
  for a in x:d=self.E[d][a]
  return d in self.F

def all_words(A):return DFA(A,[{a:0 for a in A}],{0})
def finite_language(A,words):
 E=[{}];F=set()
 for x in words:
  q=0
  for a in x:
   if a not in E[q]:E[q][a]=len(E);E.append({})
   q=E[q][a]
  F.add(q)
 dead=len(E);E.append({})
 for e in E:
  for a in A:e.setdefault(a,dead)
 return DFA(A,E,F)

def equivalent(P,Q,D):
 if P.A!=Q.A or P.A!=D.A:raise ValueError('same input universe')
 # Reachable finite product. Domains of P,Q may be partial; acceptance
 # mismatch is independently a witness, not treated as raw equality.
 A=P.A;S=[(P.start,Q.start,D.start)];I={S[0]:0};E=[];rev=defaultdict(list)
 for p,q,d in S:
  j=I[p,q,d];L={}
  for a in A:
   r,y=P.E[p][a];s,z=Q.E[q][a];h=D.E[d][a];v=r,s,h
   if v not in I:I[v]=len(S);S.append(v)
   k=I[v];L[a]=(k,y,z);rev[k].append((j,a))
  E.append(L)
 live={i:()for i,(p,q,d)in enumerate(S)if d in D.F};queue=deque(live)
 while queue:
  k=queue.popleft()
  for j,a in rev[k]:
   if j not in live:live[j]=(a,)+live[k];queue.append(j)
 if 0 not in live:return dict(equivalent=True,states=len(S),live=0,checked=0)
 # First check acceptance domains along the live reachable graph.
 for j,(p,q,d)in enumerate(S):
  if d in D.F and ((P.F[p]is None)!=(Q.F[q]is None)):
   # Obtain a reaching path without any word bound.
   Z=deque([0]);R={0:()}
   while Z:
    k=Z.popleft()
    if k==j:break
    for a,(h,_,_)in E[k].items():
     if h not in R:R[h]=R[k]+(a,);Z.append(h)
   return dict(equivalent=False,witness=R[j],reason='domain')
 # For partial transducers, restrict to accepted domain of both, since
 # both undefined is equal. Recompute live accepting suffix from these.
 live={i:()for i,(p,q,d)in enumerate(S)if d in D.F and P.F[p] is not None and Q.F[q] is not None};queue=deque(live)
 while queue:
  k=queue.popleft()
  for j,a in rev[k]:
   if j not in live:live[j]=(a,)+live[k];queue.append(j)
 if 0 not in live:return dict(equivalent=True,states=len(S),live=0,checked=0)
 def witness(x,reason):
  assert D.accept(x)and P.run(x)!=Q.run(x),(x,reason)
  return dict(equivalent=False,witness=x,reason=reason,states=len(S),live=len(live))
 U={0:((),(),())};Z=deque([0]);checked=0
 while Z:
  j=Z.popleft();w,l,r=U[j];p,q,d=S[j];checked+=1
  if d in D.F and P.F[p] is not None:
   if l+P.F[p]!=r+Q.F[q]:return witness(w,'final delay')
  for a,(k,y,z)in E[j].items():
   if k not in live:continue
   b=w+(a,);L,R=cancel(l+y,r+z)
   if L and R:return witness(b+live[k],'noncomparable output')
   if k in U:
    old,L0,R0=U[k]
    if (L,R)!=(L0,R0):
     for v in (b,old):
      v=v+live[k]
      if P.run(v)!=Q.run(v):return witness(v,'conflicting delay')
     raise AssertionError('two unequal reduced delays cannot both close')
   else:U[k]=(b,L,R);Z.append(k)
 return dict(equivalent=True,states=len(S),live=len(live),checked=checked)

from collections import defaultdict

def control():
 from itertools import product
 from all_use_rewrite_learner import apply
 A=tuple('abcd');X=[x for n in range(5)for x in product(A,repeat=n)]
 R=[(('a',),('b',)),(('c',),('d',)),(('a','b'),('c',)),(('b','c'),('d',)),(('a','a'),())]
 N=0
 for u,v in R:
  P=edit(A,u,v)
  for x in X:assert P.run(x)==apply(x,u,v);N+=1
 out=[]
 for r,s in ((R[0],R[1]),(R[2],R[3]),(R[0],(('b',),('c',)))):
  P,Q=edits(A,(r,s)),edits(A,(s,r));a=equivalent(P,Q,all_words(A))
  if a['equivalent']:assert all(P.run(x)==Q.run(x)for x in X)
  else:assert P.run(a['witness'])!=Q.run(a['witness'])
  out.append(a)
 # Restricted regular/finite context can remove a real global conflict.
 D=finite_language(A,[tuple('c'),tuple('d'),tuple('bb'),()])
 P,Q=edits(A,(R[0],(('b',),('c',)))),edits(A,((('b',),('c',)),R[0]))
 a=equivalent(P,Q,D);assert a['equivalent'];out.append(a)
 return dict(direct_controls=N,proof_controls=out)
if __name__=='__main__':
 import json;print(json.dumps(control()))
