"""Exact rational product automaton composing independently learned channels.
Compatible streaming orientation/right-padding required; no known arithmetic.
"""
from fractions import Fraction as Q
from functools import lru_cache
from collections import defaultdict
from learned_native_fst import Native,AI,ABC,PAD,EOS,LEX
import math
class Composition:
 def __init__(self,F,tree,words):
  # Binary tree leaves are ints. This common-orientation implementation
  # is a special deployable contract of general tree-product construction.
  if F.orientation&24 or (F.orientation&1)!=bool(F.orientation&4) or bool(F.orientation&2)!=bool(F.orientation&4):raise ValueError("incompatible streamed orientation")
  self.F=F;self.tree=tree;self.words=tuple(w[::-1] if F.orientation&4 else w for w in words)
  self.L=max(map(len,self.words),default=0);self.n=self.size(tree)
  self.initial=(0,)*self.n
  self.cell=lru_cache(None)(F.cell);self.step=lru_cache(None)(self._step)
 def size(self,t):return 0 if isinstance(t,int) else 1+self.size(t[0])+self.size(t[1])
 def symbols(self,t):return tuple(w[t] if t<len(w) else PAD for w in self.words)
 def _step(self,tree,s,X):
  if isinstance(tree,int):return ((X[tree],(),Q(1)),)
  if s[0]<0:return ((PAD,s,Q(1)),)
  a,b=tree;na=self.size(a)
  L=self.step(a,s[1:1+na],X);R=self.step(b,s[1+na:],X);out=defaultdict(Q)
  for u,l,p in L:
   for v,r,q in R:
    dest,prob=self.cell(s[0],AI[u]*len(ABC)+AI[v])
    for y,w in zip(ABC,prob):
     if w:out[(y,((-1 if y==EOS else dest),)+l+r)]+=p*q*w
  return tuple((y,s,p) for (y,s),p in out.items())
 def advance(self,U,t,y=None):
  X=self.symbols(t);V=defaultdict(Q)
  for s,p in U.items():
   for v,z,q in self.step(self.tree,s,X):
    if (v!=EOS if y is None else v==y):V[z]+=p*q
  return V
 def sequence(self,U,t,r):
  for i,y in enumerate(r):
   U=self.advance(U,t+i,y)
   if not U:return Q(0)
  return sum(U.values(),Q(0))
 def likelihood(self,c):
  if any(y not in AI for y in c):return Q(0)
  out=tuple(c[::-1] if self.F.orientation&4 else c)+(EOS,)
  return self.sequence({self.initial:Q(1)},0,out)
 def tail_occupancy(self,U):
  X=self.symbols(self.L);states=list(U);idx={s:i for i,s in enumerate(states)};rows=[]
  for s in states:
   d=defaultdict(Q)
   for y,z,q in self.step(self.tree,s,X):
    if y==EOS:continue
    if z not in idx:idx[z]=len(states);states.append(z)
    d[z]+=q
   rows.append(d)
  n=len(states)
  A=[[Q(i==j) for j in range(n)]+[U.get(s,Q(0))] for i,s in enumerate(states)]
  for i,d in enumerate(rows):
   for s,v in d.items():A[idx[s]][i]-=v
  # (I-Q^T) occupancy = initial; strictly positive EOS guarantees nonsingular.
  for j in range(n):
   p=next(i for i in range(j,n) if A[i][j])
   A[j],A[p]=A[p],A[j];z=A[j][j];A[j]=[v/z for v in A[j]]
   for i in range(n):
    if i==j or not A[i][j]:continue
    z=A[i][j];A[i]=[v-z*w for v,w in zip(A[i],A[j])]
  return {s:A[i][-1] for i,s in enumerate(states) if A[i][-1]}
 def prefix(self,r):
  if any(y not in AI for y in r):return Q(0)
  if not r:return Q(1)
  if not self.F.orientation&4:return self.sequence({self.initial:Q(1)},0,r)
  target=tuple(r[::-1])+(EOS,);U={self.initial:Q(1)};z=Q(0)
  for t in range(self.L):
   z+=self.sequence(U,t,target);U=self.advance(U,t)
  z+=self.sequence(self.tail_occupancy(U),self.L,target)
  return z
 def atom_exact(self,x):
  if not x or x[-1]!=self.F.marker:return Q(0)
  return self.likelihood(x[:-1])
 def atom_prefix(self,x):
  for i,y in enumerate(x):
   if y not in AI:return self.atom_exact(x) if y==self.F.marker and i==len(x)-1 else Q(0)
  return self.prefix(x)
def assoc(n,right=False):
 if n==1:return 0
 if right:
  t=n-1
  for i in range(n-2,-1,-1):t=(i,t)
 else:
  t=0
  for i in range(1,n):t=(t,i)
 return t
def chains(F,d):
 R=list(LEX.finditer(d));out=[]
 for j,b in enumerate(R):
  if j<2 or not d.startswith(F.bound,b.end()):continue
  i=j
  while i and d[R[i-1].end():R[i].start()]==F.op:i-=1
  if j-i<2:continue
  prev=d[R[i-1].end() if i else 0:R[i].start()]
  if not prev.endswith(F.left):continue
  p=b.end()+len(F.bound);out.append((p,tuple(x.group() for x in R[i:j+1])))
 return out
if __name__=='__main__':
 F=Native.load(open('learned_native_fst.bin','rb').read())
 for words in [(b'12',b'34'),(b'0',b'100'),(b'1',b'2')]:
  C=Composition(F,(0,1),words)
  for q in [b'',b'0',b'1',b'46',b'100',b'.']:
   assert C.likelihood(q)==F.likelihood(*words,q)
   assert C.prefix(q)==F.prefix(*words,q)
 print('single learned provider exact equivalence')
 # Full raw-prefix probability normalization for a genuine two-node product.
 for side in (False,True):
  C=Composition(F,assoc(3,side),(b'3',b'7',b'15'))
  for r in (b'',b'2',b'25'):
   p=C.prefix(r);q=C.likelihood(r)+sum((C.prefix(r+bytes([y])) for y in ABC if y!=EOS),Q(0));assert p==q,(side,r,p,q)
 print('two-node exact prefix/termination identities')
