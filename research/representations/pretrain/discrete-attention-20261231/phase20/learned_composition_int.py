"""Exact integer contractions, independent tree and time eliminations.
No approximation or arithmetic library; same learned stochastic tree law.
"""
import math,itertools,time
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as Q
from learned_composition import Composition,Native,AI,ABC,EOS,PAD,assoc
class IntegerComposition(Composition):
 def __init__(self,F,tree,words):
  super().__init__(F,tree,words)
  self.D=math.lcm(*(v.denominator for s in range(len(F.cells)) for u in range(len(ABC)**2) for v in F.cell(s,u)[1]))
  self.tickets={}
  for s in range(len(F.cells)):
   for u in range(len(ABC)**2):
    d,p=F.cell(s,u);self.tickets[(s,u)]=(d,tuple(int(x*self.D) for x in p))
  self.istep=lru_cache(None)(self._istep)
 def _istep(self,tree,s,X,goal=-1):
  if isinstance(tree,int):return ((X[tree],(),1),)
  if s[0]<0:return ((PAD,s,self.D**self.size(tree)),)
  a,b=tree;na=self.size(a);L=self.istep(a,s[1:1+na],X);R=self.istep(b,s[1+na:],X);out=defaultdict(int)
  for u,l,p in L:
   for v,r,q in R:
    dest,t=self.tickets[(s[0],AI[u]*len(ABC)+AI[v])]
    choices=range(len(ABC)) if goal<0 else (AI[goal],)
    pq=p*q
    for i in choices:
     y=ABC[i];w=t[i]
     if w:out[(y,((-1 if y==EOS else dest),)+l+r)]+=pq*w
  return tuple((y,s,p) for (y,s),p in out.items())
 def likelihood_time(self,c):
  target=tuple(c[::-1] if self.F.orientation&4 else c)+(EOS,);U={self.initial:1}
  for i,y in enumerate(target):
   X=self.symbols(i);V=defaultdict(int)
   for s,p in U.items():
    for z,u,q in self.istep(self.tree,s,X,y):
     if z==y:V[u]+=p*q
   U=V
  return Q(sum(U.values()),self.D**(self.n*len(target)))
 def signature(self,a,b):
  s=0;out=[]
  for u,v in zip(a,b):
   s,t=self.tickets[(s,AI[u]*len(ABC)+AI[v])];out.append(t)
  return tuple(out)
 def product(self,S):
  # integer probability of all T-step oriented streams, including PAD after first EOS
  U={():1}
  for t in S:
   V={}
   for x,p in U.items():
    if x and x[-1]==EOS:V[x+(EOS,)]=p*self.D
    else:
     for y,q in zip(ABC,t):
      if q:V[x+(y,)]=p*q
   U=V
  return U
 def conditional(self,S,target):
  p=1
  for i,y in enumerate(target):p*=S[i][AI[y]]
  return p
 def likelihood_tree(self,c):
  target=tuple(c[::-1] if self.F.orientation&4 else c)+(EOS,);T=len(target)
  @lru_cache(None)
  def dist(t):
   if isinstance(t,int):
    return {tuple(self.words[t][k] if k<len(self.words[t]) else PAD for k in range(T)):1}
   a,b=t;L=dist(a);R=dist(b);groups=defaultdict(int)
   for u,p in L.items():
    for v,q in R.items():groups[self.signature(u,v)]+=p*q
   out=defaultdict(int)
   for S,p in groups.items():
    for seq,q in self.product(S).items():out[seq]+=p*q
   assert sum(out.values())==self.D**(self.size(t)*T)
   return out
  a,b=self.tree;L=dist(a);R=dist(b);groups=defaultdict(int)
  for u,p in L.items():
   for v,q in R.items():groups[self.signature(u,v)]+=p*q
  n=sum(p*self.conditional(S,target) for S,p in groups.items())
  return Q(n,self.D**(self.n*T))
 def bounds(self,T):
  A=len(ABC);K=len(self.F.cells);Z=sum((A-1)**t for t in range(T+1))
  time=T*(K+1)**self.n*A**max(0,self.n-1)
  def tr(t,root=False):
   if isinstance(t,int):return 0
   a,b=t;pa=1 if isinstance(a,int) else Z;pb=1 if isinstance(b,int) else Z
   return tr(a)+tr(b)+T*pa*pb*(1 if root else Z)
  return time,tr(self.tree,True)
 def likelihood_auto(self,c):
  T=len(c)+1;a,b=self.bounds(T)
  if b<a:return self.likelihood_tree(c),'tree'
  return self.likelihood_time(c),'time'
if __name__=='__main__':
 F=Native.load(open('learned_native_fst.bin','rb').read())
 for w in [(b'3',b'7',b'15'),(b'0',b'1',b'2')]:
  for side in (False,True):
   t=assoc(len(w),side);a=IntegerComposition(F,t,w);b=Composition(F,t,w)
   for y in (b'2',b'25',b'0'):
    x=a.likelihood_time(y);z=a.likelihood_tree(y);q=b.likelihood(y);assert x==z==q
 print('integer both eliminations exact equality with Fraction reference')
