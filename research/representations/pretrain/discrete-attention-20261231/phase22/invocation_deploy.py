"""Portable proper finite expression generator, no arithmetic.
Reference Fraction prefix marginal over shape and hidden occurrence paths.
"""
from fractions import Fraction as Q
from functools import lru_cache
from collections import Counter,defaultdict
from gsm_arithmetic_deploy import Cursor
from learned_native_fst import LEX
import math
class Invocation:
 def __init__(self,w):
  r=Cursor(w);magic=r.take(4);self.literal=magic==b'IVL1'
  if self.literal:self.trigger=r.field();self.constant=r.field();self.gate=r.take(1)[0];assert r.i==len(w);return
  assert magic==b'IVK1';self.bound=r.field();self.trigger=r.field();self.gate,self.mode,q,g,h=r.take(5);self.k=(q+1,g,h);self.shapes=[]
  for _ in range(r.u()):self.shapes.append(tuple(r.field() for _ in range(r.u())))
  def node():
   C=Counter()
   for _ in range(r.u()):i=r.u();C[i]=r.u()
   T={}
   for _ in range(r.u()):
    e=r.field();T[e[0]]=(e,node())
   return C,T
  self.tree=node();assert r.i==len(w)
  self.sid={g:i for i,g in enumerate(self.shapes)}
 def context(self,p):
  t=self.tree;x=p[::-1];i=0
  while i<len(x) and x[i] in t[1]:
   e,n=t[1][x[i]]
   if not x.startswith(e,i):break
   i+=len(e);t=n
  return t[0]
 def source(self,p):
  if not p.endswith(self.trigger):return None
  if self.literal:return (lambda x:Q(self.constant.startswith(x))) if LEX.search(p) else None
  H=tuple(reversed([m.group() for m in LEX.finditer(p)]))
  if not H:return None
  C=self.context(p);K=len(self.shapes);den=2*sum(C.values())+K
  weights=[Q(2*C[i]+1,den) for i in range(K)]
  if self.mode in (4,5):
   atoms=[]
   for g,s in zip(self.shapes,weights):
    n=len(g)+1;a=(H*((n+len(H)-1)//len(H)))[:n]
    if self.mode==4:a=a[::-1]
    v=b''.join(x+y for x,y in zip(a,g+(self.bound,)));atoms.append((v,s))
   return lambda x:sum((s for v,s in atoms if v.startswith(x)),Q(0))
  q,a,b=self.k;r=[Q(q,256)**i for i in range(len(H))];z=sum(r);r=[x/z for x in r];a=Q(a,256);b=Q(b,256);n=len(H)
  T=[]
  for j in range(n):
   s=[x*(1-a)*(1-b) for x in r]
   w=a;v=(1-a)*b
   if j:s[j-1]+=w
   else:s=[x+w*y for x,y in zip(s,r)]
   if j+1<n:s[j+1]+=v
   else:s=[x+v*y for x,y in zip(s,r)]
   assert sum(s)==1;T.append(tuple(s))
  def atom(prefix):
   if not prefix:return Q(1)
   z=Q(0)
   for g,sw in zip(self.shapes,weights):
    delim=g+(self.bound,)
    @lru_cache(None)
    def sub(i,p,j):
     x=H[j]+delim[i];y=prefix[p:p+len(x)]
     if not x.startswith(y):return Q(0)
     if len(y)<len(x) or p+len(x)==len(prefix):return Q(1)
     if i==len(delim)-1:return Q(0)
     return sum((v*sub(i+1,p+len(x),k) for k,v in enumerate(T[j]) if v),Q(0))
    z+=sw*sum((v*sub(0,0,j) for j,v in enumerate(r) if v),Q(0))
   return z
  return atom
