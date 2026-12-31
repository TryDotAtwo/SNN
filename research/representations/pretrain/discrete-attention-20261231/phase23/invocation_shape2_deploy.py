"""Portable value-renaming invariant finite expression atom."""
from fractions import Fraction as Q
from collections import Counter
from gsm_arithmetic_deploy import Cursor
from invocation_shape2 import abstraction,lookup,copy
from learned_native_fst import LEX
class Model:
 def __init__(self,w):
  r=Cursor(w);assert r.take(4)==b'IVK2';self.bound=r.field();self.trigger=r.field();mode,self.gate=r.take(2);self.mode=mode-1;self.S=[]
  for _ in range(r.u()):self.S.append(tuple(r.field() for j in range(r.u())))
  def tree():
   C=Counter()
   for _ in range(r.u()):i=r.u();C[i]=r.u()
   N={}
   for _ in range(r.u()):
    e=tuple(r.u() for _ in range(r.u()));N[e[0]]=(e,tree())
   return C,N
  self.tree=tree();assert r.i==len(w)
 def row(self,p):return self.tree[0] if self.mode<0 else lookup(self.tree,abstraction(p,self.mode))
 def source(self,p):
  if not p.endswith(self.trigger):return None
  h=tuple(m.group() for m in LEX.finditer(p))
  if not h:return None
  C=self.row(p);den=2*sum(C.values())+len(self.S);atoms=[(copy(h,g,self.bound),Q(2*C[k]+1,den)) for k,g in enumerate(self.S)]
  return lambda x:sum((v for s,v in atoms if s.startswith(x)),Q(0))
 def derive(self,p):
  h=tuple(m.group() for m in LEX.finditer(p))
  if not h or not p.endswith(self.trigger):return None
  C=self.row(p);i=max(range(len(self.S)),key=lambda j:(C[j],-j));return copy(h,self.S[i],self.bound)
