"""Exact lazy output DAG for shrinking nominal slice grammars.
No target length in the decoder; exact length and random access to emitted output.
"""
from dataclasses import dataclass
from bisect import bisect_right
from nominal_grammar import SliceRule
from synchronous_macro import match

@dataclass(frozen=True)
class Rope:
 kind:str
 n:int
 payload:object
 def at(self,i):
  if not 0<=i<self.n:raise IndexError(i)
  node=self;maps=[]
  while True:
   if node.kind=='literal':
    z=node.payload[i]
    for base,names in reversed(maps):
     if z>=base:z=names[z-base]
    return z
   if node.kind=='concat':
    bounds,children=node.payload;j=bisect_right(bounds,i)
    i-=0 if j==0 else bounds[j-1];node=children[j]
   elif node.kind=='slice':
    child,a,b,rev=node.payload;i=b-1-i if rev else a+i;node=child
   elif node.kind=='rebase':
    child,base,names=node.payload;maps.append((base,names));node=child
   else:raise ValueError(node.kind)
 def stream(self,l=0,r=None,reverse=False):
  if r is None:r=self.n
  if not 0<=l<=r<=self.n:raise IndexError((l,r))
  # Pending intervals traverse only requested output; no discarded giant
  # children are materialized. Scope maps are applied inner to outer.
  stack=[(self,l,r,bool(reverse),())]
  while stack:
   node,a,b,rev,maps=stack.pop()
   if a==b:continue
   if node.kind=='literal':
    for i in (range(b-1,a-1,-1)if rev else range(a,b)):
     z=node.payload[i]
     for base,names in reversed(maps):
      if z>=base:z=names[z-base]
     yield z
   elif node.kind=='concat':
    bounds,children=node.payload
    i=bisect_right(bounds,a);j=bisect_right(bounds,b-1)
    order=range(i,j+1)if rev else range(j,i-1,-1)
    for k in order:
     off=0 if k==0 else bounds[k-1];child=children[k]
     aa=max(a,off)-off;bb=min(b,bounds[k])-off
     stack.append((child,aa,bb,rev,maps))
   elif node.kind=='slice':
    child,l,r,flip=node.payload
    aa,bb=(r-b,r-a)if flip else (l+a,l+b)
    stack.append((child,aa,bb,rev^flip,maps))
   elif node.kind=='rebase':
    child,base,names=node.payload;stack.append((child,a,b,rev,maps+((base,names),)))
   else:raise ValueError(node.kind)
 def materialize(self,cap=None):
  if cap is not None and self.n>cap:raise ValueError('output exceeds declared materialization resource')
  return tuple(self.stream())
 def equals(self,y):
  # External exact comparison; y is not used by decode or its output length.
  return self.n==len(y) and all(a==b for a,b in zip(self.stream(),y))

def literal(s):return Rope('literal',len(s),tuple(s))
def concat(children):
 C=tuple(c for c in children if c.n)
 if not C:return literal(())
 if len(C)==1:return C[0]
 b=[];n=0
 for c in C:n+=c.n;b.append(n)
 return Rope('concat',n,(tuple(b),C))
def slice_node(child,a,b,rev=False):
 a=max(0,min(child.n,a));b=max(0,min(child.n,b))
 if b<=a:return literal(())
 if a==0 and b==child.n and not rev:return child
 return Rope('slice',b-a,(child,a,b,bool(rev)))
def rebase(child,base,names):
 if not names:return child
 return Rope('rebase',child.n,(child,base,tuple(names)))
def template(T,C):
 z=[]
 for a in T:
  if a[0]==0:z.append(literal((a[1],)));continue
  _,c,rev,ab,ak,bb,bk=a;n=C[c].n
  P=lambda b,k:max(0,n-k) if b else min(n,k)
  z.append(slice_node(C[c],P(ab,ak),P(bb,bk),rev))
 return concat(z)
class LazyNominal:
 def __init__(self,G):
  self.G=G;self.O=G.O;self.L=G.L;self.R=G.R;self.copy=G.copy;self.memo={}
 def decode(self,x,local=False):
  a,N,_=self.O.input(x,local);z=self.canonical(a)
  return None if z is None else rebase(z,self.O.base,N)
 def canonical(self,x):
  if x in self.memo:return self.memo[x]
  if x in self.L:z=literal(self.L[x])
  elif self.copy and x and all(t>=self.O.base for t in x):z=literal(x)
  else:
   z=None;bound=set(t for t in x if t>=self.O.base)
   for R in self.R:
    if any(a[0]==0 and a[1]>=self.O.base and a[1] not in bound for a in R.out):continue
    for C in match(R.src,x):
     if any(len(c)>=len(x)for c in C):continue
     v=[self.decode(c,True)for c in C]
     if any(y is None for y in v):continue
     z=template(R.out,v);break
    if z is not None:break
  self.memo[x]=z;return z

def selftest():
 from nominal_grammar import NominalGrammar
 from nominal_slice import Orbit
 from itertools import product
 import random
 # Construct a genuine duplicating/reversing recursive operator. Deep output
 # is intentionally huge but its exact length and sampled positions are finite DAG.
 O=Orbit(4,{1,2,3});r=SliceRule(((0,0),(1,0)),((1,0,1,0,0,1,0),(1,0,0,0,0,1,0)),'gamma')
 G=NominalGrammar(O,{},[r],True);H=LazyNominal(G)
 cases=0
 for d in range(6):
  for base in product((1,2,3),repeat=3):
   x=(0,)*d+base;y=G.decode(x);z=H.decode(x)
   assert z.equals(y)and z.materialize()==y;assert tuple(z.stream(reverse=True))==tuple(reversed(y));cases+=1
 x=(0,)*120+(1,2,3);t=H.decode(x);assert t.n==3*(2**120)
 for i in [0,1,2,t.n//2-1,t.n//2,t.n-1]:assert t.at(i) in (1,2,3)
 for a in (0,t.n//2,t.n-8):assert tuple(t.stream(a,a+5))==tuple(t.at(i)for i in range(a,a+5))
 try:t.materialize(1000);assert False
 except ValueError:pass
 # Independent random slice and nested scope mapping controls.
 rng=random.Random(17)
 for _ in range(300):
  C=[tuple(rng.randrange(5)for _ in range(rng.randrange(8)))for j in range(2)]
  T=[]
  for j in range(rng.randrange(6)):
   if rng.randrange(2):T.append((0,rng.randrange(5)))
   else:T.append((1,rng.randrange(2),rng.randrange(2),rng.randrange(2),rng.randrange(9),rng.randrange(2),rng.randrange(9)))
  from nominal_slice import execute
  z=template(T,list(map(literal,C)));y=execute(T,C);assert z.materialize()==y
  a=rng.randrange(len(y)+1);b=rng.randrange(a,len(y)+1);assert tuple(z.stream(a,b))==y[a:b] and tuple(z.stream(a,b,True))==tuple(reversed(y[a:b]))
 return dict(small_recursive=cases,random_slices=300,deep_input=len(x),deep_output_length=t.n,dag_cached_subqueries=len(H.memo),length_bits=t.n.bit_length())
if __name__=='__main__':print(selftest())
