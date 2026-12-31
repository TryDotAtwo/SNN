"""Conditional semantic identification of learned stable rank operation.
Fixed declared anchor policy; exact feasible inequality family, not learned
rank point estimate. Novel input output forced iff every relevant pair order
is forced by observed constraints. Ambiguity returns two exact witnesses.
"""
import sys,itertools
from collections import defaultdict
import pretrain_native_learned_reorder_20261231 as W
class Reach:
 def __init__(self,V,E,query_sources=None,max_bytes=None):
  self.R,n,adj=W._scc(V,E);self.n=n;C={};ind=[0]*n;self.A=[[] for i in range(n)]
  for (a,b),(w,j) in E.items():
   p,q=self.R[a],self.R[b]
   if p!=q:C[p,q]=max(C.get((p,q),0),w)
  for (p,q),w in C.items():self.A[p].append((q,w));ind[q]+=1
  order=[p for p in range(n) if not ind[p]]
  for p in order:
   for q,w in self.A[p]:
    ind[q]-=1
    if not ind[q]:order.append(q)
  assert len(order)==n
  self.cache={};self.full=False
  # Exact dimension proxy, not wall guarantee. Full bitset closure does
  # O(E * digits(n)) limb work and O(n^2) payload; lazy DFS per actual source
  # O(E+V) edge/vertex visits, caches only queried sources.
  s=n if query_sources is None else len({self.R[a] for a in query_sources if a in self.R})
  digits=(n+sys.int_info.bits_per_digit-1)//sys.int_info.bits_per_digit
  payload=2*n*((n+7)//8)
  if max_bytes is None or payload<=max_bytes:
   if len(C)*max(1,digits)<=s*(len(C)+n):
    self.full=True
    for p in reversed(order):
     a=1<<p;b=0
     for q,w in self.A[p]:
      x,y=self.cache[q];a|=x;b|=x if w else y
     self.cache[p]=(a,b)
  self.meta=dict(components=n,edges=len(C),full=self.full,full_payload_bytes=payload,limb_proxy=digits,queried_sources=s)
 def _get(self,p):
  if p in self.cache:return self.cache[p]
  a=b=0;seen=set();Q=[(p,False)]
  for q,f in Q:
   if (q,f) in seen:continue
   seen.add((q,f));a|=1<<q
   if f:b|=1<<q
   for r,w in self.A[q]:Q.append((r,f or bool(w)))
  self.cache[p]=a,b;return a,b
 def weak(self,a,b):
  if a==b:return True
  if a not in self.R or b not in self.R:return False
  x,y=self._get(self.R[a]);return bool(x>>self.R[b]&1)
 def strict(self,a,b):
  if a==b or a not in self.R or b not in self.R:return False
  x,y=self._get(self.R[a]);return bool(y>>self.R[b]&1)
def observation_graph(examples,is_anchor):
 I=tuple(range(len(examples)));V,bad,L=W.anchor_blockers(examples,I)
 if V is None:raise ValueError('incompatible examples')
 A=frozenset(a for a in V if is_anchor(a))
 if any(a in bad for a in A):raise ValueError('invalid anchor')
 U,E=W.edges(examples,I,A,L);R,info=W.ranks(U,E,bad,False)
 if R is None:raise ValueError('inconsistent rank family')
 return U,E,R
class Identifier:
 def __init__(self,examples,is_anchor,query_sources=None,max_bytes=None):
  self.examples=tuple(examples);self.is_anchor=is_anchor
  self.U,self.E,self.R=observation_graph(self.examples,is_anchor)
  self.Q=Reach(self.U,self.E,query_sources,max_bytes)
 def certify(self,x,witnesses=True):
  examples=self.examples;is_anchor=self.is_anchor;U,E,R,Q=self.U,self.E,self.R,self.Q
  return _certify(examples,x,is_anchor,U,E,R,Q,witnesses)
def certify(examples,x,is_anchor,max_bytes=None):
 query={a for a in x if not is_anchor(a)}
 return Identifier(examples,is_anchor,query,max_bytes).certify(x)
def _certify(examples,x,is_anchor,U,E,R,Q,witnesses):
 blocks=[];v=[]
 for a in x:
  if is_anchor(a):
   if v:blocks.append(tuple(v));v=[]
  else:v.append(a)
 if v:blocks.append(tuple(v))
 for v in blocks:
  first={};last={}
  for i,a in enumerate(v):
   first.setdefault(a,i);last[a]=i
  for a,b in itertools.permutations(first,2):
   # Some occurrence of a precedes some occurrence of b in input.
   if first[a]>=last[b]:continue
   if Q.weak(a,b) or Q.strict(b,a):continue
   if not witnesses:return dict(forced=False,pair=(a,b),reach=Q.meta)
   # Both relative orders are feasible: add a<=b or b<a.
   N=set(U)|{a,b};out=[];maps=[]
   for p,q,w in ((a,b,0),(b,a,1)):
    F=dict(E);old=F.get((p,q))
    if old is None or w>old[0]:F[p,q]=(w,-1)
    r,info=W.ranks(N,F,{},False);assert r is not None
    A=frozenset(z for e in examples for z in e[0] if is_anchor(z))|frozenset(z for z in x if is_anchor(z))
    z=W.Reorder(A,r);Y=z(x);assert all(z(s)==tuple(t) for s,t in examples);out.append(Y);maps.append(r)
   assert out[0]!=out[1]
   return dict(forced=False,pair=(a,b),outputs=tuple(out),witness_ranks=tuple(maps),reach=Q.meta)
 A=frozenset(a for a in x if is_anchor(a));z=W.Reorder(A,R)
 return dict(forced=True,output=z(x),reach=Q.meta)
