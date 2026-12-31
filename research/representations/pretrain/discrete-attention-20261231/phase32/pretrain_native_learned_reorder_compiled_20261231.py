"""Compiled exact segmented reorder support and explicit unknown anchor policies."""
import time,math,heapq,itertools
from collections import defaultdict
from dataclasses import dataclass
import pretrain_native_learned_reorder_20261231 as W
@dataclass
class Rep:
 exceptions:frozenset
 default_anchor:bool
 rank:dict
 def __call__(self,X):
  B=W.Reorder(frozenset(),self.rank);out=[];s=0
  for i,a in enumerate(X):
   if ((a in self.exceptions) != self.default_anchor):
    out.extend(B.block(X[s:i]));out.append(a);s=i+1
  out.extend(B.block(X[s:]));return tuple(out)
 def wire(self):
  A=sorted(self.exceptions);R=defaultdict(list)
  for a,r in self.rank.items():
   if r>0:R[r].append(a)
  w=bytearray(b'SOR2'+bytes([int(self.default_anchor)])+W.uv(len(A))+b''.join(W.field(a) for a in A)+W.uv(len(R)))
  for r in sorted(R):
   q=sorted(R[r]);w.extend(W.uv(len(q))+b''.join(W.field(a) for a in q))
  return bytes(w)
 @classmethod
 def load(cls,w):
  r=W.Reader(w)
  if r.get(4)!=b'SOR2':raise ValueError('magic')
  default=r.get(1)[0]
  if default>1:raise ValueError('default')
  A=[r.field() for _ in range(r.u())];M={}
  if len(A)!=len(set(A)):raise ValueError('anchor dup')
  for k in range(1,r.u()+1):
   for _ in range(r.u()):
    a=r.field()
    if a in M:raise ValueError('rank dup')
    M[a]=k
  if r.i!=len(r.w):raise ValueError('trailing')
  return cls(frozenset(A),bool(default),M)
def representations(m,alphabet):
 # Same on declared finite alphabet, different unknown-token semantics.
 return (Rep(m.anchors,False,m.rank),Rep(frozenset(alphabet)-m.anchors,True,m.rank))
class Compiled:
 def __init__(self,examples):
  t=time.perf_counter();self.examples=tuple(examples);self.present=defaultdict(int);self.bad=defaultdict(int);self.E=defaultdict(lambda:[0,0]);self.mask=0;self.incompatible=[];self.all_alphabet=set()
  for i,(x,y) in enumerate(examples):
   x=tuple(x);y=tuple(y);p=W.lift(x,y);self.all_alphabet.update(x)
   if p is None:self.incompatible.append(i);continue
   v=1<<i;self.mask|=v
   d={}
   def add(a,k):
    z=d.get(a,0)+k
    if z:d[a]=z
    else:d.pop(a,None)
   for a,b in zip(x,y):
    self.present[a]|=v
    if d or a!=b:self.bad[a]|=v
    add(a,1);add(b,-1)
   assert not d
   for j in range(1,len(y)):self.E[y[j-1],y[j]][int(p[j-1]>p[j])]|=v
  self.compile_s=time.perf_counter()-t
 def learn(self,mask,anchors=None,verify=False):
  if mask&~self.mask:
   v=mask&~self.mask;i=(v&-v).bit_length()-1;return None,dict(reason='multiset',rows=(i,))
  V={a for a,v in self.present.items() if v&mask};bad={}
  for a,v in self.bad.items():
   z=v&mask
   if z:bad[a]=(z&-z).bit_length()-1
  if anchors is None:A=frozenset(V-set(bad));joint=True
  else:
   A=frozenset(anchors);joint=False
   z=next((a for a in A if a in bad),None)
   if z is not None:return None,dict(reason='invalid_anchor',rows=(bad[z],),symbol=z)
  U=V-A;E={}
  for (a,b),(v,w) in self.E.items():
   if a not in U or b not in U:continue
   z=w&mask
   if z:E[a,b]=(1,(z&-z).bit_length()-1)
   else:
    z=v&mask
    if z:E[a,b]=(0,(z&-z).bit_length()-1)
  R,info=W.ranks(U,E,bad,joint)
  if R is None:return None,info
  m=W.Reorder(A,R)
  if verify:
   for i,(x,y) in enumerate(self.examples):
    if mask>>i&1:assert m(x)==tuple(y)
  return m,dict(feasible=True,anchors=len(A),symbols=len(V),**info)
 def score(self,m,weights):
  n=0;H=0
  for i,(x,y) in enumerate(self.examples):
   if m(x)==tuple(y):n+=weights[i];H|=1<<i
  return n,H
 def optimize(self,weights,seconds,anchors=None):
  """Certified max additive nonnegative integer raw-hit surrogate."""
  weights=tuple(weights)
  if len(weights)!=len(self.examples) or any(not isinstance(w,int) or w<0 for w in weights):raise ValueError('weights')
  t=time.perf_counter();start=self.mask;U=sum(w for i,w in enumerate(weights) if start>>i&1)
  m=W.Reorder(frozenset() if anchors is None else frozenset(anchors),{});b,H=self.score(m,weights)
  best=m;seen={start};heap=[(-U,0,start)];serial=nodes=conflicts=0
  witnesses=[]
  while heap:
   neg,k,S=heapq.heappop(heap);upper=-neg
   if upper<=b:continue
   if time.perf_counter()-t>=seconds:heapq.heappush(heap,(neg,k,S));break
   z,info=self.learn(S,anchors);nodes+=1
   if z is not None:
    q,J=self.score(z,weights)
    if q>b:best,b,H=z,q,J;witnesses.append((z,q,J))
    continue
   conflicts+=1;rows=info['rows'];assert rows and all(S&(1<<i) for i in rows)
   for i in rows:
    S0=S^(1<<i)
    if S0 in seen:continue
    seen.add(S0);q=upper-weights[i]
    if q>b:serial+=1;heapq.heappush(heap,(-q,serial,S0))
  upper=max([b]+[-x[0] for x in heap]);return best,dict(raw_lower=b,raw_upper=upper,optimum=upper==b,
    nodes=nodes,conflicts=conflicts,queued=len(heap),compatible=self.mask.bit_count(),incompatible=len(self.incompatible),
    matched=H.bit_count(),wall_s=time.perf_counter()-t,compile_s=self.compile_s,
    symbol_support=len(self.present),pair_support=len(self.E))
