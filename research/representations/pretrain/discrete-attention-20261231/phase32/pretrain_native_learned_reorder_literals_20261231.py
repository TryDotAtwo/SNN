"""Matched literal adjacent-swap control for learned rank sorting.
Finite observed pair table, explicit anchor policy/unknowns and acyclic
termination certificate; no learned rank used during execution."""
from dataclasses import dataclass
from collections import defaultdict
import pretrain_native_learned_reorder_20261231 as W
import pretrain_native_learned_reorder_compiled_20261231 as K
@dataclass
class PairRep:
 exceptions:frozenset
 default_anchor:bool
 pairs:frozenset
 def block(self,X):
  z=list(X);i=1
  while i<len(z):
   if (z[i-1],z[i]) in self.pairs:
    z[i-1],z[i]=z[i],z[i-1];i=max(1,i-1)
   else:i+=1
  return tuple(z)
 def __call__(self,X):
  Z=[];s=0
  for i,a in enumerate(X):
   if ((a in self.exceptions)!=self.default_anchor):
    Z.extend(self.block(X[s:i]));Z.append(a);s=i+1
  Z.extend(self.block(X[s:]));return tuple(Z)
 def acyclic(self):
  # Pair (a,b) swaps to b,a, so strict rank(b)<rank(a).
  V={a for q in self.pairs for a in q};E={(b,a):(1,-1) for a,b in self.pairs}
  R,info=W.ranks(V,E,{},False);return R is not None
 def wire(self):
  A=sorted(self.exceptions|{a for q in self.pairs for a in q});I={a:i for i,a in enumerate(A)}
  w=bytearray(b'SOR3'+bytes([int(self.default_anchor)])+W.uv(len(A))+b''.join(W.field(a) for a in A))
  w.extend(W.uv(len(self.exceptions))+b''.join(W.uv(I[a]) for a in sorted(self.exceptions)))
  w.extend(W.uv(len(self.pairs))+b''.join(W.uv(I[a])+W.uv(I[b]) for a,b in sorted(self.pairs)))
  return bytes(w)
 @classmethod
 def load(cls,w):
  r=W.Reader(w)
  if r.get(4)!=b'SOR3':raise ValueError('magic')
  d=r.get(1)[0]
  if d>1:raise ValueError('anchor')
  A=[r.field() for _ in range(r.u())]
  if len(A)!=len(set(A)):raise ValueError('symbol')
  def sym():
   i=r.u()
   if i>=len(A):raise ValueError('index')
   return A[i]
  S=[sym() for _ in range(r.u())];P=[(sym(),sym()) for _ in range(r.u())]
  if len(S)!=len(set(S)) or len(P)!=len(set(P)) or r.i!=len(r.w):raise ValueError('duplicates/trailing')
  z=cls(frozenset(S),bool(d),frozenset(P))
  if not z.acyclic():raise ValueError('cyclic rewrite')
  return z
def from_rank(model,examples):
 """Actual observed rank-matching examples determine all required literal
 inversion pair types; reproduces every such example exactly."""
 P=set();hits=[]
 def anchor(a):return ((a in model.exceptions)!=model.default_anchor)
 for i,(x,y) in enumerate(examples):
  if model(x)!=tuple(y):continue
  hits.append(i);s=0
  for j in range(len(x)+1):
   if j<len(x) and not anchor(x[j]):continue
   X=x[s:j]
   for k,a in enumerate(X):
    for b in X[k+1:]:
     if model.rank.get(a,0)>model.rank.get(b,0):P.add((a,b))
   s=j+1
 z=PairRep(model.exceptions,model.default_anchor,frozenset(P));assert z.acyclic()
 for i in hits:
  x,y=examples[i];assert z(x)==tuple(y)
 return z,dict(matched_training_rows=len(hits),pairs=len(P),bytes=len(z.wire()))
@dataclass
class RankedDict(K.Rep):
 """Same rank semantics as SOR2, alternate actual shared symbol dictionary."""
 def wire(self):
  A=sorted(self.exceptions|{a for a,v in self.rank.items() if v>0});I={a:i for i,a in enumerate(A)}
  R=defaultdict(list)
  for a,v in self.rank.items():
   if v>0:R[v].append(a)
  w=bytearray(b'SOR4'+bytes([int(self.default_anchor)])+W.uv(len(A))+b''.join(W.field(a) for a in A))
  w.extend(W.uv(len(self.exceptions))+b''.join(W.uv(I[a]) for a in sorted(self.exceptions)))
  w.extend(W.uv(len(R)))
  for k in sorted(R):
   S=sorted(R[k]);w.extend(W.uv(len(S))+b''.join(W.uv(I[a]) for a in S))
  return bytes(w)
 @classmethod
 def load(cls,w):
  r=W.Reader(w)
  if r.get(4)!=b'SOR4':raise ValueError('magic')
  d=r.get(1)[0]
  if d>1:raise ValueError('anchor')
  A=[r.field() for _ in range(r.u())]
  if len(A)!=len(set(A)):raise ValueError('symbol')
  def sym():
   i=r.u()
   if i>=len(A):raise ValueError('index')
   return A[i]
  S=[sym() for _ in range(r.u())];R={}
  if len(S)!=len(set(S)):raise ValueError('dup')
  for k in range(1,r.u()+1):
   for _ in range(r.u()):
    a=sym()
    if a in R:raise ValueError('rank dup')
    R[a]=k
  if r.i!=len(r.w):raise ValueError('trailing')
  return cls(frozenset(S),bool(d),R)
def load(w):
 if w.startswith(b'SOR3'):return PairRep.load(w)
 if w.startswith(b'SOR4'):return RankedDict.load(w)
 return K.Rep.load(w)
