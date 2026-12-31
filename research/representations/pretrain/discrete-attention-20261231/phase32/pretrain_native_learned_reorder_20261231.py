"""General exact stable segmented-reorder induction from opaque raw token pairs.
No source-specific semantics. Joint anchors + ranks feasibility, certified
maximum weighted raw match subset; actual code candidate, not global MDL optimum.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict,deque
from fractions import Fraction as F
import heapq,math,itertools,time
def uv(n):
 if n<0:raise ValueError('varint')
 a=bytearray()
 while n>=128:a.append((n&127)|128);n>>=7
 a.append(n);return bytes(a)
def field(x):return uv(len(x))+x
class Reader:
 def __init__(self,w):self.w=w;self.i=0
 def get(self,n):
  x=self.w[self.i:self.i+n]
  if len(x)!=n:raise ValueError('truncated')
  self.i+=n;return x
 def u(self):
  n=0;s=0
  while True:
   x=self.get(1)[0];n|=(x&127)<<s
   if x<128:return n
   s+=7
 def field(self):return self.get(self.u())
@dataclass
class Reorder:
 anchors:frozenset
 rank:dict
 def block(self,X):
  Q=[self.rank.get(a,0) for a in X]
  if all(a<=b for a,b in zip(Q,Q[1:])):return tuple(X)
  lo,hi=min(Q),max(Q)
  # Resource structure: dense rank buckets only when range width<=n.
  # Otherwise sparse keys, order only encountered ranks. Same stable
  # semantics, no universal wall-time claim.
  if hi-lo+1<=len(Q):
   B=[[] for i in range(hi-lo+1)]
   for a,r in zip(X,Q):B[r-lo].append(a)
   return tuple(itertools.chain.from_iterable(B))
  B=defaultdict(list)
  for a,r in zip(X,Q):B[r].append(a)
  return tuple(a for r in sorted(B) for a in B[r])
 def __call__(self,x):
  out=[];s=0
  for i,a in enumerate(x):
   if a in self.anchors:
    out.extend(self.block(x[s:i]));out.append(a);s=i+1
  out.extend(self.block(x[s:]));return tuple(out)
 def wire(self):
  A=sorted(self.anchors);R=defaultdict(list)
  for a,r in self.rank.items():
   if r>0:R[r].append(a)
  w=bytearray(b'SOR1'+uv(len(A))+b''.join(field(a) for a in A)+uv(len(R)))
  for r in sorted(R):
   q=sorted(R[r]);w.extend(uv(len(q))+b''.join(field(a) for a in q))
  return bytes(w)
 @classmethod
 def load(cls,w):
  r=Reader(w)
  if r.get(4)!=b'SOR1':raise ValueError('magic')
  A=[r.field() for _ in range(r.u())];M={}
  if len(A)!=len(set(A)):raise ValueError('anchor dup')
  for k in range(1,r.u()+1):
   for _ in range(r.u()):
    a=r.field()
    if a in M:raise ValueError('rank dup')
    M[a]=k
  if r.i!=len(r.w):raise ValueError('trailing')
  return cls(frozenset(A),M)
def lift(x,y):
 """Unique same-symbol occurrence lift under stable reorder."""
 if len(x)!=len(y):return None
 Q=defaultdict(deque)
 for i,a in enumerate(x):Q[a].append(i)
 out=[]
 for b in y:
  if not Q[b]:return None
  out.append(Q[b].popleft())
 return tuple(out) if not any(Q.values()) else None
def anchor_blockers(examples,indices):
 """One exact invalid-anchor witness per symbol, all prefix cuts O(length)."""
 symbols=set();bad={};cache={}
 for n in indices:
  x,y=examples[n];p=lift(x,y)
  if p is None:return None,None,dict(reason='multiset',rows=(n,))
  cache[n]=p;symbols.update(x)
  d={}
  def add(a,k):
   v=d.get(a,0)+k
   if v:d[a]=v
   else:d.pop(a,None)
  for i,(a,b) in enumerate(zip(x,y)):
   if d or a!=b:bad.setdefault(a,n)
   add(a,1);add(b,-1)
  assert not d
 return symbols,bad,cache
def edges(examples,indices,A,lifts):
 """Adjacent output edges suffice for monotone rank AND stable ties."""
 E={};V=set()
 for n in indices:
  x,y=examples[n];p=lifts[n];prev=None
  for i,a in enumerate(y):
   if a in A:prev=None;continue
   V.add(a)
   if prev is not None:
    j,b=prev;w=int(p[j]>p[i]);key=b,a
    if key not in E or w>E[key][0]:E[key]=(w,n)
   prev=i,a
 return V,E
def _scc(V,E):
 adj=defaultdict(list);rev=defaultdict(list)
 for a,b in E:adj[a].append(b);rev[b].append(a)
 seen=set();finish=[]
 for a in sorted(V):
  if a in seen:continue
  seen.add(a);stack=[(a,iter(adj[a]))]
  while stack:
   u,it=stack[-1]
   try:v=next(it)
   except StopIteration:finish.append(u);stack.pop();continue
   if v not in seen:seen.add(v);stack.append((v,iter(adj[v])))
 R={};n=0
 for u in reversed(finish):
  if u in R:continue
  S=[u];R[u]=n
  for a in S:
   for b in rev[a]:
    if b not in R:R[b]=n;S.append(b)
  n+=1
 return R,n,adj
def ranks(V,E,bad,need_blockers):
 R,n,adj=_scc(V,E)
 strict=next(((a,b) for (a,b),(w,j) in E.items() if w and R[a]==R[b]),None)
 if strict is not None:
  a,b=strict;parent={b:None};Q=[b];c=R[a]
  for u in Q:
   if u==a:break
   for v in adj[u]:
    if R[v]==c and v not in parent:parent[v]=u;Q.append(v)
  assert a in parent;path=[];u=a
  while parent[u] is not None:path.append((parent[u],u));u=parent[u]
  cycle=[strict]+list(reversed(path));rows={E[e][1] for e in cycle};nodes={a for e in cycle for a in e}
  blockers={a:bad[a] for a in nodes} if need_blockers else {}
  rows.update(blockers.values())
  return None,dict(reason='strict_cycle',rows=tuple(sorted(rows)),
    cycle=tuple((a,b,E[a,b][0],E[a,b][1]) for a,b in cycle),anchor_blockers=blockers)
 # Condensation DAG, maximum constraint weight for each arc.
 C={};ind=[0]*n;A=[[] for i in range(n)]
 for (a,b),(w,j) in E.items():
  p,q=R[a],R[b]
  if p!=q:C[p,q]=max(C.get((p,q),0),w)
 for (p,q),w in C.items():A[p].append((q,w));ind[q]+=1
 Q=[i for i in range(n) if ind[i]==0];h=[0]*n
 for p in Q:
  for q,w in A[p]:
   h[q]=max(h[q],h[p]+w);ind[q]-=1
   if ind[q]==0:Q.append(q)
 assert len(Q)==n
 return {a:h[R[a]] for a in V},dict(scc=n,max_rank=max(h,default=0),edges=len(E))
def learn(examples,indices=None,anchors=None):
 """Exact feasibility jointly over anchors/ranks if anchors=None.
 Maximal admissible anchor set, then minimal-height ranks. Fixed anchors
 also supported; feasibility theorem not a global code optimizer."""
 if indices is None:indices=tuple(range(len(examples)))
 else:indices=tuple(indices)
 V,bad,L=anchor_blockers(examples,indices)
 if V is None:return None,L
 if anchors is None:A=frozenset(V-set(bad));joint=True
 else:
  A=frozenset(anchors);joint=False
  z=next((a for a in A if a in bad),None)
  if z is not None:return None,dict(reason='invalid_anchor',rows=(bad[z],),symbol=z)
 U,E=edges(examples,indices,A,L);R,info=ranks(U,E,bad,joint)
 if R is None:return None,info
 model=Reorder(A,R)
 for i in indices:
  x,y=examples[i];assert model(x)==tuple(y)
 return model,dict(feasible=True,anchors=len(A),symbols=len(V),**info)
def hitprod(model,examples,weights):
 p=F(1);H=[]
 for i,(x,y) in enumerate(examples):
  if model(x)==tuple(y):p*=weights[i];H.append(i)
 return p,tuple(H)
def optimize_raw(examples,weights,max_nodes=None,anchors=None):
 """Exact maximum product of nonnegative raw hit bonuses (>=1).
 Joint maximal admissible anchors unless fixed. Infeasible certificate
 includes cycle supports AND newly-admissible-anchor blockers. Returns
 certified unresolved raw upper under node cap, best actual priced model
 among evaluated witnesses only (NOT exhaustive MDL optimum).
 """
 weights=tuple(F(w) for w in weights)
 if len(weights)!=len(examples) or any(w<1 for w in weights):raise ValueError('hit bonuses')
 N=len(examples);compatible=tuple(i for i,(x,y) in enumerate(examples) if lift(x,y) is not None)
 S=sum(1<<i for i in compatible);U=math.prod((weights[i] for i in compatible),start=F(1))
 best=Reorder(frozenset() if anchors is None else frozenset(anchors),{})
 b,H=hitprod(best,examples,weights);priced=best;price=b/F(2)**(8*len(best.wire()));price_hits=H
 count=0;serial=0;seen={S};heap=[(-U,serial,S)];conflicts=0;start=time.perf_counter()
 while heap:
  neg,_,mask=heapq.heappop(heap);upper=-neg
  if upper<=b:continue
  if max_nodes is not None and count>=max_nodes:
   heapq.heappush(heap,(neg,_,mask));break
  I=[];s=mask
  while s:
   v=s&-s;i=v.bit_length()-1;I.append(i);s^=v
  m,info=learn(examples,I,anchors);count+=1
  if m is not None:
   v,J=hitprod(m,examples,weights)
   if v>b:best,b,H=m,v,J
   q=v/F(2)**(8*len(m.wire()))
   if q>price:priced,price,price_hits=m,q,J
   continue
  conflicts+=1;rows=info['rows'];assert rows and all(mask&(1<<i) for i in rows)
  for i in rows:
   z=mask^(1<<i)
   if z in seen:continue
   seen.add(z);v=upper/weights[i]
   if v>b:serial+=1;heapq.heappush(heap,(-v,serial,z))
 upper=max([b]+[-x[0] for x in heap]);assert upper>=b
 return dict(model=best,raw_lower=b,raw_upper=upper,raw_optimal=upper==b,hit_rows=H,priced_model=priced,priced_bonus=price,
    priced_hit_rows=price_hits,nodes=count,conflicts=conflicts,queued=len(heap),compatible=len(compatible),wall_s=time.perf_counter()-start)
