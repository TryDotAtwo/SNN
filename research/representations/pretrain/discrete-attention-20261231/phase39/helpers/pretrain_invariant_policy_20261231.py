"""Exact finite invariant-policy learner on a common positive latent DAG.

Predicate and action PROGRAM bytes are interpreted by a declared causal ABI.
Observed feature incidence and positive edge factors are inputs; no raw labels
or future-dependent feature semantics are supplied by this optimizer.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from collections import Counter,defaultdict
from math import lcm
from heapq import heappush,heappop

def var(x):
 if not isinstance(x,int) or x<0:raise ValueError("varuint")
 b=bytearray()
 while x>=128:b.append(128|(x&127));x>>=7
 b.append(x);return bytes(b)
def field(x):return var(len(x))+x
@dataclass(frozen=True)
class Leaf:
 row:int
@dataclass(frozen=True)
class Test:
 f:int
 a:object
 b:object
@dataclass(frozen=True)
class Hole:
 mask:int
@dataclass(frozen=True)
class Edge:
 a:int
 b:int
 c:F
 # Each occurrence in factors is (feature-cell_id, action_id, multiplicity).
 factors:tuple=()
@dataclass(frozen=True)
class Doc:
 n:int
 edges:tuple

def walk(t):
 yield t
 if isinstance(t,Test):yield from walk(t.a);yield from walk(t.b)
def complete(t):return not any(isinstance(n,Hole)for n in walk(t))
def distinct_postorder(t):
 order=[];seen=set()
 def dfs(n):
  if n in seen:return
  if isinstance(n,Test):dfs(n.a);dfs(n.b)
  seen.add(n);order.append(n)
 dfs(t);return order

class Codec:
 def __init__(self,features,ops,rows):
  self.features=tuple(bytes(x)for x in features);self.ops=tuple(bytes(x)for x in ops)
  if len(set(self.features))!=len(self.features) or len(set(self.ops))!=len(self.ops):raise ValueError("duplicate program")
  self.rows=tuple(tuple(F(x)for x in r)for r in rows)
  if len(set(self.rows))!=len(self.rows) or not self.rows or any(len(r)!=len(self.ops)or min(r)<0 or sum(r)!=1 for r in self.rows):raise ValueError("rows")
  self.support=[];self.tickets=[]
  for r in self.rows:
   support=tuple(i for i,p in enumerate(r)if p)
   d=lcm(*(r[i].denominator for i in support));k=tuple((i,int(r[i]*d))for i in support)
   self.support.append(support);self.tickets.append((d,k))
 def leaf(self,r,index=None):
  d,k=self.tickets[r];b=bytearray(b"\0"+var(len(k)))
  if len(k)>1:b.extend(var(d))
  for i,n in k:
   b.extend(field(self.ops[i])if index is None else var(index[i]))
   if len(k)>1:b.extend(var(n))
  return bytes(b)
 def node(self,n,fmap=None,amap=None):
  if isinstance(n,Leaf):return self.leaf(n.row,amap)
  if isinstance(n,Test):return b"\1"+(field(self.features[n.f])if fmap is None else var(fmap[n.f]))
  raise ValueError("hole")
 def tables(self,nodes,indexed):
  af=Counter();ff=Counter()
  for n in nodes:
   if isinstance(n,Test):ff[n.f]+=1
   elif isinstance(n,Leaf):af.update(self.support[n.row])
  a=sorted(af,key=lambda i:(-af[i],self.ops[i]))
  f=sorted(ff,key=lambda i:(-ff[i],self.features[i]))
  amap={i:j for j,i in enumerate(a)};fmap={i:j for j,i in enumerate(f)}
  tb=var(len(a))+var(len(f))+b"".join(field(self.ops[i])for i in a)+b"".join(field(self.features[i])for i in f)
  return tb,amap,fmap
 def encode(self,t,mode):
  if not complete(t):raise ValueError("incomplete")
  header=b"IPT1"+bytes([mode]);nodes=list(walk(t))
  if mode==0:return header+b"".join(self.node(n)for n in nodes)
  if mode==2:nodes=distinct_postorder(t)
  if mode not in(1,2):raise ValueError("mode")
  tb,amap,fmap=self.tables(nodes,True)
  if mode==1:return header+tb+b"".join(self.node(n,fmap,amap)for n in nodes)
  out=[];ids={}
  for i,n in enumerate(nodes):
   v=self.node(n,fmap,amap)
   if isinstance(n,Test):v+=var(ids[n.a])+var(ids[n.b])
   ids[n]=i;out.append(v)
  return header+tb+var(len(nodes))+b"".join(out)
 def best(self,t):
  return min((self.encode(t,i)for i in range(3)),key=lambda b:(len(b),b))
 def lower(self,t):
  """Admissible extension bytes for any structural completion in ALL modes.
  Compiler hash-conses identical complete subtrees, no semantic test erasure.
  """
  if complete(t):return len(self.best(t))
  ain=min(len(self.leaf(r))for r in range(len(self.rows)))
  # All local IDs can safely be priced by the shortest 1-byte varuint.
  fakea=defaultdict(int);fakef=defaultdict(int)
  adict=min(len(self.leaf(r,fakea))for r in range(len(self.rows)))
  nodes=list(walk(t))
  ni=sum(ain if isinstance(n,Hole) else len(self.node(n)) for n in nodes)
  nd=sum(adict if isinstance(n,Hole) else len(self.node(n,fakef,fakea)) for n in nodes)
  useda={a for n in nodes if isinstance(n,Leaf)for a in self.support[n.row]}
  usedf={n.f for n in nodes if isinstance(n,Test)}
  tables=len(var(len(useda)))+len(var(len(usedf)))+sum(len(field(self.ops[i]))for i in useda)+sum(len(field(self.features[i]))for i in usedf)
  # Every already complete subtree must persist structurally in the hash-cons
  # result; count its distinct constituent records once, ignoring unresolved
  # incoming ancestors and charging minimal child IDs.
  resolved=set()
  for n in nodes:
   if not isinstance(n,Hole) and complete(n):resolved.update(walk(n))
  dbody=sum(len(self.node(n,fakef,fakea))+(2 if isinstance(n,Test)else 0)for n in resolved)
  if not resolved:dbody=adict
  dag=tables+len(var(max(1,len(resolved))))+dbody
  return 5+min(ni,tables+nd,dag)
 def decode(self,blob):
  m=memoryview(blob);p=0
  def take(n):
   nonlocal p
   if n>len(m)-p:raise ValueError("EOF")
   v=bytes(m[p:p+n]);p+=n;return v
  def vint():
   n=0;s=0
   while True:
    a=take(1)[0];n|=(a&127)<<s
    if a<128:
     if s and a==0:raise ValueError("varuint")
     return n
    s+=7
  def item():return take(vint())
  if take(4)!=b"IPT1":raise ValueError("tag")
  mode=take(1)[0]
  if mode not in(0,1,2):raise ValueError("mode")
  ao={w:i for i,w in enumerate(self.ops)};fo={w:i for i,w in enumerate(self.features)}
  if mode:
   A,N=vint(),vint();am=[ao[item()]for _ in range(A)];fm=[fo[item()]for _ in range(N)]
   if len(set(am))!=A or len(set(fm))!=N:raise ValueError("duplicate table")
  def action():return am[vint()]if mode else ao[item()]
  def feat():return fm[vint()]if mode else fo[item()]
  def node(seq=None):
   tag=take(1)[0]
   if tag==0:
    k=vint()
    if k<1:raise ValueError("empty leaf")
    D=vint()if k>1 else 1;row=[F(0)]*len(self.ops)
    for _ in range(k):
     a=action();n=vint()if k>1 else 1
     if n<=0 or row[a]:raise ValueError("ticket")
     row[a]=F(n,D)
    if sum(row)!=1:raise ValueError("normalization")
    return Leaf(self.rows.index(tuple(row)))
   if tag!=1:raise ValueError("node")
   f=feat()
   return Test(f,node(),node())if seq is None else Test(f,seq[vint()],seq[vint()])
  if mode==2:
   n=vint();seq=[]
   for _ in range(n):seq.append(node(seq))
   t=seq[-1]
  else:t=node()
  if p!=len(m):raise ValueError("trailing")
  return t

@dataclass(frozen=True)
class Block:
 n:int
 edges:tuple
 cells:tuple

class Problem:
 def __init__(self,signatures,features,ops,rows,docs):
  self.codec=Codec(features,ops,rows);self.rows=self.codec.rows
  self.sigs=tuple(signatures);N=len(self.sigs)
  if not N or len(set(self.sigs))!=N or any(x<0 or x>=(1<<len(features))for x in self.sigs):raise ValueError("distinct valid complete signature cells required")
  self.all=(1<<N)-1;self.N=N;self.M=len(self.rows)
  self.fmask=tuple(sum(1<<i for i,s in enumerate(self.sigs)if s>>f&1) for f in range(len(features)))
  self.docs=tuple(docs);self.blocks=[]
  # Compile product factors per edge/cell, and every mandatory monotone cut.
  self.compiled=[];self.edge_count=0
  for doc in self.docs:
   if doc.n<0:raise ValueError("doc")
   edges=[];diff=[0]*(doc.n+1)
   for e in doc.edges:
    if not 0<=e.a<e.b<=doc.n or e.c<0:raise ValueError("edge")
    if not e.c:continue
    by=defaultdict(Counter)
    for c,a,m in e.factors:
     if not 0<=c<N or not 0<=a<len(ops) or not isinstance(m,int)or m<1:raise ValueError("factor")
     by[c][a]+=m
    factors=[]
    for c,count in sorted(by.items()):
     tab=[]
     for row in self.rows:
      p=F(1)
      for a,m in count.items():p*=row[a]**m
      tab.append(p)
     factors.append((c,tuple(tab),max(tab)))
    # All menus-zero edge can be discarded without changing any likelihood.
    if any(not z for c,t,z in factors):continue
    edges.append((e.a,e.b,F(e.c),tuple(factors),e.factors))
    diff[e.a+1]+=1;diff[e.b]-=1
   edges.sort(key=lambda e:(e[0],e[1]))
   self.compiled.append((doc.n,tuple(edges)))
   cuts=[0];z=0
   for i in range(1,doc.n):
    z+=diff[i]
    if z==0:cuts.append(i)
   if doc.n:cuts.append(doc.n)
   k=0
   for a,b in zip(cuts,cuts[1:]):
    q=[]
    while k<len(edges)and edges[k][0]<b:
     s,t,c,f,_=edges[k]
     if t>b or s<a:raise AssertionError("cut")
     q.append((s-a,t-a,c,f));k+=1
    cells=tuple(sorted({c for _,_,_,fs in q for c,_,_ in fs}))
    self.blocks.append(Block(b-a,tuple(q),cells));self.edge_count+=len(q)
   if k!=len(edges):raise AssertionError("unused edge")
  # Each block factor depends only on listed feature cells. Components define
  # exact unrestricted assignment relaxation, not necessarily representable by
  # a single cheap feature tree.
  par=list(range(N))
  def root(i):
   while par[i]!=i:i=par[i]
   return i
  for b in self.blocks:
   for c in b.cells[1:]:par[root(c)]=root(b.cells[0])
  groups=defaultdict(list)
  for j,b in enumerate(self.blocks):groups[root(b.cells[0])if b.cells else -1].append(j)
  self.parts=tuple((tuple(sorted({c for j in js for c in self.blocks[j].cells})),tuple(js))for _,js in sorted(groups.items()))
  self.work=Counter()
  self._exact_parts={};self._edge_bounds={}
 def assign(self,t,allow_empty=False):
  out=[-1]*self.N
  def dfs(t,m):
   if isinstance(t,Hole):
    if t.mask!=m:raise AssertionError("hole mask")
   elif isinstance(t,Leaf):
    for i in range(self.N):
     if m>>i&1:out[i]=t.row
   elif isinstance(t,Test):
    r=m&self.fmask[t.f];l=m^r
    if (not l or not r)and not allow_empty:raise ValueError("empty FIT split")
    dfs(t.a,l);dfs(t.b,r)
   else:raise ValueError("tree")
  dfs(t,self.all);return tuple(out)
 def block(self,j,asn,relax):
  b=self.blocks[j];a=[F(0)]*(b.n+1);a[0]=F(1)
  for s,t,p,fs in b.edges:
   for c,table,z in fs:
    r=asn[c]
    if r<0 and not relax:raise ValueError("incomplete")
    p*=z if r<0 else table[r]
   a[t]+=a[s]*p
  self.work["block_dag_edges"]+=len(b.edges)
  return a[-1]
 def part_bound(self,i,asn,ledger):
  cells,js=self.parts[i];key=i,tuple(asn[c]for c in cells)
  if key in self._exact_parts:self.work["exact_cache_hits"]+=1;return self._exact_parts[key]
  free=[c for c in cells if asn[c]<0]
  units=sum(len(self.blocks[j].edges)+self.blocks[j].n+1 for j in js)
  # Count actual potential full DAG cell+edge evaluations, not wall/limbs.
  cost=self.M**len(free)*units
  if not free or cost<=ledger[0]:
   if free:ledger[0]-=cost;self.work["component_relaxation_units"]+=cost
   best=F(0);a=list(asn)
   for labels in product(range(self.M),repeat=len(free)):
    for c,r in zip(free,labels):a[c]=r
    v=F(1)
    for j in js:v*=self.block(j,a,False)
    if v>best:best=v
   self._exact_parts[key]=best;return best
  if key in self._edge_bounds:self.work["edge_cache_hits"]+=1;return self._edge_bounds[key]
  v=F(1)
  for j in js:v*=self.block(j,asn,True)
  self._edge_bounds[key]=v;return v
 def bound(self,asn,ledger):
  # Cheapest complete relaxations first, based on explicit work budget.
  order=sorted(range(len(self.parts)),key=lambda i:self.M**sum(asn[c]<0 for c in self.parts[i][0])*sum(len(self.blocks[j].edges)+self.blocks[j].n+1 for j in self.parts[i][1]))
  p=F(1)
  for i in order:p*=self.part_bound(i,asn,ledger)
  return p
 def raw(self,t,allow_empty=False):
  a=self.assign(t,allow_empty)
  if -1 in a:raise ValueError("incomplete")
  return self.bound(a,[0])
 def holes(self,t):
  q=[]
  def go(t,path):
   if isinstance(t,Hole):q.append((path,t.mask))
   elif isinstance(t,Test):go(t.a,path+(0,));go(t.b,path+(1,))
  go(t,());return q
 def replace(self,t,path,n):
  if not path:return n
  return Test(t.f,self.replace(t.a,path[1:],n)if path[0]==0 else t.a,self.replace(t.b,path[1:],n)if path[0]==1 else t.b)
 def choices(self,mask,allow_empty=False,split=True):
  for r in range(self.M):yield Leaf(r)
  if split:
   for f,z in enumerate(self.fmask):
    m=z&mask;l=mask^m
    if allow_empty or(m and l):yield Test(f,Hole(l),Hole(m))
 def solve(self,cap,*,max_expanded=None,max_queued=None,relax_work=0,baseline=None,seed=None,feasible=None,allow_empty=None):
  """Finite global search over all proper nonempty FIT-split feature trees.
  baseline: unpriced preinstalled leaf label (optional). seed: valid tree.
  Upper gap remains sound at queue/expansion cutoff.
  """
  if cap<0 or relax_work<0:raise ValueError("cap")
  if allow_empty is None:allow_empty=feasible is not None
  ledger=[relax_work];Q=[];serial=0;inc=F(0);best=None;wire=None
  def choose_wire(t):
   w=[self.codec.encode(t,i)for i in range(3)]
   w=[z for z in w if len(z)<=cap and (feasible is None or feasible(t,z))]
   return min(w,key=lambda b:(len(b),b))if w else None
  omitted=F(0);omitted_any=False;expanded=0;generated=0;pruned=0
  if baseline is not None:best=Leaf(baseline);wire=b"";inc=self.raw(best)
  if seed is not None:
   w=choose_wire(seed)
   if w is not None:
    v=self.raw(seed,allow_empty)/(2**(8*len(w)))
    if best is None or v>inc:best=seed;wire=w;inc=v
  def add_node(t):
   nonlocal serial,inc,best,wire,omitted,omitted_any,generated,pruned
   generated+=1;b=self.codec.lower(t)
   if b>cap:pruned+=1;return
   a=self.assign(t,allow_empty);p=self.bound(a,ledger);u=p/(2**(8*b))
   if best is not None and u<=inc:pruned+=1;return
   if complete(t):
    w=choose_wire(t)
    if w is not None:
     v=p/(2**(8*len(w)))
     if best is None or v>inc:best=t;wire=w;inc=v
    return
   if max_queued is not None and len(Q)>=max_queued:omitted=max(omitted,u);omitted_any=True;return
   heappush(Q,(-u,serial,t));serial+=1
  add_node(Hole(self.all))
  counts=[sum(1 for b in self.blocks for c in b.cells if c==i)for i in range(self.N)]
  while Q and (max_expanded is None or expanded<max_expanded):
   u,_,t=heappop(Q);u=-u
   if best is not None and u<=inc:pruned+=1;continue
   holes=self.holes(t)
   path,mask=max(holes,key=lambda pm:(sum(counts[i]for i in range(self.N)if pm[1]>>i&1),pm[1].bit_count(),tuple(-x for x in pm[0])))
   # Every structurally distinct ancestor on any branch has at least two
   # bytes in each actual codec (DAG ancestor signatures distinct structurally
   # even if empirical behavior repeats). Thus cap bounds possible depth.
   if len(path)+1<=cap//2:
    for n in self.choices(mask,allow_empty,len(path)+1<cap//2):add_node(self.replace(t,path,n))
   expanded+=1
  upper=max(inc,omitted,-Q[0][0]if Q else F(0))
  return dict(tree=best,wire=wire,score=inc,upper=upper,complete=best is not None and upper==inc or best is None and not Q and not omitted_any,
    expanded=expanded,generated=generated,queued=len(Q),pruned=pruned,relax_work_used=relax_work-ledger[0],work=dict(self.work))
 def posterior(self,t):
  asn=self.assign(t)
  if -1 in asn:raise ValueError("complete")
  C=[[F(0)]*len(self.codec.ops)for _ in range(self.N)]
  for n,edges in self.compiled:
   a=[F(0)]*(n+1);a[0]=F(1)
   weighted=[]
   for i,j,p,fs,occ in edges:
    for c,table,_ in fs:p*=table[asn[c]]
    weighted.append((i,j,p,occ));a[j]+=a[i]*p
   Z=a[-1]
   if not Z:raise ValueError("zero anchor")
   b=[F(0)]*(n+1);b[n]=F(1)
   for i,j,p,occ in reversed(weighted):
    b[i]+=p*b[j];z=a[i]*p*b[j]/Z
    for c,x,m in occ:C[c][x]+=z*m
   if b[0]!=Z:raise AssertionError("inside/outside")
  return C
 def structural_minorizer(self,old,cap,*,max_power,old_wire_bytes=None):
  """Exact additive INLINE structural M-step under complete expected counts.
  Refuses before power expansion if integer exponents exceed supplied units.
  Dictionary/DAG shortest wire of the returned feasible candidate can only
  improve its validated Jensen bound; this is not its global structural M-step.
  """
  C=self.posterior(old);D=lcm(*(x.denominator for r in C for x in r))
  K=tuple(tuple(int(x*D)for x in r)for r in C)
  powers=sum(map(sum,K))
  if powers>max_power:return None
  maxvars=cap-5
  if maxvars<0:return None
  @lru_cache(None)
  def counts(m):return tuple(sum(K[i][a]for i in range(self.N)if m>>i&1)for a in range(len(self.codec.ops)))
  def merge(out,b,v,t):
   if b<=maxvars and (b not in out or v>out[b][0]):out[b]=(v,t)
  @lru_cache(None)
  def dp(m):
   out={};c=counts(m)
   for r,row in enumerate(self.rows):
    v=F(1)
    for p,n in zip(row,c):
     if n:v*=p**n
    t=Leaf(r);merge(out,len(self.codec.leaf(r)),v,t)
   for f,z in enumerate(self.fmask):
    a=m&z;b=m^a
    if not a or not b:continue
    fee=1+len(field(self.codec.features[f]))
    for i,(p,s)in dp(b).items():
     for j,(q,t)in dp(a).items():merge(out,i+j+fee,p*q,Test(f,s,t))
   # Given same cell set, a smaller or equal code and higher raw complete
   # score dominates for all parent completions and under cap.
   kept={};v=F(-1)
   for k,(s,t)in sorted(out.items()):
    if s>v:kept[k]=(s,t);v=s
   return kept
  frontier=dp(self.all)
  if not frontier:return None
  b,(s,t)=max(frontier.items(),key=lambda kv:kv[1][0]/2**(8*D*(kv[0]+5)))
  ow=len(self.codec.best(old))if old_wire_bytes is None else old_wire_bytes;neww=self.codec.best(t)
  def val(t):
   p=F(1);a=self.assign(t)
   for i,r in enumerate(a):
    for x,n in enumerate(K[i]):
     if n:p*=self.rows[r][x]**n
   return p
  o=val(old)
  if not o:raise AssertionError("anchor count")
  # (paid new / paid old)^D >= exact lower (new expected factors/old).
  lower=(s/o)*F(2)**(-8*D*(len(neww)-ow))
  return dict(tree=t,wire=neww,power=D,lower=lower,count_power_sum=powers,frontier=len(frontier),inline_bytes=b+5)

# Complete ordered-DAG fallback. A Test record here has integer child IDs,
# not recursive child nodes. Decode into recursive semantics only if needed.
def encode_ordered(codec,seq):
 if not seq:raise ValueError("empty program")
 tb,amap,fmap=codec.tables(seq,True);out=[]
 for i,n in enumerate(seq):
  v=codec.node(n,fmap,amap)
  if isinstance(n,Test):
   if not 0<=n.a<i or not 0<=n.b<i:raise ValueError("topology")
   v+=var(n.a)+var(n.b)
  out.append(v)
 return b"IPT1\2"+tb+var(len(seq))+b"".join(out)

def dag_signature(prob,seq):
 sig=[];deps=[]
 for i,n in enumerate(seq):
  if isinstance(n,Leaf):
   sig.append((n.row,)*prob.N);deps.append(1<<i)
  else:
   a,b=n.a,n.b
   if not 0<=a<i or not 0<=b<i:raise ValueError("topology")
   m=prob.fmask[n.f]
   sig.append(tuple((sig[b]if m>>c&1 else sig[a])[c]for c in range(prob.N)))
   deps.append((1<<i)|deps[a]|deps[b])
 return tuple(sig),tuple(deps)

def prune_dag(seq):
 if not seq:raise ValueError("empty")
 needed={len(seq)-1}
 for i in range(len(seq)-1,-1,-1):
  n=seq[i]
  if i in needed and isinstance(n,Test):needed.update((n.a,n.b))
 z=[];idx={}
 for i,n in enumerate(seq):
  if i not in needed:continue
  idx[i]=len(z);z.append(Test(n.f,idx[n.a],idx[n.b])if isinstance(n,Test)else n)
 return tuple(z)

def quotient_dag(prob,seq):
 """Merge duplicate complete TRAIN function signatures into earliest
 topological node. Rewire and eliminate unused nodes, preserving observed
 policy. General unseen semantics can change; use only as empirical search.
 """
 sig,_=dag_signature(prob,seq);seen={};m={};z=[]
 for i,n in enumerate(seq):
  a=sig[i]
  if a not in seen:
   seen[a]=len(z);z.append(Test(n.f,m[n.a],m[n.b])if isinstance(n,Test)else n)
  m[i]=seen[a]
 # Root may have been redirected to an earlier node; later nodes irrelevant.
 return prune_dag(tuple(z[:m[len(seq)-1]+1]))

def solve_dag(prob,cap,*,max_expanded=None,max_queued=None,relax_work=0,incumbent=None,feasible=None,unique=None):
 """Global ordered-DAG search under actual byte cap, all observed-empty
 branches allowed, exact full latent marginal. Every distinct signature can
 occur at most once in an optimal empirical DAG. Exponential general case.
 """
 if cap<0 or relax_work<0:raise ValueError("cap")
 if unique is None:unique=feasible is None
 codec=prob.codec;ledger=[relax_work];rawupper=prob.bound((-1,)*prob.N,ledger)
 inc=F(0);wire=None;tree=None;order=None
 if incumbent is not None:
  inc=incumbent["score"];wire=incumbent["wire"];tree=incumbent.get("tree")
  if wire is None:inc=F(0)
 Q=[];serial=0;omitted=F(0);omitted_any=False;generated=expanded=pruned=0
 raw_cache={}
 def raw(asn):
  if asn not in raw_cache:raw_cache[asn]=prob.bound(asn,[0])
  return raw_cache[asn]
 def enqueue(seq,sigs,deps,w):
  nonlocal serial,inc,wire,tree,order,generated,pruned,omitted,omitted_any
  generated+=1;cost=len(w)
  if cost>cap:pruned+=1;return
  u=rawupper/(2**(8*cost))
  if w is not None and wire is not None and u<=inc:pruned+=1;return
  if seq and deps[-1]==(1<<len(seq))-1 and (feasible is None or feasible(seq,w)):
   v=raw(sigs[-1])/(2**(8*cost))
   if wire is None or v>inc:inc=v;wire=w;tree=None;order=seq
  # If no additional distinct signatures or no 3-byte minimum new record
  # fit, a completion cannot improve beyond the just-tested root.
  if (unique and len(seq)>=prob.M**prob.N)or cost+3>cap:return
  if wire is not None and u<=inc:pruned+=1;return
  if max_queued is not None and len(Q)>=max_queued:omitted=max(omitted,u);omitted_any=True;return
  heappush(Q,(-u,serial,seq,sigs,deps));serial+=1
 # Empty program is not a physical model. Insert every legal constant root.
 for r in range(prob.M):
  seq=(Leaf(r),);enqueue(seq,((r,)*prob.N,),(1,),encode_ordered(codec,seq))
 while Q and (max_expanded is None or expanded<max_expanded):
  u,_,seq,sig,deps=heappop(Q);u=-u
  if wire is not None and u<=inc:pruned+=1;continue
  seen=set(sig);j=len(seq)
  def put(n,s,a):
   if unique and s in seen:return
   z=seq+(n,);enqueue(z,sig+(s,),deps+(a|(1<<j),),encode_ordered(codec,z))
  for r in range(prob.M):put(Leaf(r),(r,)*prob.N,0)
  for f,m in enumerate(prob.fmask):
   for a in range(j):
    for b in range(j):
     if unique and a==b:continue
     s=tuple((sig[b]if m>>c&1 else sig[a])[c]for c in range(prob.N))
     put(Test(f,a,b),s,deps[a]|deps[b])
  expanded+=1
 upper=max(inc,omitted,-Q[0][0]if Q else F(0))
 return dict(tree=tree,order=order,wire=wire,score=inc,upper=upper,
   complete=wire is not None and upper==inc or wire is None and not Q and not omitted_any,
   expanded=expanded,generated=generated,queued=len(Q),pruned=pruned,
   relax_work_used=relax_work-ledger[0],raw_relax=rawupper,work=dict(prob.work))

def solve_complete(prob,cap,*,baseline=None,tree_options=None,dag_options=None):
 """Exact across inline/dictionary trees and arbitrary ordered hash/DAG
 programs if both finite searches are complete; cutoff returns global gap.
 Budget options are explicit abstract work limits, not physical RAM or time.
 """
 a=prob.solve(cap,baseline=baseline,**(tree_options or {}))
 b=solve_dag(prob,cap,incumbent=a,**(dag_options or {}))
 u=max(a["upper"],b["upper"]);b["upper"]=u;b["complete"]=(b["wire"] is not None and b["score"]==u)or (b["wire"] is None and a["complete"] and b["complete"])
 return {"best":b,"tree":a}
