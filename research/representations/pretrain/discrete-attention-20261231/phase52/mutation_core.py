"""Actual shared native table mutation batches. Bitset partitions over
candidate IDs at every recurrent signal; only actual lookup indices
probe sparse patches. Shared raw-prefix trie preserves support births.
"""
from library_joint import *
from shared_replacement_finite import Partition,Encoding,bit_indices
from collections import Counter,defaultdict

class TableBank:
 def __init__(self,wire,edits):
  C,t,b,L,D,refs=unpack(wire);self.C=C;self.tickets=t;self.bits=b;self.laws=L;self.wire=wire
  if any(len(x.live())!=len(x.S.gates)for x in C):raise ValueError("deployed compact topology")
  self.tables={};self.uses={};self.type={};ids=[]
  for j,x in enumerate(C):
   G=[]
   for i,a in enumerate(x.S.gates):
    k=("D",*refs[j,i][0],refs[j,i][1])if (j,i)in refs else("I",j,i)
    v=tableval(x,i);ty=(x.S.q,a)
    if k in self.tables and self.tables[k]!=v:raise AssertionError("shared table")
    self.tables[k]=v;self.type[k]=ty;self.uses[k]=self.uses.get(k,0)+1;G.append(k)
   ids.append(tuple(G))
  self.ids=tuple(ids);self.edits=tuple(edits);self.K=len(self.edits)
  if not self.K or self.edits[0]:raise ValueError("candidate menu begins with unchanged incumbent")
  self.full=(1<<self.K)-1;self.patch=defaultdict(dict);self.changes=[];self.log=Counter()
  for c,E in enumerate(self.edits):
   P=defaultdict(dict)
   for (k,i),v in E.items():
    if k not in self.tables or not 0<=i<len(self.tables[k])or not isinstance(v,int)or not 0<=v<self.type[k][0]:raise ValueError("physical patch")
    if v==self.tables[k][i]:continue
    P[k][i]=v;D0=self.patch[k,i];D0[v]=D0.get(v,0)|(1<<c);self.log["actual_changed_cells"]+=1
   self.changes.append(dict(P))
  self.log["patch_cells"]=len(self.patch);self.log["physical_tables"]=len(self.tables);self.log["expanded_uses"]=sum(self.uses.values())
  self.freq=defaultdict(Counter)
  for k,v in self.tables.items():self.freq[self.type[k]][v]+=self.uses[k]
 def value(self,c,k,i):return self.changes[c].get(k,{}).get(i,self.tables[k][i])
 def changed_table(self,c,k):
  if k not in self.changes[c]:return self.tables[k]
  a=list(self.tables[k])
  for i,x in self.changes[c][k].items():a[i]=x
  return tuple(a)
 def expand(self,c):
  C=[]
  for j,x in enumerate(self.C):
   P=list(x.P)
   for i,k in enumerate(self.ids[j]):
    for f,v in zip(x.L.gate[i][1],self.changed_table(c,k)):P[f]=v
   C.append(Circuit(x.L,P))
  return tuple(C)
 def prices(self,mode="best"):
  """Fixed deployed topology, exact frequency-price delta per physical
  table identity. Same equality histogram price can share a computation.
  No per-candidate full program expansion or free reference mutation."""
  S=tuple(x.S for x in self.C);cache={};out=[];L=Counter()
  for c,E in enumerate(self.changes):
   # Recompute actual typed frequency counts only for changed tables;
   # copying group counters is charged to named preparation.
   M={k:Counter(v)for k,v in self.freq.items()};L["frequency_entries_copied"]+=sum(map(len,M.values()))
   for k in E:
    g=self.type[k];n=self.uses[k];v=self.tables[k];M[g][v]-=n
    if not M[g][v]:del M[g][v]
    M[g][self.changed_table(c,k)]+=n;L["table_cells_materialized"]+=len(v)
   Q=tuple(sorted((k,tuple(sorted(v.values())))for k,v in M.items()))
   if Q not in cache:cache[Q]=min_cost(S,self.tickets,self.bits,self.laws,dict(Q),mode=mode)[0]
   out.append(cache[Q])
  L["actual_price_classes"]=len(cache);return tuple(out),dict(L)

class Trie:
 """Actual column/observed-byte prefix constraints. Outer group by
 column allows one recurrent step across all sibling desired bytes."""
 def __init__(self):self.nodes=[{}];self.parent=[None];self.log=Counter()
 def insert(self,col,obs):
  if len(col)!=len(obs):raise ValueError("prefix")
  j=0
  for c,y in zip(col,obs):
   v=self.nodes[j].setdefault(bytes(c),{});self.log["inserted_columns"]+=1
   if y not in v:
    k=len(self.nodes);v[y]=k;self.nodes.append({});self.parent.append(j)
   j=v[y]
  return j
 def topology(self):return len(self.nodes)
@dataclass
class Traced:
 n:int
 edges:tuple
 tails:tuple
def trace_graphs(G):
 T=[];H=[];L=Counter()
 for X in G:
  trie=Trie();Y=[]
  for a in X:
   rows=[]
   for E in a.edges:
    r=[]
    for j,l,c,col,obs in E:r.append((j,l,c,trie.insert(col,obs)));L["raw_edges"]+=1
    rows.append(tuple(r))
   Y.append(Traced(a.n,tuple(rows),a.tails))
  T.append(trie);H.append(tuple(Y));L.update(trie.log);L["trie_nodes"]+=len(trie.nodes)
 return tuple(T),tuple(H),dict(L)

def const(v,m):return ((v,m),)if m else ()
def restrict(S,m):return tuple(tuple((v,n&m)for v,n in x if n&m)for x in S)
def mk(P):return tuple(sorted((v,m)for v,m in P.items()if m))

class BatchProvider:
 """All candidate states and wires use exact per-value masks. Cross-wire
 correlations represented by intersections of actual candidate IDs,
 not independent distributions."""
 def __init__(self,B,j,cache_cap=None):
  self.B=B;self.j=j;self.C=B.C[j];self.S=self.C.S;self.cache={};self.cap=cache_cap;self.log=Counter()
  x=self.C;P=x.P;L=x.L
  self.pins=tuple(tuple(P[i]for i in p)for p,t in L.gate);self.out=tuple(P[i]for i in L.pin)
 def initial(self,m):return (const(0,m),)*self.S.state
 def tuples(self,W,p,m):
  # Repeated pin has same value automatically; intersect unique signal
  # partitions in increasing actual cardinality, not Cartesian guesses.
  if not p:return (((),m),)
  V=tuple(sorted(set(p),key=lambda i:(len(W[i]),i)));J=tuple(V.index(i)for i in p)
  R=[((),m)]
  for k in V:
   Q=[]
   for a,s in R:
    for v,n in W[k]:
     self.log["mask_intersections"]+=1;z=s&n
     if z:Q.append((a+(v,),z))
   R=Q
  return tuple((tuple(a[j]for j in J),z)for a,z in R)
 def gate(self,W,gate,m):
  B=self.B;k=B.ids[self.j][gate];q=self.S.q;V=defaultdict(int)
  for a,z in self.tuples(W,self.pins[gate],m):
   i=index(a,q);old=B.tables[k][i];D=B.patch.get((k,i));self.log["actual_lookup_groups"]+=1
   if D:
    self.log["patch_cell_hits"]+=1
    for v,n in D.items():
     self.log["patch_mask_tests"]+=1;t=z&n
     if t:V[v]|=t;z^=t;self.log["changed_candidate_hits"]+=t.bit_count()
   else:self.log["unpatched_lookup_groups"]+=1
   if z:V[old]|=z
  return mk(V)
 def step(self,state,col,m):
  key=state,bytes(col),m
  if key in self.cache:self.log["step_cache_hits"]+=1;return self.cache[key]
  S=self.S;W=list(state)+[const(v,m)for x in col for v in self.C.enc(x)]+[const(v,m)for v in range(S.q)]
  for j in range(len(self.pins)):W.append(self.gate(W,j,m))
  out=defaultdict(int)
  for a,z in self.tuples(W,self.out[S.state:],m):out[self.C.dec(a)]|=z
  r=tuple(W[i]for i in self.out[:S.state]),dict(out);self.log["actual_batch_steps"]+=1
  if self.cap is None or len(self.cache)<self.cap:self.cache[key]=r
  self.log["peak_cache_entries"]=max(self.log["peak_cache_entries"],len(self.cache));self.log["largest_signal_classes"]=max(self.log["largest_signal_classes"],max(map(len,W),default=0))
  return r
 def masks(self,T):
  K=self.B.K;full=self.B.full;M=[0]*len(T.nodes);M[0]=full;stack=[(0,self.initial(full),full)]
  while stack:
   j,s,m=stack.pop()
   for c,Y in T.nodes[j].items():
    a,o=self.step(s,c,m)
    for y,k in Y.items():
     n=o.get(y,0)&m
     if n:M[k]=n;stack.append((k,restrict(a,n),n))
  self.log["nonzero_trie_nodes"]=sum(bool(x)for x in M);self.log["incumbent_zero_birth_nodes"]=sum(bool(x)and not(x&1)for x in M)
  return tuple(M)

def scalar_masks(C,T):
 """Strengthened scalar reference over SAME trie with exact state/column
 cache and candidate-specific mismatch prune."""
 M=[False]*len(T.nodes);M[0]=True;S=[(0,(0,)*C.S.state)];cache={};L=Counter()
 while S:
  j,s=S.pop()
  for c,Y in T.nodes[j].items():
   k=s,c
   if k not in cache:cache[k]=C.step(s,c);L["steps"]+=1
   else:L["hits"]+=1
   a,y=cache[k]
   if y in Y:
    i=Y[y];M[i]=True;S.append((i,a))
 return tuple(M),dict(L)

class ScalarProvider:
 """Matched strong scalar execution over same fixed topology and shared
 candidate table objects, no full P-copy per provider/gate."""
 def __init__(self,B,j,tables):
  self.C=B.C[j];self.S=self.C.S;x=self.C;self.pins=tuple(tuple(x.P[i]for i in p)for p,t in x.L.gate);self.out=tuple(x.P[i]for i in x.L.pin);self.tables=tuple(tables[k]for k in B.ids[j])
 def step(self,s,c):
  S=self.S;W=list(s)+[v for a in c for v in self.C.enc(a)]+list(range(S.q))
  for p,t in zip(self.pins,self.tables):W.append(t[index((W[i]for i in p),S.q)])
  z=tuple(W[i]for i in self.out);return z[:S.state],self.C.dec(z[S.state:])
