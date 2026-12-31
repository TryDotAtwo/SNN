"""Exact scoring backends for one actual candidate-ID axis. Reuses
previous finite Partition semiring; strongest common scalar/ADD all
use comparisons share raw trie and coefficient prep.
"""
from mutation_core import *
from time import perf_counter

@dataclass(frozen=True)
class Weighted:
 n:int
 rows:tuple # (end,coefficient,provider,node); provider−1 fixed edge

def weighted_graph(H,B):
 D=1<<B.bits;g0=F(D-sum(B.tickets),D);w=tuple(F(t,D)for t in B.tickets);Y=[];L=Counter()
 for j in range(len(H[0])):
  n=H[0][j].n;R=[]
  for i in range(n):
   E=[(i+1,g0,-1,0)];tail=F(0)
   for k,(X,c,p)in enumerate(zip(H,w,B.laws)):
    a=X[j];tail+=c*p.surv(a.tails[i]+1)
    for e,l,z,v in a.edges[i]:E.append((e,c*p.mass(l)*z,k,v))
   if i+1==n:E[0]=(n,g0+tail,-1,0)
   elif tail:E.append((n,tail,-1,0))
   R.append(tuple(E));L["weighted_edges"]+=len(E)
  Y.append(Weighted(n,tuple(R)))
 return tuple(Y),dict(L)

def coalesced(W,M,full,zero):
 L=Counter();G=[]
 for X in W:
  rows=[]
  for E in X.rows:
   C=defaultdict(F)
   for e,c,j,v in E:
    m=full if j<0 else M[j][v]
    if m!=zero:C[e,m]+=c
    L["pre_coalesced"]+=1
   a=tuple((e,m,c)for (e,m),c in sorted(C.items())if c);rows.append(a);L["coalesced"]+=len(a)
  G.append(tuple(rows))
 return tuple(G),dict(L)

def partition_scores(W,M,B):
 """Existing exact candidate semiring on new native support masks.
 Raw graph edges coalesced ONLY identical actual candidate support."""
 G,L=coalesced(W,M,B.full,0);P=Partition(range(B.K));cache={};V=[];z=P.one
 def layer(m,c):
  key=m,c
  if key not in cache:
   f=B.full^m
   cache[key]=Encoding(tuple(x for x in ((F(0),f),(c,m))if x[1]))
  return cache[key]
 for X,R in zip(W,G):
  q=[P.zero]*(X.n+1);q[0]=P.one
  for i,E in enumerate(R):
   for j,m,c in E:q[j]=P.add(q[j],P.mul(q[i],layer(m,c)))
  V.append(q[-1]);z=P.mul(z,q[-1])
 L.update(dict(P.log),coefficient_classes=len(cache))
 return P.decode(z),dict(L)
def scalar_score(W,M):
 G,L=coalesced(W,M,True,False);z=F(1)
 for X,R in zip(W,G):
  v=[F(0)]*(X.n+1);v[0]=F(1)
  for i,E in enumerate(R):
   for j,m,c in E:v[j]+=v[i]*c;L["value_updates"]=L.get("value_updates",0)+1
  z*=v[-1]
 return z,L

class MenuSymbolic(Symbolic):
 """Strong prior ADD comparator on same finite candidate menu, NOT
 exponential independent-field Cartesian product. One DD variable over
 actual candidate IDs; physical table fields evaluated on demand."""
 def __init__(self,B,j,D):
  self.B=B;self.j=j;self.C=B.C[j];self.L=self.C.L;self.S=self.C.S;self.P=self.C.P;self.D=D;self.cache={};self.steps={};self.matches={};self.log=Counter();self.fields={}
  for i,k in enumerate(B.ids[j]):
   for x,f in enumerate(self.L.gate[i][1]):self.fields[f]=(k,x)
 def par(self,i):
  if i not in self.cache:
   d=self.L.dom[i];v=self.P[i]
   if i not in self.fields or self.fields[i]not in self.B.patch:self.cache[i]=self.const(d,v)
   else:
    k,x=self.fields[i];D=self.D;rows=tuple(self.B.value(j,k,x)for j in range(self.B.K))
    self.cache[i]=tuple(D.var(0,tuple(D.one if a==y else D.zero for a in rows))for y in range(d));self.log["menu_cells_built"]+=1;self.log["menu_values_built"]+=self.B.K
  return self.cache[i]
 def masks(self,T):
  D=self.D;M=[D.zero]*len(T.nodes);M[0]=D.one;Q=[(0,self.initial(),D.one)]
  while Q:
   j,s,p=Q.pop()
   for c,Y in T.nodes[j].items():
    a,o=self.step(s,c)
    for y,k in Y.items():
     i=self.S.symbols.find(bytes([y]))
     if i<0:continue
     m=D.mul(p,o[i])
     if m!=D.zero:M[k]=m;Q.append((k,tuple(tuple(D.mul(x,m)for x in f)for f in a),m))
  return tuple(M)

def dd_scores(W,T,B,node_cap=None):
 start=perf_counter();D=DD((B.K,),node_cap);V=[MenuSymbolic(B,j,D)for j in range(len(T))];M=[x.masks(t)for x,t in zip(V,T)];msec=perf_counter()-start
 start=perf_counter();G,L=coalesced(W,M,D.one,D.zero);z=D.one
 for X,R in zip(W,G):
  v=[D.zero]*(X.n+1);v[0]=D.one
  for i,E in enumerate(R):
   for j,m,c in E:v[j]=D.op("+",v[j],D.scale(D.mul(v[i],m),c))
  z=D.mul(z,v[-1])
 ans=tuple(D.evaluate(z,(j,))for j in range(B.K));ssec=perf_counter()-start;L.update(dd_nodes=len(D.nodes),dd_apply=D.log["apply"],mask_seconds=msec,score_seconds=ssec)
 Q=Counter()
 for x in V:Q.update(x.log)
 L.update(Q)
 # Exact column support from the DD, not asserted by likelihood equality.
 start=perf_counter();masks=tuple(tuple(sum(1<<j for j in range(B.K)if D.evaluate(x,(j,)))for x in m)for m in M);L["verification_seconds"]=perf_counter()-start
 return ans,masks,L

def scalar_all(W,T,B):
 z=[];C=Counter();MASK=[list(0 for _ in x.nodes)for x in T];mc=sc=vc=0.
 for i in range(B.K):
  start=perf_counter();values={k:B.changed_table(i,k)for k in B.tables};X=tuple(ScalarProvider(B,j,values)for j in range(len(T)));M=[]
  for j,(x,t)in enumerate(zip(X,T)):
   m,L=scalar_masks(x,t);M.append(m);C.update(L);C["gate_lookups"]+=L.get("steps",0)*len(x.pins)
  mc+=perf_counter()-start;start=perf_counter()
  s,L=scalar_score(W,M);z.append(s);C.update(L);sc+=perf_counter()-start;start=perf_counter()
  for j,m in enumerate(M):
   for k,v in enumerate(m):
    if v:MASK[j][k]|=1<<i
  vc+=perf_counter()-start
 L=dict(C);L.update(mask_seconds=mc,score_seconds=sc,verification_seconds=vc)
 return tuple(z),tuple(tuple(x)for x in MASK),L

def priced(values,bytes_):
 """Compare actual full code, tie smallest candidate ID. Off is a
 separate optional existing model baseline if declared by caller."""
 if len(values)!=len(bytes_):raise ValueError("price")
 S=[x/(1<<(8*n))for x,n in zip(values,bytes_)];j=max(range(len(S)),key=lambda i:(S[i],-i));return j,S[j]
