"""Exact sparse support changes around incumbent path graph. All-use
interactions via baseline subpath resolvent, globally shared bridge
preparation selected by exact maximum-weight closure (named arithmetic
work, not hardware time). General positive raw DAG fallback."""
from mutation_score import *
from collections import deque

class Flow:
 def __init__(self,n):self.G=[[]for _ in range(n)];self.log=Counter()
 def add(self,u,v,c):
  if c<0:raise ValueError("capacity")
  a=[v,c,len(self.G[v])];b=[u,0,len(self.G[u])];self.G[u].append(a);self.G[v].append(b)
 def solve(self,s,t):
  total=0
  while True:
   d=[-1]*len(self.G);d[s]=0;Q=deque([s])
   while Q:
    i=Q.popleft()
    for j,c,r in self.G[i]:
     self.log["flow_edge_visits"]+=1
     if c and d[j]<0:d[j]=d[i]+1;Q.append(j)
   if d[t]<0:return total,{i for i,v in enumerate(d)if v>=0}
   p=[0]*len(self.G)
   def dfs(i,f):
    if i==t:return f
    while p[i]<len(self.G[i]):
     a=self.G[i][p[i]];j,c,r=a;self.log["flow_edge_visits"]+=1
     if c and d[j]==d[i]+1:
      z=dfs(j,min(c,f))
      if z:a[1]-=z;self.G[j][r][1]+=z;return z
     p[i]+=1
    return 0
   INF=sum(a[1]for a in self.G[s])
   while INF:
    v=dfs(s,INF)
    if not v:break
    total+=v;INF-=v

@dataclass(frozen=True)
class Change:
 rows:tuple # sorted (u, sorted (v, signed delta))
 @property
 def flat(self):return tuple((u,v,c)for u,R in self.rows for v,c in R)
 @property
 def sources(self):return tuple(u for u,R in self.rows)

class Bank:
 def __init__(self,X,M,full,K,patch_cap=None):
  self.n=X.n;self.K=K;self.base=[];C=[defaultdict(F)for _ in range(K)];self.log=Counter()
  for u,E in enumerate(X.rows):
   A=defaultdict(F)
   for v,c,j,z in E:
    m=full if j<0 else M[j][z];old=bool(m&1)
    if old:A[v]+=c
    d=m^(full if old else 0)
    n=d.bit_count()
    if patch_cap is not None and self.log["changed_edge_candidate_pairs"]+n>patch_cap:raise Refuse("patch record cap")
    self.log["changed_edge_candidate_pairs"]+=n
    for i in bit_indices(d):C[i][u,v]+=(-c if old else c)
   self.base.append(dict(sorted((v,z)for v,z in A.items()if z)))
  self.base=tuple(self.base);self.E=sum(map(len,self.base));self.ix={};self.groups=[]
  for i,a in enumerate(C):
   D=defaultdict(list)
   for (u,v),x in sorted(a.items()):
    if x:D[u].append((v,x))
   q=Change(tuple((u,tuple(x))for u,x in D.items()))
   self.ix.setdefault(q,[]).append(i)
  self.groups=tuple(self.ix);self.log["distinct_delta_signatures"]=len(self.groups);self.log["actual_base_edges"]=self.E
  self.log["net_changed_endpoints"]=sum(len(q.flat)for q in self.groups)
  a=[F(0)]*(self.n+1);a[0]=F(1)
  for i,R in enumerate(self.base):
   for j,x in R.items():a[j]+=a[i]*x
  self.a=tuple(a);self.old=a[-1]
 def overlay_edges(self,q):
  n=self.E
  for u,v,x in q.flat:
   a=self.base[u].get(v,F(0));b=a+x
   if b<0:raise AssertionError("negative physical edge")
   n+=int(bool(b))-int(bool(a))
  return n
 def overlay_work(self,q):
  # Direct path mul/add plus one coefficient addition for each
  # overlapping base+delta endpoint in a changed row.
  return 2*self.overlay_edges(q)+sum(v in self.base[u]for u,v,c in q.flat)
 def overlay(self,q):
  if not q.rows:return self.old
  D={u:dict(R)for u,R in q.rows};a=[F(0)]*(self.n+1);a[0]=F(1)
  for u,R in enumerate(self.base):
   S=D.get(u)
   if S is None:
    for v,x in R.items():a[v]+=a[u]*x
   else:
    for v,x in R.items():
     y=x+S[v]if v in S else x
     if y<0:raise AssertionError("negative edge")
     if y:a[v]+=a[u]*y
    for v,y in S.items():
     if v not in R:
      if y<0:raise AssertionError
      if y:a[v]+=a[u]*y
  return a[-1]
 def need(self,q):
  U=q.sources;S=defaultdict(set);n=0
  for u,v,c in q.flat:
   A=tuple(x for x in U if x>=v)
   if A:S[v].update(A)
   n+=3+2*len(A) # r_u δ, final mul+add, later source mul+add
  return dict(S),n
 def plan(self,*,bridge_cell_cap=None):
  """Exact max closure on distinct delta signatures and shared required
  baseline bridge endpoints. Criterion = scalar multiplication/addition
  count of declared algorithms, not physical time or RAM. Planner
  construction/metadata overhead recorded separately."""
  benefit={};needs={};L=Counter()
  for i,q in enumerate(self.groups):
   if not q.rows:continue
   R,n=self.need(q);v=self.overlay_work(q)-n;L["planner_changed_source_tests"]+=len(q.flat)*len(q.sources)
   if v>0:benefit[i]=v;needs[i]=R
  if not benefit:return (),{},dict(positive_signatures=0,arithmetic_saved=0)
  levels=defaultdict(set)
  for R in needs.values():
   for q,V in R.items():levels[q].add(max(V))
  weights=[-2*self.E];prereq=[];sig={}
  for i,v in benefit.items():sig[i]=len(weights);weights.append(v);prereq.append((sig[i],0))
  IDs={}
  for q,V in sorted(levels.items()):
   # Cost of exact baseline forward from q through given maximum
   # target; includes only actual edges with source≥q,end≤target.
   F0=Counter()
   for i in range(q,self.n):
    for j in self.base[i]:F0[j]+=2;L["planner_baseline_edge_visits"]+=1
   z=0;u=q;old=0;prev=None
   for v in sorted(V):
    while u<v:u+=1;z+=F0[u]
    k=len(weights);weights.append(-(z-old));IDs[q,v]=k
    if prev is not None:prereq.append((k,prev))
    prev=k;old=z
  for i,R in needs.items():
   for q,V in R.items():prereq.append((sig[i],IDs[q,max(V)]))
  n=len(weights);F0=Flow(n+2);s=n;t=n+1;total=sum(max(0,x)for x in weights);INF=total+1
  for i,w in enumerate(weights):
   if w>0:F0.add(s,i,w)
   if w<0:F0.add(i,t,-w)
  for i,j in prereq:F0.add(i,j,INF)
  cut,reach=F0.solve(s,t);sel=tuple(i for i,v in sig.items()if v in reach);B=defaultdict(set)
  for i in sel:
   for q,V in needs[i].items():B[q].update(V)
  cells=sum(map(len,B.values()));L.update(F0.log);L.update(positive_signatures=len(benefit),closure_vertices=n,closure_arcs=len(prereq),selected_signatures=len(sel),bridge_cells=cells,arithmetic_saved=total-cut)
  if bridge_cell_cap is not None and cells>bridge_cell_cap:
   L["bridge_cap_refused"]=1;L["planned_arithmetic_saved"]=L["arithmetic_saved"];L["arithmetic_saved"]=0;return (),{},dict(L)
  return sel,dict(B),dict(L)
 def bridges(self,B):
  G={};L=Counter()
  for p,V in B.items():
   z=max(V);a=[F(0)]*(z-p+1);a[0]=F(1)
   for u in range(p,z):
    for v,c in self.base[u].items():
     if v<=z:a[v-p]+=a[u-p]*c;L["bridge_mul_add"]+=1
   for v in V:G[p,v]=a[v-p]
  b=[F(0)]*(self.n+1);b[-1]=F(1)
  for u in range(self.n-1,-1,-1):
   for v,c in self.base[u].items():b[u]+=c*b[v];L["backward_mul_add"]+=1
  return G,tuple(b),dict(L)
 def interact(self,q,G,b):
  U=q.sources;a={u:self.a[u]for u in U};z=self.old;L=Counter()
  for u,R in q.rows:
   if a[u]<0:raise AssertionError("actual row mass")
   for v,c in R:
    x=a[u]*c;z+=x*b[v];L["delta_edges"]+=1
    for k in U:
     if k>=v:a[k]+=x*G[v,k];L["interaction_pairs"]+=1
  if z<=0:raise AssertionError("positive fallback")
  return z,dict(L)
 def all(self,*,use_interaction=True,bridge_cell_cap=None):
  S,B,L=self.plan(bridge_cell_cap=bridge_cell_cap)if use_interaction else((),{},{});S=set(S);log=Counter(self.log);log.update(L);R=[None]*self.K
  G,b=(None,None)
  if S:G,b,L=self.bridges(B);log.update(L)
  for j,q in enumerate(self.groups):
   if j in S:v,L=self.interact(q,G,b);log.update(L)
   else:
    v=self.overlay(q)
    if q.rows:log["overlay_mul_add"]+=self.overlay_edges(q);log["overlay_coefficient_add"]+=sum(v in self.base[u]for u,v,c in q.flat)
   for i in self.ix[q]:R[i]=v
  return tuple(R),dict(log)

def delta_scores(W,M,B,*,patch_cap=None,bridge_cell_cap=None,use_interaction=True):
 R=[F(1)]*B.K;L=Counter()
 for X in W:
  D=Bank(X,M,B.full,B.K,patch_cap);q,log=D.all(use_interaction=use_interaction,bridge_cell_cap=bridge_cell_cap);R=[a*b for a,b in zip(R,q)];L.update(log)
 return tuple(R),dict(L)
