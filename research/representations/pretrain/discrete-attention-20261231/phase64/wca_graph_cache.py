"""Model-independent quotient of same-length shortest-path word laws.
No corpus/parser; integer-token graph triples with arbitrary hashable vertices.
Each root returns one canonical positive expression node. Complete compiled
chart includes every binary bracketing and every (multiplicity-counted)
shortest path. No word expansion, no chosen parse, no target observations.
"""
from collections import Counter,defaultdict,deque
from functools import reduce
from math import gcd,comb
from fractions import Fraction as F
from time import perf_counter
from typing import NamedTuple
import numpy as np
from native_grouped_composition import ND,ET,NIL32,NIL64,NativeRefusal
from binary_composition_learning import layer_dag,reduced,normalize

class Budget:
 def __init__(self,deadline=None,node_cap=None,pair_cap=None,term_cap=None):
  self.deadline=deadline;self.node_cap=node_cap;self.pair_cap=pair_cap;self.term_cap=term_cap
 def check(self,*,nodes=0,pairs=0,terms=0):
  if self.deadline is not None and perf_counter()>=self.deadline:raise NativeRefusal('graph cache deadline')
  if self.node_cap is not None and nodes>self.node_cap:raise NativeRefusal('graph cache node cap')
  if self.pair_cap is not None and pairs>self.pair_cap:raise NativeRefusal('graph cache endpoint-pair cap')
  if self.term_cap is not None and terms>self.term_cap:raise NativeRefusal('graph cache expression-term cap')

class Query(NamedTuple):
 edges:tuple
 source:object
 target:object

class SuffixQuotient:
 """Weighted right-language ray via recursive positive integer gauges.
 Actual source path measure = returned external scalar × primitive
 automaton path measure. Equality of signatures sufficient, NOT full
 weighted-language equivalence for general nondeterministic quotients.
 """
 def __init__(self,C,budget):
  if type(C)!=int or not 1<=C<NIL32:raise ValueError('class ABI')
  self.C=C;self.budget=budget
  self.key=[(0,())];self.index={self.key[0]:0};self.depth=[0];self.edges=[()];self.path_mass=[1]
  self.orig_nodes=0;self.orig_edges=0;self.queries=0;self.orig_paths=0;self._graph_cache={}
  self.quot_edges=0
 def label(self,a):
  if type(a)!=int:raise ValueError('relation integer ID')
  return a if 0<=a<self.C else self.C
 def intern(self,depth,T):
  g=reduce(gcd,T.values());E=tuple((a,j,m//g)for (a,j),m in sorted(T.items()))
  k=(depth,E);idx=self.index.get(k)
  if idx is None:
   idx=len(self.key);self.budget.check(nodes=idx+1,terms=self.quot_edges+len(E))
   self.index[k]=idx;self.key.append(k);self.depth.append(depth);self.edges.append(E)
   self.path_mass.append(sum(m*self.path_mass[j]for a,j,m in E));self.quot_edges+=len(E)
  return idx,g
 def add(self,query):
  edges,s,t=query
  # Exact cache of repeated input-derived graph/query, not raw output.
  # Canonical multiset includes multiplicity, no vertex sorting needed.
  E=tuple((u,v,self.label(a))for u,v,a in edges);key=(frozenset(Counter(E).items()),s,t)
  self.queries+=1
  if key in self._graph_cache:
   j,g=self._graph_cache[key];self.orig_paths+=0 if j is None else g*self.path_mass[j]
   return j,g
  self.budget.check(nodes=len(self.key),terms=self.quot_edges)
  L,E,V=layer_dag(E,s,t)
  if not L:
   self._graph_cache[key]=(None,0);return None,0
  self.orig_nodes+=sum(map(len,V.values()));self.orig_edges+=len(E)
  G=defaultdict(Counter)
  for u,v,a in E:G[u][a,v]+=1
  done={t:(0,1)}
  for i in range(L-1,-1,-1):
   for u in V[i]:
    self.budget.check(nodes=len(self.key),terms=self.quot_edges);T=Counter()
    for (a,v),m in G[u].items():
     j,g=done[v]
     if self.depth[j]!=L-i-1:raise ValueError('shortest layer mismatch')
     T[a,j]+=m*g
    if not T:raise ValueError('empty nonterminal shortest-path state')
    done[u]=self.intern(L-i,T)
  j,g=done[s];self.orig_paths+=g*self.path_mass[j];self._graph_cache[key]=(j,g);return j,g

class GraphExpressions:
 """Hash-cons positive noncommutative polynomial expressions. A node's
 degree (leaf count) is homogeneous; external integer gauges propagated
 through every parent coefficient but omitted only at final root.
 """
 def __init__(self,Q,budget):
  self.Q=Q;self.C=Q.C;self.budget=budget;self.keys=[];self.index={};self.degree=[];self.count=[]
  self.pair={};self.terms_count=0;self.original_split_terms=0
  # Descendant sets indexed by absolute remaining depth (decreases).
  # Topological quotient IDs are strictly increasing with dependency.
  self.desc=[]
  self.desc_pairs=0
  for u,E in enumerate(Q.edges):
   D={Q.depth[u]:{u}}
   for a,v,m in E:
    if v>=u:raise ValueError('cyclic quotient')
    for z,S in self.desc[v].items():D.setdefault(z,set()).update(S)
   self.desc.append(D);self.desc_pairs+=sum(map(len,D.values()))-1
   budget.check(nodes=len(Q.edges),pairs=self.desc_pairs,terms=Q.quot_edges)
  # For each positive length, enumerate reachable endpoints. Generate
  # intersections of actual midpoint sets, not all possible path words.
  bylen=defaultdict(list)
  for u,D in enumerate(self.desc):
   for d,S in D.items():
    k=Q.depth[u]-d
    if k:bylen[k].append((u,d,S))
  for k in sorted(bylen):
   for u,d,S in bylen[k]:
    if k==1:
     T=defaultdict(Counter)
     for a,v,m in Q.edges[u]:T[v][a,NIL32]+=m
     for v in sorted(S):self.pair[u,v]=self.intern(0,T[v],1)
    else:
     for v in sorted(S):
      T=Counter()
      for h in range(1,k):
       mid=Q.depth[u]-h
       for w in self.desc[u].get(mid,()):
        if v not in self.desc[w].get(d,()):continue
        a,s=self.pair[u,w];b,t=self.pair[w,v];T[a,b]+=s*t;self.original_split_terms+=1
        budget.check(nodes=len(self.keys),pairs=len(self.pair)+1,terms=max(self.terms_count+len(T),self.original_split_terms))
      if not T:raise ValueError('reachable endpoint without split')
      self.pair[u,v]=self.intern(1,T,k)
  if len(self.pair)!=self.desc_pairs:raise ValueError('endpoint closure')
 def intern(self,kind,T,degree):
  g=reduce(gcd,T.values());T=tuple((a,b,m//g)for (a,b),m in sorted(T.items()))
  k=(kind,T);idx=self.index.get(k)
  if idx is None:
   idx=len(self.keys);self.budget.check(nodes=idx+1,pairs=len(self.pair)+1,terms=self.terms_count+len(T))
   self.index[k]=idx;self.keys.append(k);self.terms_count+=len(T);self.degree.append(degree)
   n=sum(m if kind==0 else m*self.count[a]*self.count[b]for a,b,m in T);self.count.append(n)
  elif self.degree[idx]!=degree:raise ValueError('heterogeneous expression')
  return idx,g
 def root(self,j):
  if j is None:return None
  return self.pair[j,0][0]
 def arrays(self):
  A=[];E=[]
  for k,T in self.keys:
   if any(m>NIL64 for a,b,m in T):raise NativeRefusal('graph expression multiplicity width; arbitrary Python integer fallback')
   A.append((len(E),len(T),k,0));E.extend(T)
  if len(A)>=NIL32:raise NativeRefusal('graph expression index width')
  return np.array(A,dtype=ND),np.array(E,dtype=ET)
 def python_values(self,base,rows,deadline=None):
  """Exact arbitrary-integer positive interpreter, common leaf+row gauge
  supplied by packet(). All-use changes not approximated. No word paths."""
  d=sum(base);values=[]
  for kind,T in self.keys:
   if deadline is not None and perf_counter()>=deadline:raise NativeRefusal('exact Python expression deadline')
   z=[0]*self.C
   if kind==0:
    for a,b,m in T:
     if a==self.C:
      for j,q in enumerate(base):z[j]+=m*q
     else:z[a]+=m*d
   else:
    for a,b,m in T:
     A,B=values[a],values[b]
     for x,p in enumerate(A):
      if p:
       for y,q in enumerate(B):
        if q:
         v=p*q*m
         for k,t in enumerate(rows[x,y]):z[k]+=v*t
   if not sum(z):raise ValueError('zero weighted operation result')
   values.append(tuple(z))
  return values

class GraphCache:
 def __init__(self,queries,C,*,budget=None):
  t=perf_counter();B=budget or Budget();self.Q=Q=SuffixQuotient(C,B);roots=[]
  for q in queries:roots.append(Q.add(q))
  self.E=E=GraphExpressions(Q,B);self.C=C
  self.quot_roots=tuple(j for j,g in roots);self.roots=tuple(E.root(j)for j,g in roots)
  # Verify exact original count/gauge against homogeneous Catalan count.
  for j,g in roots:
   if j is not None:
    k=Q.depth[j];e,v=E.pair[j,0]
    if E.count[e]*v!=Q.path_mass[j]*(comb(2*k-2,k-1)//k):raise ValueError('path/tree count replay')
  self.nodes,self.terms=E.arrays()
  self.stats=dict(queries=len(roots),graph_preps=len(Q._graph_cache),original_shortest_nodes=Q.orig_nodes,
   original_shortest_edges=Q.orig_edges,original_paths=Q.orig_paths,quotient_nodes=len(Q.key),quotient_edges=Q.quot_edges,
   distinct_quotient_roots=len({j for j in self.quot_roots if j is not None}),distinct_expression_roots=len({j for j in self.roots if j is not None}),
   endpoint_pairs=len(E.pair),split_terms=E.original_split_terms,nodes=len(E.keys),terms=E.terms_count,
   arrays_bytes=self.nodes.nbytes+self.terms.nbytes,seconds=perf_counter()-t)

def packet(W,k,lo,hi):
 """Decode actual portable WCA1 (or BCA2 rowless/unweighted wrapped).
 Common integer kernel, exact sparse weighted law overrides. No probability
 parameter change. Envelope declared by caller's finite candidate menu."""
 from weighted_composition_chart import Weighted
 W=Weighted.read(W.wire());M=W.model;C=len(M.symbols);B=tuple(reduced(M.base));d=sum(B)
 if not(0<=k and lo<=0<=hi)or any(z[1]>k for z in M.rows.values())or any(not lo<=e<=hi for e in W.exponents.values()):
  raise NativeRefusal('kernel candidate outside declared fixed envelope')
 G=1<<k;Q=d*G;default=tuple(b*G*(1<<(-lo))for b in B);rows={}
 for a,b in set(M.rows)|set(W.exponents):
  s=1<<(W.exponents.get((a,b),0)-lo)
  z=tuple(F(q)*Q*s for q in M.law(a,b))
  if any(v.denominator!=1 or v<=0 for v in z):raise ValueError('weighted integer ABI')
  z=tuple(map(int,z))
  if z!=default:rows[a,b]=z
 return W,B,default,rows,Q*(1<<(hi-lo))
def reference_values(cache,W,k,lo,hi,deadline=None):
 _,B,default,rows,U=packet(W,k,lo,hi)
 allrows={(x,y):rows.get((x,y),default)for x in range(cache.C)for y in range(cache.C)}
 return cache.E.python_values(B,allrows,deadline)
def reference_laws(cache,W,k,lo,hi,deadline=None):
 v=reference_values(cache,W,k,lo,hi,deadline);return tuple(W.model.base if j is None else normalize(v[j])for j in cache.roots)

