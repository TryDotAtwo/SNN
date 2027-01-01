"""Observed finite causal context partition, no fixed depth.

Build a compressed trie of reversed prefixes before actual invocation
positions, with document-start terminal. Only source-support splits
are materialized; unary paths share the same training partition and
the shortest literal witness is retained (other future semantics not
excluded). Arbitrary data-dependent support and actual resource cap.
No observed target byte participates in context construction.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from predictive_state_operations import Refused

@dataclass
class Node:
 parent:int
 entry:int
 common:int
 rep:int
 count:int
 incoming:int
 terminal:bool=False
 children:tuple=()
@dataclass(frozen=True)
class Tree:
 nodes:tuple
 leaves:tuple
 scope:str='actual finite observed suffix partitions; same-support longer literals and unobserved histories remain unresolved'
 def witness(self,j,raw,positions):
  n=self.nodes[j];t=int(positions[n.rep]);return raw[t-n.entry:t]
 def stats(self):
  A=self.nodes;leaves=[x for x in A if not x.children];multi=[x for x in leaves if x.count>1]
  return dict(nodes=len(A),leaves=len(leaves),branch_nodes=len(A)-len(leaves),multi_occurrence_leaves=len(multi),equivalent_full_prefix_occurrences=sum(x.count for x in multi),max_minimum_literal_depth=max(x.entry for x in A),max_common_depth=max(x.common for x in A),terminal_leaves=sum(x.terminal for x in leaves),max_branch_children=max(map(lambda n:len(n.children),A)),observed_occurrences=len(self.leaves),scope=self.scope)

def build(raw,positions,starts,W,record_cap):
 if type(raw)is not bytes or len(positions)!=len(starts)or not positions or any(not 0<=a<=p<=len(raw)for a,p in zip(starts,positions)):raise ValueError('actual causal source positions')
 N=len(positions)
 if N>record_cap:raise Refused('actual suffix source occurrence capacity')
 nodes=[Node(-1,0,0,0,N,-1)];L=[-1]*N;stack=[(0,tuple(range(N)))];pending=N
 while stack:
  i,J=stack.pop();pending-=len(J);node=nodes[i];depth=node.entry
  if len(J)==1 or node.terminal:
   for j in J:L[j]=i
   continue
  while True:
   D=defaultdict(list)
   for j in J:
    p=int(positions[j])-depth
    if p<int(starts[j]):raise AssertionError('actual causal suffix bound')
    x=256 if p==starts[j]else raw[p-1];D[x].append(j)
   W.charge(len(J),pending+3*len(J)+len(nodes)+N,'actual causal suffix partition')
   if pending+3*len(J)+len(nodes)+N>record_cap:raise Refused('actual suffix partition cap')
   node.common=depth
   if len(D)>1:break
   x=next(iter(D))
   if x==256:
    node.terminal=True
    for j in J:L[j]=i
    D=None;break
   depth+=1
  if D is None:continue
  C=[]
  for x,K in sorted(D.items()):
   child=len(nodes);d=depth+(x!=256);nodes.append(Node(i,d,d,K[0],len(K),x,x==256));C.append(child);stack.append((child,tuple(K)));pending+=len(K)
  node.children=tuple(C)
 if any(i<0 for i in L)or sum(x.count for x in nodes if not x.children)!=N:raise AssertionError('actual complete context partition')
 return Tree(tuple(nodes),tuple(L))
