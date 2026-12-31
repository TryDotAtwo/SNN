"""Lossless deterministic prefix parser for any *supplied, learned* disjoint feature pairs.
No builtin punctuation. Uses the same pop-on-any-return transition as the raw SP2 source.
Nodes expose only observed intervals. Pass the original raw prefix to recover byte spellings.
"""
from dataclasses import dataclass
@dataclass(frozen=True)
class Node:
 start:int
 end:int
 kind:str # raw, unmatched, closed, mismatch, pending
 opener:int=-1
 closer:int=-1
 children:tuple=()
 well_nested:bool=True
def _atom(L,a,b,kind='raw',closer=-1):
 if a<b:L.append(Node(a,b,kind,-1,closer,(),kind=='raw'))
class Prefix:
 def __init__(self,pairs):
  ps=list(pairs);self.U=dict(ps);self.V=set(self.U.values())
  if len(set(x for q in ps for x in q))!=2*len(ps):raise ValueError('overlapping roles')
  self.t=0;self.root=[];self.stack=[];self.literal_start=0
 def _kids(self):return self.stack[-1][2] if self.stack else self.root
 def observe(self,c):
  if not 0<=c<256:raise ValueError('one byte')
  t=self.t;self.t+=1
  if c not in self.U and c not in self.V:return None
  _atom(self._kids(),self.literal_start,t);self.literal_start=self.t
  if c in self.U:self.stack.append((t,c,[]));return None
  if not self.stack:
   n=Node(t,t+1,'unmatched',-1,c,(),False);self.root.append(n);return n
  a,op,ch=self.stack.pop();matched=(self.U[op]==c)
  n=Node(a,t+1,'closed' if matched else 'mismatch',op,c,tuple(ch),matched and all(z.well_nested for z in ch));self._kids().append(n);return n
 def snapshot(self):
  """Immutable forest for observed prefix incl incomplete groups and the still-open literal. No observation of future bytes. Copies live child lists, so account for output cost."""
  if not self.stack:
   out=self.root.copy();_atom(out,self.literal_start,self.t);return tuple(out)
  suffix=None
  for depth,(a,op,ch) in enumerate(reversed(self.stack)):
   kids=ch.copy()
   if depth==0:_atom(kids,self.literal_start,self.t)
   else:kids.append(suffix)
   suffix=Node(a,self.t,'pending',op,-1,tuple(kids),False)
  return tuple(self.root)+(suffix,)
def parse(raw,pairs):
 p=Prefix(pairs)
 for c in raw:p.observe(c)
 return p.snapshot()
def recover(nodes,raw):
 """Iterative independent losslessness check; actual role bytes retained even on mismatch."""
 out=bytearray();q=list(reversed(nodes))
 while q:
  n=q.pop()
  if isinstance(n,int):out.append(n);continue
  if n.kind in ('raw','unmatched'):out.extend(raw[n.start:n.end]);continue
  out.append(n.opener)
  if n.closer>=0:q.append(n.closer)
  q.extend(reversed(n.children))
 return bytes(out)
