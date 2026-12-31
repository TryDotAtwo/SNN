"""Exact singleton/ambiguous semantics of arbitrary macro templates on a parse DAG.

The path chooses each child (one edge of each hole layer). The output template
can reorder, repeat, omit children, and intersperse literals. We check all
paths without enumerating them. State (pattern cursor,input cursor) DAG is
a generic graph; arcs have labels None or (hole_id, child_word).
"""
from collections import defaultdict
from dataclasses import dataclass

@dataclass(frozen=True)
class Arc:
 u:int
 v:int
 hole:int|None
 word:tuple=()

def closure(n,E,s,t):
 # explicit topological order by node id as contract
 F=[[]for _ in range(n)];B=[[]for _ in range(n)]
 for e in E:
  if not 0<=e.u<e.v<n:raise ValueError('not a topological order')
  F[e.u].append(e);B[e.v].append(e)
 a={s};b={t};prev={}
 for i in range(s,n):
  if i in a:
   for e in F[i]:
    if e.v not in a:prev[e.v]=e
    a.add(e.v)
 for i in range(t,-1,-1):
  if i in b:b.update(e.u for e in B[i])
 if t not in a:return None
 J=tuple(e for e in E if e.u in a and e.v in b)
 f=[[]for _ in range(n)];r=[[]for _ in range(n)]
 for e in J:f[e.u].append(e);r[e.v].append(e)
 p=[];i=t
 while i!=s:e=prev[i];p.append(e);i=e.u
 return f,r,tuple(reversed(p))

def emit(template,path):
 c={e.hole:e.word for e in path if e.hole is not None}
 return tuple(t for k,v in template for t in ((v,) if not k else c[v]))

def consensus(n,E,s,t,template,holes):
 """Every s-t path must use each hole exactly once (ordered layer contract).
 Return ('empty'|'singleton'|'ambiguous', representative or None, stats).
 Exact output-sensitive algorithm; no enumeration of complete parse paths.
 """
 A=closure(n,E,s,t)
 if A is None:return 'empty',None,dict()
 F,R,p=A
 # Validate the layer invariant without enumerating paths.
 h=[None]*n;h[s]=0
 for i in range(s,t+1):
  if h[i] is None:continue
  for e in F[i]:
   j=h[i]
   if e.hole is not None:
    if e.hole!=j:raise ValueError('hole ordering')
    j+=1
   if h[e.v] not in (None,j):raise ValueError('inconsistent layer')
   h[e.v]=j
 if h[t]!=holes:raise ValueError('missing hole')
 if any(k not in (0,1) or k and not 0<=v<holes for k,v in template):raise ValueError('template')
 Y=emit(template,p);L=len(Y);C=[0]*holes;literal=0
 for k,v in template:
  if k:C[v]+=1
  else:literal+=1
 def w(e,c):return 0 if e.hole is None else c[e.hole]*len(e.word)
 lo=[None]*n;hi=[None]*n;lo[s]=hi[s]=0
 for i in range(s,t+1):
  if lo[i] is None:continue
  for e in F[i]:
   z=w(e,C);a=lo[i]+z;b=hi[i]+z
   lo[e.v]=a if lo[e.v] is None else min(lo[e.v],a)
   hi[e.v]=b if hi[e.v] is None else max(hi[e.v],b)
 if lo[t]+literal!=L or hi[t]+literal!=L:return 'ambiguous',None,dict(reason='length')
 # At each output atom, possible nonliteral prefix lengths are path sums
 # of the counts of earlier references. Pair sets through a fixed edge.
 C=[0]*holes;literal=0;positions=0;rounds=0
 def bitsets(C):
  a=[0]*n;b=[0]*n;a[s]=b[t]=1
  for i in range(s,t+1):
   for e in F[i]:a[e.v]|=a[i]<<w(e,C)
  for i in range(t,s-1,-1):
   for e in R[i]:b[e.u]|=b[i]<<w(e,C)
  return a,b
 def bits(x):
  while x:
   b=x&-x;yield b.bit_length()-1;x^=b
 def sumset(x,y):
  if x.bit_count()>y.bit_count():x,y=y,x
  z=0
  for i in bits(x):z|=y<<i
  return z
 for k,v in template:
  a,b=bitsets(C);rounds+=1
  if not k:
   for i in bits(a[t]):
    positions+=1
    if Y[literal+i]!=v:return 'ambiguous',None,dict(reason='literal',positions=positions)
   literal+=1
  else:
   for i in range(s,t+1):
    for e in F[i]:
     if e.hole!=v or not e.word:continue
     q=sumset(a[i],b[e.v])<<w(e,C)
     for j in bits(q):
      positions+=1
      o=literal+j
      if Y[o:o+len(e.word)]!=e.word:return 'ambiguous',None,dict(reason='child',positions=positions)
   C[v]+=1
 return 'singleton',Y,dict(positions=positions,rounds=rounds,length=L)
