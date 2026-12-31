"""Semantics-preserving deployment compiler for frozen raw-field programs.
The full grammar search may need many observation tables; deployment knows which
read instructions exist. Compile exactly their writer supports, no corpus
constants. Unbounded document growth remains possible (especially modal cells).
"""
from collections import defaultdict,deque
from pretrain_record_objects_base import layer
from pretrain_record_objects_deploy import Model as Reference
class Cell:
 __slots__=('last','tick','mode','C','T')
 def __init__(self,mode,age):
  self.last=None;self.mode=None;self.tick=0;self.C={} if mode else None;self.T={} if mode and age else None
 def write(self,v,t):
  self.last=v;self.tick=t;C=self.C
  if C is not None:
   n=C.get(v,0)+1;C[v]=n
   if self.mode is None or n>C[self.mode] or (n==C[self.mode] and v<self.mode):self.mode=v
   if self.T is not None:self.T[v]=t
 def read(self,mode):
  return (self.mode,self.T[self.mode] if self.T is not None else None) if mode else (self.last,self.tick)
class Writers:
 def __init__(self,bg,head,ablate_key=False,age=False):
  self.bg=bg;self.age=age;self.serial=0;self.s={};self.k={};self.updates=0;self.ncells=0
  needs={};depth=0
  for p,_ in head.values():
   o,*z=p
   if o==0:depth=max(depth,1+z[0])
   if o in (1,2):needs[z[0],None,z[1]]=needs.get((z[0],None,z[1]),False) or o==2
   if o in (3,4):
    tag,i,j,a=z;needs[tag,i,j]=needs.get((tag,i,j),False) or o==4
    if ablate_key:needs[tag,None,j]=needs.get((tag,None,j),False) or o==4
  self.tail=[];self.depth=depth;self.nfields=0;self.writers=defaultdict(list)
  for (tag,i,j),md in needs.items():self.writers[tag].append((i,j,md))
 def field(self,x):
  if self.depth:
   if len(self.tail)<self.depth:self.tail.append(x)
   else:self.tail[self.nfields%self.depth]=x
  self.nfields+=1
 def record(self,row):
  if not row:return
  self.serial+=1;L=len(row)
  for tag in (0,self.bg.typ(row[0])):
   for i,j,md in self.writers.get(tag,()):
    if j>=L or (i is not None and i>=L):continue
    if i is None:tab=self.s;key=tag,j
    else:tab=self.k;key=tag,i,j,row[i]
    c=tab.get(key)
    if c is None:c=tab[key]=Cell(md,self.age);self.ncells+=1
    c.write(row[j],self.serial);self.updates+=1
 def read(self,p,prefix,control=False):
  if p is None:return None,None
  o,*z=p
  if o==0:return (self.tail[(self.nfields-1-z[0])%self.depth],None) if len(self.tail)>z[0] else (None,None)
  if o==5:return (prefix[z[0]],None) if z[0]<len(prefix) else (None,None)
  if o in (1,2):c=self.s.get((z[0],z[1]))
  else:
   tag,i,j,a=z
   if a>=len(prefix):return None,None
   c=self.k.get((tag,i,j,prefix[a]))
   if c is not None and control:c=self.s.get((tag,j))
  return c.read(o in (2,4)) if c is not None else (None,None)
class Node:
 __slots__=('child','mass','ends')
 def __init__(self):self.child={};self.mass=0;self.ends=0
class Trie:
 __slots__=('root','unique')
 def __init__(self):self.root=Node();self.unique=0
 def end(self,node,l):return layer(l,self.root.mass,self.unique,node.ends if node else 0)
 def add(self,v):
  n=self.root;n.mass+=1
  for x in v:
   c=n.child.get(x)
   if c is None:c=n.child[x]=Node()
   n=c;n.mass+=1
  if n.ends==0:self.unique+=1
  n.ends+=1
class Model(Reference):
 def reset(self):
  self.mem=Writers(self.bg,self.head,self.ablate);self.pos=defaultdict(Trie);self.tag=defaultdict(Trie);self.row=[];self.word=bytearray();self.raw=bytearray();self.odds=0.;self.logprefix=0.;self.cache=None;self._new()
 def _new(self):
  ctx=self.context();self.h0=self.pos[ctx[1]];self.h1=self.tag[ctx];self.n0=self.h0.root;self.n1=self.h1.root;p,j=self.head.get(ctx,(None,0))
  self.atom,_=self.mem.read(p,self.row,self.ablate);self.weight=j/256 if self.atom is not None else 0.;self.alive=self.atom is not None
 def _v(self):
  import math
  if self.cache is not None:return self.cache
  B=self.bg.wb.vector(self.raw);S=self.bg.S;d=math.fsum(B[x] for x in S);t=1/(1+math.exp(-self.odds)) if self.odds>=0 else math.exp(self.odds)/(1+math.exp(self.odds));f=self.weight
  w0=self.h0.root.mass;u0=self.h0.unique;w1=self.h1.root.mass;u1=self.h1.unique
  d0=u0/(w0+u0) if w0 else 1.;d1=u1/(w1+u1) if w1 else 1.
  cb=(1-f)*((1-t)+t*d1*d0)
  a0=(1-f)*t*d1/(w0+u0) if w0 else 0.;a1=(1-f)*t/(w1+u1) if w1 else 0.
  masses={};end=0.
  for n,w in ((self.n0,a0),(self.n1,a1)):
   if n is not None and w:
    end+=w*n.ends
    for x,child in n.child.items():masses[x]=masses.get(x,0.)+w*child.mass
  if self.alive and f:
   k=len(self.word)
   if k==len(self.atom):end+=f
   else:x=self.atom[k];masses[x]=masses.get(x,0.)+f
  from pretrain_record_objects_base import add
  free=math.log(cb)+self.logprefix;sp=end+sum(masses.values());z=add(free,math.log(sp) if sp else -math.inf);v=math.exp(free-z)
  out=[p*v for p in B]
  for x,m in masses.items():out[x]+=math.exp(math.log(m)-z)
  if end:
   m=math.exp(math.log(end)-z)
   for x in S:out[x]+=m*B[x]/d
  self.cache=B,d,out;return self.cache
 def observe(self,x):
  import math
  B,d,out=self._v();self.cache=None
  if x in self.bg.S:
   v=bytes(self.word);l=self.logprefix+math.log(d);h=self.h1.end(self.n1,self.h0.end(self.n0,l));self.odds+=h-l
   self.h0.add(v);self.h1.add(v);self.mem.field(v);self.row.append(v)
   if x==10:self.mem.record(self.row);self.row=[]
   self.logprefix=0.;self.word.clear();self._new()
  else:
   i=len(self.word);self.alive=self.alive and i<len(self.atom) and self.atom[i]==x
   self.logprefix+=math.log(B[x]);self.word.append(x)
   self.n0=self.n0.child.get(x) if self.n0 is not None else None;self.n1=self.n1.child.get(x) if self.n1 is not None else None
  self.raw.append(x)
  if len(self.raw)>self.bg.wb.order:del self.raw[0]
  return math.log(out[x])
