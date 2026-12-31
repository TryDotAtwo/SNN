"""Exact finite ground congruence closure with arbitrary typed total operations.
No assumption of injectivity, arithmetic, group law, or distinct unnamed nodes.
A proof certificate is the canonical finite quotient, and disequality conflicts.
"""
from collections import defaultdict
class Equations:
 def __init__(self):
  self.nodes=[];self.index={};self.parent=[];self.sz=[];self.sort=[]
 def node(self,sort,symbol,*args):
  # symbol denotes a typed function/constant signature and arity.
  key=(sort,symbol,tuple(self.sort[a] for a in args),args)
  if key not in self.index:
   self.index[key]=len(self.nodes);self.nodes.append(key);self.sort.append(sort)
   self.parent.append(len(self.parent));self.sz.append(1)
  return self.index[key]
 def root(self,a):
  while self.parent[a]!=a:
   self.parent[a]=self.parent[self.parent[a]];a=self.parent[a]
  return a
 def equate(self,a,b):
  assert self.sort[a]==self.sort[b]
  a,b=self.root(a),self.root(b)
  if a==b:return False
  if self.sz[a]<self.sz[b]:a,b=b,a
  self.parent[b]=a;self.sz[a]+=self.sz[b];return True
 def close(self):
  # Simple reference fixed point. A real e-graph uses incremental predecessor lists.
  rounds=0
  while True:
   table={};changed=False;rounds+=1
   for n,(s,f,ss,as_) in enumerate(self.nodes):
    sig=s,f,ss,tuple(self.root(a) for a in as_)
    if sig in table:changed|=self.equate(n,table[sig])
    else:table[sig]=n
   if not changed:return rounds
 def conflict(self,neq):
  return any(self.root(a)==self.root(b) for a,b in neq)
 def quotient(self):
  # Sort domains consist of reached congruence classes; absent sorts may be singleton.
  dom=defaultdict(set);fn={}
  for n,(s,f,ss,args) in enumerate(self.nodes):
   r=self.root(n);dom[s].add(r)
   sig=s,f,ss,tuple(self.root(a) for a in args)
   assert sig not in fn or fn[sig]==r
   fn[sig]=r
  return dict(dom),fn
 def reference(self,neq):
  self.close()
  return None if self.conflict(neq) else self.quotient()
def test():
 from random import Random
 rng=Random(118);checks=0;finite_checks=0
 for t in range(100):
  E=Equations();a=E.node('s','a');b=E.node('s','b')
  f=[E.node('s','f',x) for x in (a,b)];g=[E.node('s','g',x) for x in (a,b)]
  for x in list(f)+list(g):E.node('s','f',x)
  for _ in range(rng.randrange(5)):
   E.equate(rng.randrange(len(E.nodes)),rng.randrange(len(E.nodes)))
  E.close();dom,fn=E.quotient()
  for i,(s,sym,ss,ch) in enumerate(E.nodes):
   assert fn[(s,sym,ss,tuple(E.root(x) for x in ch))]==E.root(i);checks+=1
 # Independent enumeration of all finite equivalence partitions of <=6 terms.
 # Compare the intersection of all model equalities with closure, including contradictions.
 def partitions(n):
  def go(a,k):
   if len(a)==n:yield tuple(a);return
   for j in range(k+1):yield from go(a+[j],max(k,j+1))
  yield from go([0],1)
 for t in range(80):
  E=Equations();a,b=[E.node('s',i) for i in 'ab']
  fa=E.node('s','f',a);fb=E.node('s','f',b)
  gfa=E.node('s','g',fa);gfb=E.node('s','g',fb)
  n=len(E.nodes);eq=[(rng.randrange(n),rng.randrange(n)) for _ in range(rng.randrange(4))]
  neq=[(rng.randrange(n),rng.randrange(n)) for _ in range(rng.randrange(3))]
  for i,j in eq:E.equate(i,j)
  E.close();good=[]
  for P in partitions(n):
   if any(P[i]!=P[j] for i,j in eq) or any(P[i]==P[j] for i,j in neq):continue
   table={};ok=True
   for i,(ss,f,ins,args) in enumerate(E.nodes):
    key=ss,f,ins,tuple(P[j] for j in args)
    if table.setdefault(key,P[i])!=P[i]:ok=False;break
   if ok:good.append(P)
  assert bool(good)==(not E.conflict(neq));finite_checks+=1
  if good:
   for i in range(n):
    for j in range(n):
     assert (E.root(i)==E.root(j))==all(P[i]==P[j] for P in good)
     finite_checks+=1
 # Compositional consequence never explicitly stored: f(a)=b, g(b)=c ⇒ g(f(a))=c.
 E=Equations();a,b,c=[E.node('s',i) for i in 'abc'];fa=E.node('s','f',a);gb=E.node('s','g',b);q=E.node('s','g',fa)
 E.equate(fa,b);E.equate(gb,c);E.close();assert E.root(q)==E.root(c)
 # Non-injective functions: f(a)=f(b) does not imply a=b.
 E=Equations();a,b=[E.node('s',i) for i in 'ab'];fa=E.node('s','f',a);fb=E.node('s','f',b);E.equate(fa,fb);E.close();assert E.root(a)!=E.root(b)
 print({'quotient_checks':checks,'independent_partition_checks':finite_checks,'nested_consequence':True,'noninjectivity':True})
if __name__=='__main__':test()
