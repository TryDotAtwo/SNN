"""Incremental exact state for a learned natural finite-support kernel.

Existing facts retain stable position identities across insert/delete,
and raw numeric addresses are rendered lazily. Full render remains charged.
Only new supports containing an inserted index are considered.
"""
from collections import defaultdict
from bisect import bisect_left,bisect_right
from natural_relational_kernel import positions,occurrences,fact_render,order_key
def window(D,key,lo,hi):
 def go(i,a,P):
  if i==len(key):yield P;return
  Z=D.get(key[i],())
  for j in Z[bisect_right(Z,a):bisect_left(Z,hi)]:yield from go(i+1,j,P+(j,))
 yield from go(0,lo,())
def includes(D,key,i,w,n):
 for r,a in enumerate(key):
  if a!=w:continue
  for P in window(D,key[:r],-1,i):
   for Q in window(D,key[r+1:],i,n):yield P+(i,)+Q

class State:
 def __init__(self,model,x):
  self.model=model;self.order=list(range(len(x)));self.tokens=dict(enumerate(x));self.nextid=len(x)
  self.F={};self.I=defaultdict(set)
  D=positions(x)
  for k,V in model[2].items():
   for S in occurrences(D,k):
    for A in V:self.add(tuple(self.order[j]for j in S),A)
 def add(self,S,A):
  f=S,A;self.F[f]=self.F.get(f,0)+1
  for j in S:self.I[j].add(f)
 def input(self):return tuple(self.tokens[j]for j in self.order)
 def insert(self,i,w):
  if not 0<=i<=len(self.order):raise ValueError('position')
  q=self.nextid;self.nextid+=1;self.tokens[q]=w;self.order.insert(i,q)
  x=self.input();D=positions(x);added=0
  for k,V in self.model[2].items():
   for S in includes(D,k,i,w,len(x)):
    for A in V:self.add(tuple(self.order[j]for j in S),A);added+=1
  return added
 def delete(self,i):
  if not 0<=i<len(self.order):raise ValueError('position')
  q=self.order.pop(i);del self.tokens[q];removed=0
  for f in tuple(self.I.pop(q,set())):
   S,A=f;removed+=self.F.pop(f)
   for j in S:
    if j!=q:self.I[j].discard(f)
  return removed
 def render(self):
  d,g,K,o=self.model;D={q:i for i,q in enumerate(self.order)}
  F=[(tuple(D[j]for j in S),A,n)for (S,A),n in self.F.items()]
  F.sort(key=lambda z:order_key(z[0],z[1],g,o));Y=[]
  for S,A,n in F:
   for _ in range(n):
    if Y:
     if d is None:return None
     Y.append(d)
    Y.extend(fact_render(S,A,g))
  return tuple(Y)
 def logical(self):
  return dict(facts=sum(self.F.values()),unique_facts=len(self.F),incident_refs=sum(map(len,self.I.values())),source_positions=len(self.order))

def control():
 from natural_relational_kernel import fit,decode_model,wire,read
 from itertools import product
 import time
 def target(x):
  F=[]
  for i,a in enumerate(x):
   if a=='a':
    F.append(((i,),('u','p'+str(i))))
    for j in range(i+1,len(x)):
     if x[j]=='b':F.append(((i,j),('r','p'+str(i),'p'+str(j))))
  F.sort();Y=[]
  for i,(_,v)in enumerate(F):
   if i:Y.append(';')
   Y.extend(v)
  return tuple(Y)
 P=[(x,target(x))for n in range(4)for x in product('ab',repeat=n)]
 M,r=fit(P,30);b=wire(M);M=read(b);assert wire(M)==b
 x=tuple('ab'*64);S=State(M,x);assert S.render()==decode_model(M,x)
 changes=[];u=full=render=0
 for i in range(24):
  j=(i*17)%(len(S.order)+1)
  t=time.perf_counter();n=S.insert(j,'a'if i%2 else'b');u+=time.perf_counter()-t;changes.append(n)
  t=time.perf_counter();y=S.render();render+=time.perf_counter()-t
  t=time.perf_counter();z=decode_model(M,S.input());full+=time.perf_counter()-t
  assert y==z==target(S.input())
  j=(i*13)%len(S.order)
  t=time.perf_counter();n=S.delete(j);u+=time.perf_counter()-t;changes.append(n)
  t=time.perf_counter();y=S.render();render+=time.perf_counter()-t
  t=time.perf_counter();z=decode_model(M,S.input());full+=time.perf_counter()-t
  assert y==z==target(S.input())
 return dict(edits=48,max_incident_changed=max(changes),total_incident_changes=sum(changes),final=S.logical(),update_seconds=u,render_seconds=render,full_recompute_render_seconds=full,wire=len(b))
if __name__=='__main__':
 import json;print(json.dumps(control()))
