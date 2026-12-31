"""Exact global precedence compilation for deterministic shrinking transducers.

Input-only structural applicability; rule order learned from observed outputs.
No corpus-specific syntax. Explicit unresolved on resource limit.
"""
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict
from itertools import permutations
import time,heapq
from synchronous_macro import Rule,match,literals

def eliminate(rows,actions):
 """Good,bad sets of deterministic applicable actions. Exact existence.
 Returns a feasible prefix/obstruction; remaining inactive actions may follow.
 """
 U=set(range(len(rows)));order=[];left=set(actions)
 assert all(not(g&b) and (g|b)<=left for g,b in rows)
 while U:
  bad=set().union(*(rows[i][1]for i in U))
  good=set().union(*(rows[i][0]for i in U))
  safe=(left&good)-bad
  if not safe:return dict(status='infeasible',order=tuple(order),obstruction=tuple(sorted(U)))
  r=min(safe);order.append(r);left.remove(r)
  U={i for i in U if r not in rows[i][0]}
 return dict(status='optimal',order=tuple(order)+tuple(sorted(left)),obstruction=())

class ResourceStop(Exception):pass
class PO:
 """Closed partial precedence relation; integer row bits."""
 def __init__(self,n):self.n=n;self.empty=(0,)*n
 def union(self,a,b):
  d=[x|y for x,y in zip(a,b)]
  for k in range(self.n):
   for i in range(self.n):
    if d[i]>>k&1:d[i]|=d[k]
  if any(z>>i&1 for i,z in enumerate(d)):return None
  return tuple(d)
 def winner(self,r,others):
  d=list(self.empty);d[r]=sum(1<<s for s in others if s!=r);return tuple(d)
 def topo(self,d):
  out=[];left=set(range(self.n))
  while left:
   i=min(i for i in left if not any(d[j]>>i&1 for j in left))
   out.append(i);left.remove(i)
  return tuple(out)
 @staticmethod
 def weaker(a,b):
  return all(x&~y==0 for x,y in zip(a,b))

class Ordered:
 def __init__(self,lits,rules):
  self.lits=dict(lits);self.rules=tuple(rules)
  self.struct={};self.out_cache={}
  for r in rules:
   vs=[v for k,v in r.src if k];assert vs==list(range(len(vs)))and vs and len(r.src)>1
   assert all(not k or v<len(vs)for k,v in r.out)
 def possible(self,x):
  if x in self.lits:return True
  return bool(self.candidates(x))
 def candidates(self,x):
  if x in self.lits:return {}
  if x in self.struct:return self.struct[x]
  d={}
  for i,r in enumerate(self.rules):
   for children in match(r.src,x):
    if not children or any(len(c)>=len(x)for c in children):continue
    if all(self.possible(c)for c in children):
     d[i]=children;break
  self.struct[x]=d;return d
 def decode(self,x,order):
  if x in self.lits:return self.lits[x]
  key=(x,tuple(order))
  if key in self.out_cache:return self.out_cache[key]
  cand=self.candidates(x)
  for i in order:
   if i not in cand:continue
   child=cand[i];z=tuple(t for k,v in self.rules[i].out for t in ((v,)if not k else self.decode(child[v],order)))
   self.out_cache[key]=z;return z
  self.out_cache[key]=None;return None

class ExactPriority:
 def __init__(self,model,deadline=None,relations_cap=None):
  self.M=model;self.P=PO(len(model.rules));self.memo={};self.deadline=deadline;self.cap=relations_cap
  self.created=0;self.merges=0;self.factor_steps=0;self.cycle_reject=0
 def check(self):
  if self.deadline is not None and time.perf_counter()>=self.deadline or self.cap is not None and self.created>=self.cap:raise ResourceStop()
 def add(self,A,p):
  if p is None:return
  if any(self.P.weaker(q,p)for q in A):return
  A[:]=[q for q in A if not self.P.weaker(p,q)]
  self.check();A.append(p);self.created+=1
 def combine(self,A,B):
  C=[] 
  for a in A:
   for b in B:
    self.check();self.merges+=1;p=self.P.union(a,b)
    if p is None:self.cycle_reject+=1
    else:self.add(C,p)
  return C
 def match_target(self,T,children,y):
  # Exact factorization of requested output by literal and repeated variables.
  # Each first occurrence recursively constrains the *same* child output.
  def go(i,j,bind,A):
   self.check();self.factor_steps+=1
   if not A:return
   if i==len(T):
    if j==len(y):yield from A
    return
   k,v=T[i]
   if not k:
    if j<len(y)and y[j]==v:yield from go(i+1,j+1,bind,A)
    return
   if v in bind:
    z=bind[v]
    if y[j:j+len(z)]==z:yield from go(i+1,j+len(z),bind,A)
    return
   # Length can be zero; successful derivations may emit empty output.
   # Other literal/known variable output positions give exact lower length.
   rest=T[i+1:];mult=1+sum(1 for h,w in rest if h and w==v)
   lower=sum(1 if not h else len(bind[w]) if w in bind else 0 for h,w in rest)
   for zlen in range((len(y)-j-lower)//mult+1):
    z=y[j:j+zlen];B=self.formula(children[v],z)
    if not B:continue
    D=self.combine(A,B)
    if D:yield from go(i+1,j+zlen,bind|{v:z},D)
  yield from go(0,0,{},[self.P.empty])
 def formula(self,x,y):
  key=(x,y)
  if key in self.memo:return self.memo[key]
  self.check()
  if x in self.M.lits:A=[self.P.empty] if self.M.lits[x]==y else []
  else:
   A=[];cand=self.M.candidates(x)
   for r,C in cand.items():
    W=[self.P.winner(r,cand)]
    for p in self.match_target(self.M.rules[r].out,C,y):
     self.check();self.merges+=1;q=self.P.union(W[0],p)
     if q is None:self.cycle_reject+=1
     else:self.add(A,q)
  self.memo[key]=tuple(A);return self.memo[key]
 def solve(self,teacher):
  try:
   C=[]
   for x,y in teacher.items():
    A=self.formula(x,y)
    if not A:return self.result('infeasible',None,0)
    C.append(A)
   W=[self.P.empty]
   for A in sorted(C,key=len):
    W=self.combine(W,A)
    if not W:return self.result('infeasible',None,0)
   order=min(self.P.topo(p)for p in W)
   assert all(self.M.decode(x,order)==y for x,y in teacher.items())
   return self.result('optimal',order,len(W))
  except ResourceStop:return self.result('unresolved',None,None)
 def result(self,status,order,n):
  return dict(status=status,order=order,antichain=n,formula_pairs=len(self.memo),relations_created=self.created,merges=self.merges,factor_steps=self.factor_steps,cycle_rejections=self.cycle_reject,structural_subspans=len(self.M.struct))

def static_closed(model,teacher):
 """Fast greedy only when every referenced viable child has a known correct target.
 Omitted child's viability was already computed structurally, value irrelevant.
 """
 R=[]
 for x,y in teacher.items():
  if x in model.lits:
   if model.lits[x]!=y:return dict(status='infeasible',order=None)
   continue
  cand=model.candidates(x);g=set();b=set()
  for r,C in cand.items():
   o=model.rules[r].out
   known={i:model.lits.get(C[i],teacher.get(C[i])) for k,i in o if k}
   if any(z is None for z in known.values()):return dict(status='unresolved',order=None)
   z=tuple(t for k,v in o for t in ((v,)if not k else known[v]))
   (g if z==y else b).add(r)
  R.append((g,b))
 q=eliminate(R,range(len(model.rules)))
 if q['status']=='optimal':assert all(model.decode(x,q['order'])==y for x,y in teacher.items())
 return q

def solve(model,teacher,deadline=None,relations_cap=None):
 q=static_closed(model,teacher)
 if q['status']!='unresolved':return dict(q,backend='closed_elimination')
 return dict(ExactPriority(model,deadline,relations_cap).solve(teacher),backend='target_formula')

def selftest():
 # Critic's general unobserved-child activation counterexample, symbols opaque.
 lit={(0,):(10,),(1,):(11,)}
 rules=(Rule(((1,0),(0,3)),((1,0),)),Rule(((1,0),(0,2),(0,3)),((0,12),)),Rule(((1,0),(0,2)),((1,0),(1,0))))
 M=Ordered(lit,rules);T={**lit,(1,2):(11,11),(0,2,3):(12,)}
 assert M.decode((0,2,3),(0,1,2))==(10,10)
 assert static_closed(M,T)['status']=='unresolved'
 r=solve(M,T);assert r['status']=='optimal' and M.decode((0,2,3),r['order'])==(12,)
 # Empty output/repeated variable target.
 L={(0,):(),(1,):(10,)};RR=(Rule(((1,0),(0,2)),((1,0),(1,0))),Rule(((1,0),(0,2)),((0,11),)))
 H=Ordered(L,RR);assert solve(H,{(0,2):(),(1,2):(10,10)})['status']=='optimal'
 assert solve(H,{(0,2):(),(1,2):(11,)})['status']=='infeasible'
 # Exhaustive deterministic small control: pure symbolic grammar, all permutations.
 import random
 rng=random.Random(76);cases=0;unclosed=0
 for _ in range(80):
  n=rng.randrange(2,5);L={(0,):(7,),(1,):(8,), (2,):()}
  S=[]
  for i in range(n):
   p=((1,0),(0,rng.randrange(3,5))) if rng.randrange(2) else ((0,rng.randrange(3,5)),(1,0))
   a=tuple((1,0)if rng.randrange(2)else (0,rng.randrange(7,10))for _ in range(rng.randrange(4)))
   S.append(Rule(p,a))
  M=Ordered(L,S);orders=list(permutations(range(n)));o=rng.choice(orders)
  Q=[(a,b,c)for a in range(5)for b in range(5)for c in range(5)]
  Q=[x for x in Q if M.possible(x)]
  if not Q:continue
  T={x:M.decode(x,o)for x in rng.sample(Q,min(4,len(Q)))}
  if rng.randrange(2):T[next(iter(T))]=(9,9,9,9)
  F=ExactPriority(M).solve(T);expected=any(all(M.decode(x,z)==y for x,y in T.items())for z in orders)
  assert (F['status']=='optimal')==expected
  C=static_closed(M,T)
  if C['status']=='unresolved':unclosed+=1
  else:assert (C['status']=='optimal')==expected
  cases+=1
 # Finite row-action feasibility exhaustive random assignments.
 for _ in range(100):
  n=4;rows=[]
  for _ in range(rng.randrange(1,6)):
   G=set();B=set()
   for i in range(n):
    k=rng.randrange(3)
    if k==1:G.add(i)
    if k==2:B.add(i)
   rows.append((G,B))
  E=eliminate(rows,range(n));ok=any(all(next((i for i in o if i in g|b),None) in g for g,b in rows)for o in permutations(range(n)))
  assert (E['status']=='optimal')==ok
 return dict(recursive_cases=cases,nonclosed_cases=unclosed,static_cases=100,counterexample=r)
if __name__=='__main__':print(selftest())
