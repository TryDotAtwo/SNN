"""Exact all-future equivalence for deterministic finite control with
positive Dirichlet/additive history heads; plus general affine-count lift.

All data here are causal current states. No old raw replay or inferred q-only
merges. Explicit work refusal never claims equality.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter,deque
from dataclasses import dataclass
from math import gcd
from functools import reduce
from itertools import combinations_with_replacement
from operator import index

class Limit(Exception):pass
class Work:
 def __init__(self,cap=None):self.cap=cap;self.used=0
 def spend(self,n):
  if self.cap is not None and self.used+n>self.cap:raise Limit
  self.used+=n
 def can(self,n):return self.cap is None or self.used+n<=self.cap

class Machine:
 def __init__(self,go,heads,beta,start=0):
  self.go=tuple(tuple(g)for g in go);self.heads=tuple(heads);self.priors=tuple(tuple(F(x)for x in r)for r in beta)
  self.A=len(self.go[0]);self.start=start
  if not self.A or len(self.heads)!=len(self.go)or not 0<=start<len(self.go)or any(len(g)!=self.A or any(not 0<=u<len(self.go)for u in g)for g in self.go)or any(not 0<=i<len(self.priors)for i in self.heads)or any(len(r)!=self.A or min(r)<=0 for r in self.priors):raise ValueError("machine")
 def step(self,s,y):return self.go[s][y]
 def head(self,s):return self.heads[s]
 def beta(self,r):return self.priors[r]

class View:
 """Physical sparse count increments separate from shared fixed priors."""
 def __init__(self,machine,state=None,counts=None):
  self.m=machine;self.A=machine.A;self.state=machine.start if state is None else state
  self.C={r:Counter({index(y):index(n)for y,n in c.items()if n})for r,c in(counts or {}).items()}
  if any(y<0 or y>=self.A or n<0 for c in self.C.values()for y,n in c.items()):raise ValueError("counts")
 def beta(self,r):
  b=self.m.beta(r);c=self.C.get(r,{})
  return tuple(F(x)+c.get(y,0)for y,x in enumerate(b))
 def law(self):
  u=self.beta(self.m.head(self.state));n=sum(u)
  return tuple(x/n for x in u)
 def observe(self,y):
  if not 0<=y<self.A:raise ValueError("symbol")
  r=self.m.head(self.state);self.C.setdefault(r,Counter())[y]+=1;self.state=self.m.step(self.state,y)
 def copy(self):return View(self.m,self.state,self.C)
 def prob(self,word):
  x=self.copy();p=F(1)
  for y in word:p*=x.law()[y];x.observe(y)
  return p
 def conditional(self,word):
  x=self.copy()
  for y in word:x.observe(y)
  return x.law()

def path_of(par,i):
 ans=[]
 while par[i]is not None:i,y=par[i];ans.append(y)
 return tuple(reversed(ans))
def compare_laws(a,b):
 A=sum(a);B=sum(b)
 for y,(x,z)in enumerate(zip(a,b)):
  if x*B!=z*A:return y
 return None

def shortest_check(a,b,pairs,par,i,beta1,beta2,W):
 # All candidate future prefix bytes determined by the product path.
 q,r=pairs[i];h=a.m.head(q);k=b.m.head(r);c=Counter();d=Counter();t=i
 while par[t]is not None:
  W.spend(1);t,y=par[t];u,v=pairs[t]
  if a.m.head(u)==h:c[y]+=1
  if b.m.head(v)==k:d[y]+=1
 W.spend(a.A)
 v=tuple(x+c[y]for y,x in enumerate(beta1(h)));z=tuple(x+d[y]for y,x in enumerate(beta2(k)))
 return compare_laws(v,z)

def build_product(a,b,W,max_pairs=None,fast=True):
 """Reachable synchronous control product, exact shortest witness and
 sufficient row-sharing isomorphism. Parallel arcs grouped by destination.
 """
 p=(a.state,b.state);pairs=[p];ids={p:0};par=[None];arcs=[];same=True;f={};g={}
 if max_pairs is not None and max_pairs<1:raise Limit
 @lru_cache(None)
 def B1(h):return a.beta(h)
 @lru_cache(None)
 def B2(h):return b.beta(h)
 for i,(q,r)in enumerate(pairs):
  h,k=a.m.head(q),b.m.head(r)
  if fast:
   y=shortest_check(a,b,pairs,par,i,B1,B2,W)
   if y is not None:return dict(mismatch=(path_of(par,i),y),pairs=len(pairs),mode="shortest")
  W.spend(a.A)
  if f.get(h,k)!=k or g.get(k,h)!=h or B1(h)!=B2(k):same=False
  f[h]=k;g[k]=h
  v=defaultdict(list)
  for y in range(a.A):
   p=(a.m.step(q,y),b.m.step(r,y))
   if p not in ids:
    if max_pairs is not None and len(pairs)>=max_pairs:raise Limit
    ids[p]=len(pairs);pairs.append(p);par.append((i,y))
   v[ids[p]].append(y)
  arcs.append(tuple((k,tuple(ys))for k,ys in v.items()))
 return dict(pairs=tuple(pairs),arcs=tuple(arcs),same=same,heads=tuple((a.m.head(q),b.m.head(r))for q,r in pairs),B1=B1,B2=B2)

class IntBasis:
 def __init__(self):self.rows=[]
 def add(self,u,W):
  v=list(u)
  for p,b in self.rows:
   W.spend(len(v))
   if not v[p]:continue
   z=v[p];k=b[p];v=[k*x-z*y for x,y in zip(v,b)]
   d=reduce(gcd,v,0)
   if d:v=[x//d for x in v]
  if not any(v):return False
  p=next(i for i,x in enumerate(v)if x)
  if v[p]<0:v=[-x for x in v]
  d=reduce(gcd,v,0)
  if d:v=[x//d for x in v]
  self.rows.append((p,tuple(v)));self.rows.sort();return True

from functools import lru_cache
def shift6(x,a,A,b,B):
 z,u,U,v,V,Q=x
 return (z,u+a*z,U+A*z,v+b*z,V+B*z,
   Q+u*B+a*V-v*A-b*U+(a*B-b*A)*z)
def coefficient(u,v,y):
 U=sum(u);V=sum(v)
 return (u[y]*V-v[y]*U,V,-v[y],-U,u[y],F(1))
def dot(c,x):return sum(a*b for a,b in zip(c,x))

def test_pair_y(G,h,k,y,W,max_basis=None):
 heads=G["heads"];arcs=G["arcs"];P=len(heads)
 coeff=coefficient(G["B1"](h),G["B2"](k),y)
 B=[IntBasis()for _ in range(P)];recs=[];queue=deque()
 def add(s,v,prev):
  if not B[s].add(v,W):return None
  if max_basis is not None and len(recs)>=max_basis:raise Limit
  i=len(recs);recs.append((s,v,prev))
  if heads[s]==(h,k)and dot(coeff,v):
   word=[];j=i
   while recs[j][2]is not None:j,z=recs[j][2];word.append(z)
   return tuple(reversed(word)),y
  queue.append(i);return None
 ans=add(0,(1,0,0,0,0,0),None)
 if ans is not None:return ans,1
 while queue:
  j=queue.popleft();s,v,_=recs[j];u,z=heads[s];A=int(u==h);D=int(z==k)
  for t,Y in arcs[s]:
   # For this projection all symbols other than y have same increments
   # if destination agrees: one actual witness label per shift.
   W.spend(len(Y)+1)
   sym=[]
   if y in Y:sym.append(y)
   z=next((x for x in Y if x!=y),None)
   if z is not None:sym.append(z)
   for x in sym:
    W.spend(6)
    ans=add(t,shift6(v,A*int(x==y),A,D*int(x==y),D),(j,x))
    if ans is not None:return ans,len(recs)
 return None,len(recs)

def equivalent(a,b,*,max_units=None,max_pairs=None,max_basis=None,fast=True):
 """Exact positive Dirichlet future-law equivalence. If budget exhausted
 result unresolved, never merge. Shortest history + next-symbol mismatch
 or full 6-dimensional projected linear reachability."""
 if a.A!=b.A:raise ValueError("alphabet")
 W=Work(max_units);P=None;ranks=0;checks=0
 try:
  G=build_product(a,b,W,max_pairs,fast)
  if "mismatch"in G:
   h,y=G["mismatch"];return dict(status="different",history=h,byte=y,mode=G["mode"],pairs=G["pairs"],work=W.used)
  P=len(G["pairs"])
  if G["same"]:return dict(status="equal",mode="row_bijection",pairs=P,work=W.used)
  # Distinct row pair, not control-state identity, defines observation
  # polynomial; check every possible next byte. No arbitrary horizon.
  pairs=tuple(dict.fromkeys(G["heads"]));left=defaultdict(set);right=defaultdict(set)
  for h,k in pairs:left[h].add(k);right[k].add(h)
  ordered=sorted(pairs,key=lambda p:-(len(left[p[0]])+len(right[p[1]])))
  for h,k in ordered:
   for y in range(a.A):
    ans,n=test_pair_y(G,h,k,y,W,max_basis);ranks+=n;checks+=1
    if ans is not None:
     hist,y=ans
     if len(hist)>6*P-1:raise AssertionError("witness horizon")
     return dict(status="different",history=hist,byte=y,mode="lift6",pairs=P,basis_records=ranks,checks=checks,work=W.used)
  return dict(status="equal",mode="lift6",pairs=P,basis_records=ranks,checks=checks,work=W.used)
 except Limit:return dict(status="unresolved",pairs=P,basis_records=ranks,checks=checks,work=W.used)

# General affine update + rational affine readout, positive on all reachable
# raw histories. Full degree-2 lift (larger than Dirichlet 6d specialization).
class RationalBasis:
 def __init__(self):self.rows=[]
 def add(self,v,W):
  v=list(map(F,v))
  for p,r in self.rows:
   W.spend(len(v))
   k=v[p]
   if k:v=[x-k*y for x,y in zip(v,r)]
  if not any(v):return False
  p=next(i for i,x in enumerate(v)if x);k=v[p];v=tuple(x/k for x in v)
  self.rows.append((p,v));self.rows.sort();return True
def degree2(z):return (F(1),)+tuple(z)+tuple(a*b for i,a in enumerate(z)for b in z[i:])
def affine_equivalent(a,b,*,max_units=None,max_pairs=None,max_basis=None):
 """a,b contract: A alphabet, start finite control, init counter tuple,
 step(s,y)->new control, update(s,y,z)->affine rational vector,
 law(s,z)->proper positive rational-affine probabilities.
 No arbitrary nonlinear update theorem; caller must certify contract."""
 if a.A!=b.A:raise ValueError("alphabet")
 W=Work(max_units);basis={};records=[];queue=deque();D=len(a.init)+len(b.init);dim=1+D+D*(D+1)//2
 def add(s,u,z,v,prev):
  p=(s,u)
  if p not in basis:
   if max_pairs is not None and len(basis)>=max_pairs:raise Limit
   basis[p]=RationalBasis()
  W.spend(dim)
  if not basis[p].add(degree2(tuple(z)+tuple(v)),W):return None
  if max_basis is not None and len(records)>=max_basis:raise Limit
  i=len(records);records.append((s,u,z,v,prev));P=tuple(a.law(s,z));Q=tuple(b.law(u,v))
  if len(P)!=a.A or len(Q)!=b.A or sum(P)!=1 or sum(Q)!=1 or min(P)<=0 or min(Q)<=0:raise ValueError("positive affine contract")
  W.spend(a.A)
  for y,(x,w)in enumerate(zip(P,Q)):
   if x!=w:
    h=[];j=i
    while records[j][-1]is not None:j,k=records[j][-1];h.append(k)
    return tuple(reversed(h)),y
  queue.append(i);return None
 try:
  ans=add(a.start,b.start,tuple(map(F,a.init)),tuple(map(F,b.init)),None)
  if ans is None:
   while queue and ans is None:
    i=queue.popleft();s,u,z,v,_=records[i]
    for y in range(a.A):
     W.spend(D+1)
     ans=add(a.step(s,y),b.step(u,y),tuple(a.update(s,y,z)),tuple(b.update(u,y,v)),(i,y))
     if ans is not None:break
  o=dict(status="equal"if ans is None else "different",pairs=len(basis),dimension=dim,basis_records=len(records),work=W.used)
  if ans is not None:o.update(history=ans[0],byte=ans[1])
  return o
 except Limit:return dict(status="unresolved",pairs=len(basis),dimension=dim,basis_records=len(records),work=W.used)
