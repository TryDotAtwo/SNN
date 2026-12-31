"""General shared discrete support/topology edits on a nonnegative
arithmetic circuit. Actual normalized latent law (not independent
numerator and denominator optimism). Exact branch upper, all-use
dirty recomputation, direct old raw-posterior objective."""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict,Counter
from itertools import product
from heapq import heappush,heappop
from math import prod
from time import perf_counter
from phase72_common import Meter,Refused
from phase72_common import ExactCompare,Cap

def normalize(z):
 s=sum(z,F(0));return tuple(x/s for x in z)if s else None

def box_law(l,u,N):
 """Exact continuous optimum of sum N_y log(z_y/sum z) on positive
 normalization of coordinate box [l,u], including zeros. Returns a
 feasible normalized law maximizing the relaxed objective, or None if
 positive-count event structurally impossible."""
 l=tuple(map(F,l));u=tuple(map(F,u));N=tuple(map(F,N));m=len(N)
 assert len(l)==len(u)==m and m and min(N)>=0 and all(0<=a<=b for a,b in zip(l,u))
 W=sum(N,F(0))
 if not W:return normalize(u)
 if any(n and not b for n,b in zip(N,u)):return None
 def z(s):return tuple(max(a,min(b,n*s))if n else a for a,b,n in zip(l,u,N))
 def q(s):return sum(z(s),F(0))-W*s
 B=sorted({F(0),(sum(u,F(0))+1)/W}|{x/n for a,b,n in zip(l,u,N)if n for x in(a,b)})
 # F(s) continuous, nonincreasing; F(0)>=0, F(big)<0.
 for a,b in zip(B,B[1:]):
  x,y=q(a),q(b)
  if a and x==0:s=a
  elif x==y==0:s=(a+b)/2
  elif x>0 and y<=0:s=(a*y-b*x)/(y-x)
  else:continue
  assert s>0 and q(s)==0
  p=normalize(z(s));assert p is not None and all(not n or x>0 for n,x in zip(N,p));return p
 raise AssertionError('box waterfill')

def linear_box(l,u,c):
 """Max c·z/sum(z) over 0<=l<=z<=u, sum(z)>0. Exact threshold
 vertices (upper for large c, lower for small c), no general LP."""
 l=tuple(map(F,l));u=tuple(map(F,u));c=tuple(map(F,c))
 assert len(l)==len(u)==len(c)and all(0<=a<=b for a,b in zip(l,u))
 if not any(u):return None,None
 P=sorted(range(len(c)),key=lambda i:(-c[i],i));z=list(l);D=sum(z,F(0));N=sum((a*b for a,b in zip(z,c)),F(0))
 best=N/D if D else None;k=0 if D else None
 for j,i in enumerate(P,1):
  d=u[i]-l[i];D+=d;N+=d*c[i]
  if D and(best is None or N/D>best):best=N/D;k=j
 assert k is not None
 for i in P[:k]:z[i]=u[i]
 return best,normalize(z)

def readout(p,B):
 return tuple(sum((a*b[y]for a,b in zip(p,B)),F(0))for y in range(len(B[0])))

def terms(p,N):return tuple((x,n)for x,n in zip(p,N)if n)if p is not None else ((F(0),F(1)),)

def tangent_box(l,u,N,B,reference=None):
 """Exact weighted AM-GM upper in fixed-readout hidden box. For any
 positive-reference event law q, ∏p_y^N≤∏q_y^N (L/W)^W,
 L=max_hidden sum_y N_y P_y/q_y. Reference need not be feasible;
 fixed readout maps each normalized hidden state to proper law."""
 W=sum(N,F(0))
 if not W:return (),None
 if not any(u):return ((F(0),F(1)),),None
 q=readout(normalize(u),B)if reference is None else tuple(reference)
 if any(n and not a for n,a in zip(N,q)):
  if reference is not None:raise ValueError('positive reference on credited labels required')
  return ((F(0),F(1)),),None
 c=tuple(sum((n*b[y]/q[y]for y,n in enumerate(N)if n),F(0))for b in B)
 L,z=linear_box(l,u,c)
 if L is None:return ((F(0),F(1)),),None
 return terms(q,N)+((L/W,W),),z

def aggregate(T):
 C=Counter()
 for p,n in T:
  if n and p!=1:C[p]+=n
 return tuple((p,n)for p,n in sorted(C.items())if n)

def compare_cancel(cmp,A,feeA,B,feeB):
 # Exact shared-factor cancellation, not a numerical score estimate.
 A=aggregate(A);B=aggregate(B)
 if any(not p and n for p,n in A+B):return cmp(A,feeA,B,feeB)
 X=dict(A);Y=dict(B)
 for p in set(X)&set(Y):
  n=min(X[p],Y[p]);X[p]-=n;Y[p]-=n
 return cmp(tuple((p,n)for p,n in X.items()if n),feeA,tuple((p,n)for p,n in Y.items()if n),feeB)

@dataclass(frozen=True)
class Node:
 kind:str
 data:tuple

@dataclass(frozen=True)
class Obs:
 output:tuple
 counts:tuple
 readout:tuple|None=None
 normalized:bool=True
 def __post_init__(self):
  if not self.output or not self.counts or min(self.counts)<0:raise ValueError('observed label credits')
  if not self.normalized:
   if len(self.output)!=1 or len(self.counts)!=1 or self.readout is not None:raise ValueError('raw evidence scalar')
  elif self.readout is None:
   if len(self.output)!=len(self.counts):raise ValueError('output shape')
  elif len(self.readout)!=len(self.output)or any(len(r)!=len(self.counts)or min(r)<0 or sum(r)!=1 for r in self.readout):raise ValueError('proper readout')

class Circuit:
 """Finite monotone arithmetic circuit of arbitrary shared nonnegative
 sum/product relations. Choice table keyed by local discrete parameter
 alternatives: row cell, deterministic action indicator, prior etc.
 Caller supplies exact union circuit and candidate code. No raw/gold
 shape generation here."""
 def __init__(self,arity):
  self.arity=tuple(arity)
  if any(not isinstance(n,int)or n<1 for n in self.arity):raise ValueError('parameter menus')
  self.nodes=[];self.index={};self.rev=[];self.uses=[[]for _ in self.arity];self.observations=[]
 def node(self,n):
  if n in self.index:return self.index[n]
  i=len(self.nodes);self.nodes.append(n);self.index[n]=i;self.rev.append([])
  if n.kind in('+','*'):
   for j in set(n.data):assert 0<=j<i;self.rev[j].append(i)
  if n.kind=='?':
   for k in n.data[0]:self.uses[k].append(i)
  return i
 def const(self,x):
  x=F(x);assert x>=0
  return self.node(Node('c',(x,)))
 def choice(self,scope,values):
  scope=tuple(scope);V=tuple(map(F,values))
  assert len(set(scope))==len(scope)and all(0<=i<len(self.arity)for i in scope)
  assert len(V)==prod(self.arity[i]for i in scope)and min(V,default=0)>=0
  if len(set(V))==1:return self.const(V[0])
  return self.node(Node('?',(scope,V)))
 def add(self,X):
  T=[];c=F(0)
  for i in X:
   n=self.nodes[i]
   if n.kind=='c':c+=n.data[0]
   else:T.append(i)
  if c:T.append(self.const(c))
  X=tuple(sorted(T))
  return self.const(0)if not X else X[0]if len(X)==1 else self.node(Node('+',X))
 def mul(self,X):
  T=[];c=F(1)
  for i in X:
   n=self.nodes[i]
   if n.kind=='c':
    c*=n.data[0]
    if not c:return self.const(0)
   else:T.append(i)
  if c!=1:T.append(self.const(c))
  X=tuple(sorted(T))
  return self.const(1)if not X else X[0]if len(X)==1 else self.node(Node('*',X))
 def observe(self,output,counts,B=None):
  x=Obs(tuple(output),tuple(map(F,counts)),tuple(tuple(map(F,r))for r in B)if B is not None else None)
  assert all(0<=i<len(self.nodes)for i in x.output);self.observations.append(x)
 def raw_score(self,z,count=1):
  """Direct proper raw evidence scalar, NOT normalize single coordinate.
  Caller certifies complete assignment mass lies in [0,1]."""
  assert 0<=z<len(self.nodes)and count>=0
  if count:self.observations.append(Obs((z,),(F(count),),None,False))
 def stakes(self,meter=None,deadline=float('inf')):
  # Exact ancestor influence, heuristic ordering only; weight of all
  # old posterior invocations potentially affected by each parameter.
  w=[F(0)]*len(self.arity)
  for o in self.observations:
   W=sum(o.counts,F(0));seen=set(o.output);Q=list(seen);K=set()
   for i in Q:
    if perf_counter()>=deadline:raise Refused('deadline')
    if meter:meter.add('stake_ancestor_cells')
    n=self.nodes[i]
    if n.kind=='?':K.update(n.data[0])
    elif n.kind in('+','*'):
     for j in n.data:
      if j not in seen:seen.add(j);Q.append(j)
   for k in K:w[k]+=W
  return tuple(w)

class BoxState:
 def __init__(self,C,meter=None,deadline=float('inf')):
  self.C=C;self.m=meter if meter is not None else Meter();self.deadline=deadline
  self.a=[None]*len(C.arity);self.v=[];self.observers=[[]for _ in C.nodes];self.cache={False:{},True:{}}
  for j,o in enumerate(C.observations):
   for i in set(o.output):self.observers[i].append(j)
  for i in range(len(C.nodes)):self.v.append(self.compute(i))
 def compute(self,i):
  if perf_counter()>=self.deadline:raise Refused('deadline')
  n=self.C.nodes[i];self.m.add('circuit_node_evals')
  if n.kind=='c':return n.data[0],n.data[0]
  if n.kind=='?':
   K,V=n.data;R=[range(self.C.arity[k])if self.a[k] is None else (self.a[k],)for k in K]
   l=None;u=None
   for q in product(*R):
    self.m.add('coefficient_probes');j=0
    for k,x in zip(K,q):j=j*self.C.arity[k]+x
    p=V[j];l=p if l is None else min(l,p);u=p if u is None else max(u,p)
   assert l is not None;return l,u
  self.m.add('circuit_parent_cells',len(n.data))
  if n.kind=='+':return tuple(sum((self.v[j][k]for j in n.data),F(0))for k in(0,1))
  assert n.kind=='*';return tuple(prod(self.v[j][k]for j in n.data)for k in(0,1))
 def push(self,v,x):
  assert self.a[v] is None and 0<=x<self.C.arity[v];self.a[v]=x
  Q=[];S=set();T=[];D=set()
  def queue(i):
   if i not in S:S.add(i);heappush(Q,i)
  for i in self.C.uses[v]:queue(i)
  while Q:
   i=heappop(Q);p=self.compute(i);old=self.v[i]
   if p!=old:
    assert old[0]<=p[0]<=p[1]<=old[1]
    T.append((i,old));self.v[i]=p;D.update(self.observers[i])
    for j in self.C.rev[i]:queue(j)
  A={}
  for t,C in self.cache.items():
   A[t]={j:C.pop(j)for j in D if j in C}
  return v,T,D,A
 def pop(self,token):
  v,T,D,A=token;assert self.a[v] is not None;self.a[v]=None
  for i,p in T:self.v[i]=p
  for t,C in self.cache.items():
   for j in D:C.pop(j,None)
   C.update(A[t])
 def actual(self):
  assert all(x is not None for x in self.a)
  T=[]
  for o in self.C.observations:
   assert all(self.v[i][0]==self.v[i][1]for i in o.output)
   if not o.normalized:
    p=(self.v[o.output[0]][0],);assert 0<=p[0]<=1
   else:p=normalize(tuple(self.v[i][0]for i in o.output))
   if p is None:return None
   if o.readout is not None:p=readout(p,o.readout)
   T.extend(terms(p,o.counts))
  return aggregate(T)
 def upper(self,cmp=None,tangent=False):
  """Independent per-observation normalized box relaxation; optional
  fixed-readout AMGM upper. Same denominator for all output masses.
  Exact at leaves without extra tangent."""
  if tangent and cmp is None:cmp=ExactCompare()
  T=[];C=self.cache[tangent]
  for j,o in enumerate(self.C.observations):
   if j in C:T.extend(C[j]);continue
   self.m.add('bound_observations')
   l,u=tuple(self.v[i][0]for i in o.output),tuple(self.v[i][1]for i in o.output)
   if not any(u):t=((F(0),F(1)),)
   elif tangent:
    # Cheap box bound already computed/cached in first route when used.
    if j in self.cache[False]:t=self.cache[False][j]
    else:t=self._raw_box(o,l,u);self.cache[False][j]=t
    if o.readout is not None and not any(not x and n for x,n in t):
     q,z=tangent_box(l,u,o.counts,o.readout)
     if compare_cancel(cmp,q,0,t,0)<0:t=q
   else:t=self._raw_box(o,l,u)
   C[j]=t;T.extend(t)
  return aggregate(T)
 def _raw_box(self,o,l,u):
  if not o.normalized:return terms((min(F(1),u[0]),),o.counts)
  if o.readout is None:L,U=l,u
  else:
   B=o.readout;L=tuple(sum((a*b[y]for a,b in zip(l,B)),F(0))for y in range(len(o.counts)));U=tuple(sum((a*b[y]for a,b in zip(u,B)),F(0))for y in range(len(o.counts)))
  return terms(box_law(L,U,o.counts),o.counts)

class AdditiveFee:
 """Actual private bytes per alternative + shared header. Only use if
 code actually decomposes. Otherwise provide exact complete fee and
 conservative partial lower (including common code) via own callback."""
 def __init__(self,base,rows):
  self.base=base;self.rows=tuple(tuple(x)for x in rows)
  if not isinstance(base,int)or base<0 or any(not isinstance(x,int)or x<0 for r in self.rows for x in r):raise ValueError('wire fee')
 def lower(self,a):return self.base+sum(min(r)if x is None else r[x]for x,r in zip(a,self.rows))
 def actual(self,a):assert all(x is not None for x in a);return self.lower(a)

@dataclass
class Result:
 status:str
 assignment:tuple|None
 terms:tuple
 fee:int
 nodes:int
 leaves:int
 pruned:int
 root_bound:tuple|None
 root_fee:int
 work:dict

def search(C,Fee,incumbent_terms,incumbent_fee,wire_cap,deadline=float('inf'),limits=None,cmp=None,old=None,tangent=True):
 """Exact finite menu optimizer of direct old-posterior score minus
 full actual wire. All complete arms evaluated or certified excluded.
 Strict acceptance; old may be outside menu, unchanged fallback.
 Root bound retained on incomplete search (coarse but certified).
 Named circuit/comparator caps, not total wall/limbs."""
 if isinstance(Fee,AdditiveFee):assert tuple(map(len,Fee.rows))==C.arity
 cmp=cmp if cmp is not None else ExactCompare();m=Meter(limits);best=tuple(incumbent_terms);fee=incumbent_fee;choice=None
 root=None;rf=Fee.lower((None,)*len(C.arity));nodes=leaves=pruned=0;status='complete'
 try:
  S=BoxState(C,m,deadline);W=C.stakes(m,deadline);order=tuple(sorted(range(len(W)),key=lambda i:(-W[i]/C.arity[i],i)))
  # DFS recursive finite dimension; caller cap/outer recursion limit.
  # Branch ordering heuristic only, not a pruning premise.
  def visit(d):
   nonlocal best,fee,choice,nodes,leaves,pruned,root
   if perf_counter()>=deadline:raise Refused('deadline')
   m.add('branch_nodes');nodes+=1;f=Fee.lower(tuple(S.a))
   if f>wire_cap:pruned+=1;return
   if d==len(order):
    leaves+=1;t=S.actual()
    if t is None:return
    g=Fee.actual(tuple(S.a));assert g>=f
    if g<=wire_cap and compare_cancel(cmp,t,g,best,fee)>0:best=t;fee=g;choice=tuple(S.a)
    return
   t=S.upper(cmp,False)
   if d==0:root=t
   if compare_cancel(cmp,t,f,best,fee)<=0:pruned+=1;return
   if tangent:
    u=S.upper(cmp,True)
    if compare_cancel(cmp,u,f,t,f)<0:t=u
    if d==0:root=t
    if cmp(t,f,best,fee)<=0:pruned+=1;return
   v=order[d];V=list(range(C.arity[v]));V.sort(key=lambda x:(0 if old is not None and x==old[v] else 1,x))
   for x in V:
    token=S.push(v,x);visit(d+1);S.pop(token)
  visit(0)
 except (Refused,Cap,RecursionError):status='unresolved resource/deadline'
 return Result(status,choice,best,fee,nodes,leaves,pruned,root,rf,dict(m.count))
