"""Behavioral quotient of finite candidate compositional DAGs.
Global shared discrete parameters; deterministic exact node functions,
root observation factor (support/probability/complete effect).
Independent child product is a safe overapprox; repeated child aliases
tied. No raw corpus, no fixed grammar/arithmetic, no semantic equivalence
claim beyond declared observed objective. Source-only finite compiler.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter,OrderedDict
from itertools import product
from math import prod
from fractions import Fraction as F
from time import perf_counter
from heapq import heappush,heappop,heapify

class Refused(RuntimeError):pass
class Ledger:
 def __init__(self,*,deadline=None,work=None,records=None,coeffs=None):
  self.deadline=deadline;self.work_cap=work;self.record_cap=records;self.coeff_cap=coeffs;self.count=Counter();self.max_records=0;self.max_coeffs=0
 def tick(self,k,n=1):
  if self.deadline is not None and perf_counter()>=self.deadline:raise Refused('deadline')
  self.count[k]+=n;self.count['total_work']+=n
  if self.work_cap is not None and self.count['total_work']>self.work_cap:raise Refused('named total work')
 def check(self,T,cells=None):
  n=len(T);self.max_records=max(self.max_records,n)
  if self.record_cap is not None and n>self.record_cap:raise Refused('individual table records')
  if cells is not None:
   self.max_coeffs=max(self.max_coeffs,cells)
   if self.coeff_cap is not None and cells>self.coeff_cap:raise Refused('individual factor coefficient cells')
 def report(self):return dict(work=dict(self.count),max_records=self.max_records,max_coeffs=self.max_coeffs)

@dataclass(frozen=True)
class Node:
 params:tuple # distinct global parameter indices
 args:tuple # earlier node indices; repeated slot means same actual value
 key:object # caller semantic function identity in hash-cons
 fn:object # fn(tuple parameter values, tuple actual child values) -> hashable
@dataclass(frozen=True)
class Observation:
 node:int
 fn:object # exact event measure; f(value) or f(param_values,value)
 params:tuple=() # global guard/observation parameter dependence
 def measure(self,p,v):return self.fn(p,v)if self.params else self.fn(v)
@dataclass(frozen=True)
class Restriction:
 scope:tuple # global original parameter ids
 allowed:frozenset # original index tuples allowed; all other false
@dataclass(frozen=True)
class CostFactor:
 scope:tuple
 fees:dict # exact/lower integer bytes per original scope tuple; missing invalid

class DAG:
 def __init__(self,domains):
  self.D=tuple(tuple(x)for x in domains)
  if any(not x or len(set(x))!=len(x)for x in self.D):raise ValueError('finite distinct parameter domains')
  self.N=[];self.bykey={}
 def node(self,key,params,args,fn):
  params=tuple(params);args=tuple(args)
  if len(set(params))!=len(params)or any(not 0<=p<len(self.D)for p in params)or any(not 0<=a<len(self.N)for a in args):raise ValueError('causal node ABI')
  k=(key,params,args)
  if k in self.bykey:return self.bykey[k]
  i=self.bykey[k]=len(self.N);self.N.append(Node(params,args,key,fn));return i
 def constant(self,value):return self.node(('literal',value),(),(),lambda p,a:value)
 def ancestors(self,roots):
  todo=list(roots);A=set()
  while todo:
   i=todo.pop()
   if i in A:continue
   if not 0<=i<len(self.N):raise ValueError('root node')
   A.add(i);todo.extend(self.N[i].args)
  return tuple(sorted(A))
 def direct(self,assignment,observations):
  a=tuple(assignment);observations=tuple(observations)
  if len(a)!=len(self.D)or any(not 0<=j<len(d)for j,d in zip(a,self.D)):raise ValueError('original assignment indices')
  p=tuple(d[j]for j,d in zip(a,self.D));V={}
  for i in self.ancestors(o.node for o in observations):
   n=self.N[i];V[i]=n.fn(tuple(p[j]for j in n.params),tuple(V[j]for j in n.args))
  return tuple(o.measure(tuple(p[j]for j in o.params),V[o.node])for o in observations)

def classes(S):
 H={};C=[];G=[]
 for i,s in enumerate(S):
  if s not in H:H[s]=len(G);G.append([])
  c=H[s];C.append(c);G[c].append(i)
 return tuple(C),tuple(tuple(g)for g in G)

def signatures(T,pos,size,outer_class,L):
 """Sparse context-indexed output class; absent combinations implicit
 but equality includes exact same presence pattern. Repeated aliases
 already in one coordinate. Preserve parent boundaries at caller."""
 C={};S=[[]for _ in range(size)]
 for key,v in T.items():
  L.tick('context_cells');q=key[:pos]+key[pos+1:]
  if q not in C:C[q]=len(C)
  S[key[pos]].append((C[q],outer_class[v]if outer_class is not None else v))
 R=[]
 for a in S:
  L.tick('signature_sort_items',len(a));R.append(tuple(sorted(a)))
 return tuple(R)

class Quotient:
 def __init__(self,D,observations,*,restrictions=(),code_factors=(),locked=(),ledger=None,route='auto'):
  self.D=D;self.O=tuple(observations);self.restrictions=tuple(restrictions);self.code_factors=tuple(code_factors);self.locked=set(locked)
  L=ledger or Ledger();t=perf_counter();D0=D.D;N=D.N
  if route not in('auto','context','assignment'):raise ValueError('forward route')
  self.A=D.ancestors(o.node for o in self.O);P=[[]for _ in N];byroot=defaultdict(list)
  for j,o in enumerate(self.O):
   if len(set(o.params))!=len(o.params)or any(not 0<=p<len(D0)for p in o.params):raise ValueError('observation parameter scope')
   byroot[o.node].append((j,o))
  for R in self.restrictions:
   if len(set(R.scope))!=len(R.scope)or any(not 0<=p<len(D0)for p in R.scope)or any(len(x)!=len(R.scope)or any(not 0<=a<len(D0[p])for p,a in zip(R.scope,x))for x in R.allowed):raise ValueError('global restriction')
   # Preserve original choices for any external nonlocal constraint. This
   # avoids claiming quotient code/validity when it distinguishes them.
   self.locked.update(R.scope)
  for R in self.code_factors:
   if len(set(R.scope))!=len(R.scope)or any(not 0<=p<len(D0)for p in R.scope)or any(len(x)!=len(R.scope)or any(not 0<=a<len(D0[p])for p,a in zip(R.scope,x))or type(c)!=int or c<0 for x,c in R.fees.items()):raise ValueError('factorized code scope/fees')
   self.locked.update(R.scope)
  if any(not 0<=p<len(D0)for p in self.locked):raise ValueError('locked parameter')
  V={};T={};U={};deps={};forward=0;routes=Counter();context_upper=0
  for i in self.A:
   n=N[i];u=U[i]=tuple(dict.fromkeys(n.args))
   for c in u:P[c].append(i)
   dep=deps[i]=tuple(sorted(set(n.params).union(*(set(deps[c])for c in u))))
   Cn=prod(len(D0[p])for p in n.params)*prod(len(V[c])for c in u)
   An=prod(len(D0[p])for p in dep);context_upper+=Cn;Z={};A=[];table={}
   anc=None;kind=route
   if route=='auto':
    kind='context'
    # Projected assignments reduce expensive exact operation evaluations
    # and impossible shared-parameter combinations. Choose on a named
    # work upper incl ancestor lookups, or if value product cannot fit the
    # explicit record cap while projection can. No wall speed guarantee.
    if An<Cn:
     anc=D.ancestors(u);L.tick('route_ancestor_records',len(anc))
     if An*(len(anc)+2)<Cn or L.record_cap is not None and Cn>L.record_cap>=An:kind='assignment'
   routes[kind]+=1
   def call(k):
    if k in table:return
    L.tick('exact_node_calls');npar=len(n.params)
    p=tuple(D0[q][a]for q,a in zip(n.params,k[:npar]))
    c=dict(zip(u,k[npar:]));v=n.fn(p,tuple(V[j][c[j]]for j in n.args))
    if v not in Z:Z[v]=len(A);A.append(v)
    table[k]=Z[v];L.check(table)
   if kind=='context':
    dims=[range(len(D0[p]))for p in n.params]+[range(len(V[c]))for c in u]
    for k in product(*dims):call(k)
   else:
    if anc is None:anc=D.ancestors(u);L.tick('route_ancestor_records',len(anc))
    for a in product(*(range(len(D0[p]))for p in dep)):
     L.tick('projected_assignments');p=dict(zip(dep,a));v={}
     for j in anc:
      L.tick('projected_lookup');z=N[j]
      v[j]=T[j][tuple(p[k]for k in z.params)+tuple(v[k]for k in U[j])]
     call(tuple(p[k]for k in n.params)+tuple(v[k]for k in u))
   V[i]=tuple(A);T[i]=table;forward+=len(table)
  # Backward finite-context quotient on overapprox reachable values.
  C={};G={};root_measures=[None]*len(self.O)
  for i in reversed(self.A):
   s=[[]for v in V[i]]
   Ovals={}
   for j,o in byroot[i]:
    Y={};S=[[]for _ in V[i]]
    for a in product(*(range(len(D0[p]))for p in o.params)):
     p=tuple(D0[q][x]for q,x in zip(o.params,a))
     for k,v in enumerate(V[i]):
      L.tick('observation_calls');y=o.measure(p,v);Y[a+(k,)]=y;S[k].append(y);L.check(Y)
    Ovals[j]=Y
    for a,b in zip(s,S):a.append(tuple(b))
   for parent in P[i]:
    n=N[parent];pos=len(n.params)+U[parent].index(i)
    Q=signatures(T[parent],pos,len(V[i]),C[parent],L)
    for a,b in zip(s,Q):a.append(b)
   C[i],G[i]=classes(tuple(map(tuple,s)))
   for j,o in byroot[i]:
    R={}
    for a,b in Ovals[j].items():
     k=a[:-1]+(C[i][a[-1]],)
     if k in R and R[k]!=b:raise ArithmeticError('observation value quotient')
     R[k]=b
    root_measures[j]=R;L.check(R)
  Q0={}
  for i in self.A:
   n=N[i];u=U[i];q={}
   for a,b in T[i].items():
    L.tick('value_quotient_rows');k=a[:len(n.params)]+tuple(C[j][x]for j,x in zip(u,a[len(n.params):]));y=C[i][b]
    if k in q and q[k]!=y:raise ArithmeticError('noncongruent value quotient')
    q[k]=y
   Q0[i]=q;L.check(q)
  # Whole-use parameter equivalence across every local table context;
  # external nonlocal code/validity scopes may lock original domain.
  QP=[];GP=[]
  for j,d in enumerate(D0):
   if j in self.locked:QP.append(tuple(range(len(d))));GP.append(tuple((i,)for i in range(len(d))));continue
   s=[[]for v in d]
   for i in self.A:
    L.tick('param_node_scan');n=N[i]
    if j not in n.params:continue
    R=signatures(Q0[i],n.params.index(j),len(d),None,L)
    for a,b in zip(s,R):a.append(b)
   for o,T0 in zip(self.O,root_measures):
    L.tick('param_observation_scan')
    if j in o.params:
     R=signatures(T0,o.params.index(j),len(d),None,L)
     for a,b in zip(s,R):a.append(b)
   c,g=classes(tuple(map(tuple,s)));QP.append(c);GP.append(g)
  Q={}
  for i in self.A:
   n=N[i];q={}
   for a,b in Q0[i].items():
    L.tick('param_quotient_rows');k=tuple(QP[j][x]for j,x in zip(n.params,a[:len(n.params)]))+a[len(n.params):]
    if k in q and q[k]!=b:raise ArithmeticError('noncongruent parameter quotient')
    q[k]=b
   Q[i]=q;L.check(q)
  OQ=[]
  for o,T0 in zip(self.O,root_measures):
   R={}
   for a,b in T0.items():
    k=tuple(QP[p][x]for p,x in zip(o.params,a[:-1]))+(a[-1],)
    if k in R and R[k]!=b:raise ArithmeticError('observation parameter quotient')
    R[k]=b
   OQ.append(R);L.check(R)
  self.U=U;self.C=C;self.G=G;self.QP=tuple(QP);self.GP=tuple(GP);self.Q=Q;self.M=tuple(OQ)
  self.dims={j:len(g)for j,g in enumerate(GP)};self.dims.update({len(D0)+i:len(G[i])for i in self.A})
  self.meta=dict(active_nodes=len(self.A),forward_rows=forward,context_product_upper=context_upper,forward_routes=dict(routes),forward_values=sum(map(len,V.values())),value_classes=sum(map(len,G.values())),value_quotient_rows=sum(map(len,Q0.values())),final_rows=sum(map(len,Q.values())),observation_factor_rows=sum(map(len,OQ)),
   original_param_sizes=tuple(map(len,D0)),param_class_sizes=tuple(map(len,GP)),locked=tuple(sorted(self.locked)),seconds=perf_counter()-t,ledger=L.report())
 def allowed(self,a):
  return all(tuple(a[j]for j in r.scope)in r.allowed for r in self.restrictions)and all(tuple(a[j]for j in r.scope)in r.fees for r in self.code_factors)
 def evaluate(self,a,*,original=True):
  a=tuple(a)
  if original:
   if len(a)!=len(self.QP)or any(not 0<=v<len(q)for q,v in zip(self.QP,a)):raise ValueError('original assignment')
   if not self.allowed(a):return None
   a=tuple(q[v]for q,v in zip(self.QP,a))
  else:
   if len(a)!=len(self.GP)or any(not 0<=v<len(g)for g,v in zip(self.GP,a)):raise ValueError('class assignment')
   if not self.allowed(a):return None
  V={}
  for i in self.A:
   n=self.D.N[i];V[i]=self.Q[i][tuple(a[j]for j in n.params)+tuple(V[c]for c in self.U[i])]
  return tuple(m[tuple(a[p]for p in o.params)+(V[o.node],)]for o,m in zip(self.O,self.M))
 def factors(self,one,L):
  A=[];p=len(self.GP)
  for i in self.A:
   n=self.D.N[i];scope=n.params+tuple(p+c for c in self.U[i])+(p+i,)
   T={}
   for k,v in self.Q[i].items():
    L.tick('initial_factor_rows');T[k+(v,)]=one;L.check(T)
   A.append(Factor(scope,T))
  for R in self.restrictions:
   T={}
   for k in R.allowed:L.tick('initial_constraint_rows');T[k]=one;L.check(T)
   A.append(Factor(R.scope,T))
  return A
 def parameter_costs(self,costs):
  if costs is None:costs=tuple((0,)*len(d)for d in self.D.D)
  C=tuple(tuple(q)for q in costs)
  if len(C)!=len(self.GP)or any(len(a)!=len(d)or any(type(x)!=int or x<0 for x in a)for a,d in zip(C,self.D.D)):raise ValueError('separable actual costs or lower bound')
  return C
 def masks(self,allowed):
  if allowed is None:return tuple(frozenset(range(len(d)))for d in self.D.D)
  M=tuple(frozenset(q)for q in allowed)
  if len(M)!=len(self.GP)or any(any(type(x)!=int or not 0<=x<len(d)for x in a)for a,d in zip(M,self.D.D)):raise ValueError('original parameter branch mask')
  return M
 def representatives(self,C,M,j,g):
  R={}
  for i,v in enumerate(g):
   a=tuple(x for x in v if x in M[j])
   if a:R[i]=min(a,key=lambda x:(C[j][x],x))
  return R
 def max_reward(self,rewards,*,costs=None,price=1,base_fee=0,ledger=None,accept=None,allowed=None):
  """Certified max additive upper over all declared candidates (e.g.
  Doob tariff support). Exact if rewards actual additive objective.
  costs + declared code_factors must be actual fee decomposition or valid lower. Nonadditive
  unknown codec => safe zero/constant lower, exact wire replay separate.
  """
  C=self.parameter_costs(costs);M=self.masks(allowed);L=ledger or Ledger();R=tuple(rewards)
  if len(R)!=len(self.O)or accept is not None and len(accept)!=len(self.O)or price<0 or base_fee<0:raise ValueError('reward/fee scope')
  A=[];p=len(self.GP);upper=-price*base_fee
  choose=[]
  for j,g in enumerate(self.GP):
   rep=self.representatives(C,M,j,g);choose.append(rep)
   z={i:-price*C[j][x]for i,x in rep.items()}
   if not z:return dict(status='infeasible branch',upper=None)
   upper+=max(z.values());A.append(Factor((j,),{(i,):v for i,v in z.items()}))
  for c in self.code_factors:
   if not c.fees:return dict(status='infeasible code scope',upper=None)
   upper-=price*min(c.fees.values());A.append(Factor(c.scope,{k:-price*v for k,v in c.fees.items()}))
  for j,(o,m,r)in enumerate(zip(self.O,self.M,R)):
   v={ k:r(x) for k,x in m.items()if accept is None or accept[j](x)}
   if not v:return dict(status='infeasible observed constraint',upper=None)
   upper+=max(v.values());A.append(Factor(o.params+(p+o.node,),v))
  try:
   L.tick('initial_objective_rows',sum(len(f.T)for f in A));A=self.factors(0,L)+A
   v,a,meta=eliminate(A,self.dims,MaxPlus(),L,trace=True)
   if v is None:return dict(status='infeasible',upper=None,ledger=meta)
   b=tuple(choose[j][a[j]]for j in range(p));assert self.allowed(b)
   return dict(status='exact quotient maximum',upper=v-price*base_fee,assignment=b,ledger=meta,observations=self.evaluate(b))
  except Refused as e:return dict(status='unresolved resource',upper=upper,reason=str(e),ledger=L.report())
 def max_likelihood(self,*,costs=None,base_fee=0,ledger=None,allowed=None):
  """Exact maximum product of declared independent observed factors
  times 2^(-8 actual separable bytes). Not a continuous raw renewal score.
  """
  if type(base_fee)!=int or base_fee<0:raise ValueError('base fee')
  C=self.parameter_costs(costs);M=self.masks(allowed);L=ledger or Ledger();p=len(self.GP);A=[];choose=[];U=F(1,1<<(8*base_fee))
  for j,g in enumerate(self.GP):
   rep=self.representatives(C,M,j,g);choose.append(rep);z={i:F(1,1<<(8*C[j][x]))for i,x in rep.items()}
   if not z:return dict(status='zero support',upper=F(0))
   U*=max(z.values());A.append(Factor((j,),{(i,):v for i,v in z.items()}))
  for c in self.code_factors:
   if not c.fees:return dict(status='zero support',upper=F(0))
   U*=F(1,1<<(8*min(c.fees.values())));A.append(Factor(c.scope,{k:F(1,1<<(8*v))for k,v in c.fees.items()}))
  for o,m in zip(self.O,self.M):
   q={k:F(x)for k,x in m.items()}
   if any(not 0<=x<=1 for x in q.values()):raise ValueError('proper observation probability')
   U*=max(q.values());A.append(Factor(o.params+(p+o.node,),{k:x for k,x in q.items()if x}))
  try:
   L.tick('initial_objective_rows',sum(len(f.T)for f in A));A=self.factors(F(1),L)+A
   v,a,meta=eliminate(A,self.dims,MaxTimes(),L,trace=True)
   if v is None:return dict(status='zero support',upper=F(0),ledger=meta)
   b=tuple(choose[j][a[j]]for j in range(p));assert self.allowed(b)
   return dict(status='exact quotient maximum',upper=v/F(1<<(8*base_fee)),assignment=b,ledger=meta,observations=self.evaluate(b))
  except Refused as e:return dict(status='unresolved resource',upper=U,reason=str(e),ledger=L.report())
 def count_budget(self,cap,*,costs=None,base_fee=0,accept=None,ledger=None,allowed=None):
  """Exact counts of ORIGINAL parameter assignments by additive total
  bytes, not number of behavior classes. All-equivalent choices retained.
  Code factors exact local fee decomposition required for actual budget.
  Lower costs would count an optimistic larger set, not exact physical budget.
  """
  if type(cap)!=int or cap<0 or type(base_fee)!=int or base_fee<0 or accept is not None and len(accept)!=len(self.O):raise ValueError('wire budget')
  if cap<base_fee:return dict(status='complete',counts={})
  C=self.parameter_costs(costs);M=self.masks(allowed);L=ledger or Ledger();p=len(self.GP);R=Poly(cap-base_fee);A=[]
  for j,g in enumerate(self.GP):
   z={}
   for i,v in enumerate(g):
    q=Counter(C[j][x]for x in v if x in M[j] and C[j][x]<=cap-base_fee)
    if q:z[(i,)]=dict(q)
   A.append(Factor((j,),z))
  for c in self.code_factors:A.append(Factor(c.scope,{k:{v:1}for k,v in c.fees.items()if v<=cap-base_fee}))
  for j,(o,m)in enumerate(zip(self.O,self.M)):
   f=bool if accept is None else accept[j]
   A.append(Factor(o.params+(p+o.node,),{k:{0:1}for k,x in m.items()if f(x)}))
  try:
   L.tick('initial_objective_rows',sum(len(f.T)for f in A));A=self.factors({0:1},L)+A
   v,a,meta=eliminate(A,self.dims,R,L,trace=False)
   return dict(status='complete',counts={}if v is None else{base_fee+k:n for k,n in sorted(v.items())},ledger=meta)
  except Refused as e:return dict(status='unresolved resource',count_lower=0,count_upper=prod(map(len,M)),reason=str(e),ledger=L.report())

@dataclass
class Factor:
 scope:tuple
 T:dict
class MaxPlus:
 one=0
 def mul(self,a,b):return a+b
 def add(self,a,b):return max(a,b)
 def cells(self,x):return 1
 def better(self,a,b):return a>b
class MaxTimes:
 one=F(1)
 def mul(self,a,b):return a*b
 def add(self,a,b):return max(a,b)
 def cells(self,x):return 1
 def better(self,a,b):return a>b
class Poly:
 def __init__(self,cap):self.cap=cap;self.one={0:1}
 def mul(self,a,b,L=None):
  z=defaultdict(int)
  for i,x in a.items():
   for j,y in b.items():
    if L is not None:L.tick('polynomial_pairs')
    if i+j<=self.cap:z[i+j]+=x*y
    if L is not None and L.coeff_cap is not None and len(z)>L.coeff_cap:raise Refused('polynomial coefficient cells')
  return dict(z)
 def add(self,a,b,L=None):
  z=dict(a)
  for i,x in b.items():
   if L is not None:L.tick('polynomial_add_cells')
   z[i]=z.get(i,0)+x
  return z
 def cells(self,x):return len(x)

def join(A,B,S,L):
 scope=A.scope+tuple(i for i in B.scope if i not in A.scope)
 common=tuple(i for i in B.scope if i in A.scope);ia=tuple(A.scope.index(i)for i in common);ib=tuple(B.scope.index(i)for i in common);rest=tuple(i for i,x in enumerate(B.scope)if x not in A.scope)
 D=defaultdict(list)
 for q,v in B.T.items():
  L.tick('join_index_rows');D[tuple(q[i]for i in ib)].append((q,v))
 z={};cells=0
 for p,u in A.T.items():
  L.tick('join_probe_rows')
  for q,v in D.get(tuple(p[i]for i in ia),()):
   L.tick('join_pairs');k=p+tuple(q[i]for i in rest);w=S.mul(u,v,L)if isinstance(S,Poly)else S.mul(u,v)
   if isinstance(S,Poly)and not w:continue
   if k in z:raise ArithmeticError('nonunique factor union row')
   z[k]=w;cells+=S.cells(w);L.check(z,cells)
 return Factor(scope,z)
def reduce_var(A,v,S,L,trace):
 pos=A.scope.index(v);scope=A.scope[:pos]+A.scope[pos+1:];z={};back={};cells=0
 for a,w in A.T.items():
  L.tick('elimination_rows');k=a[:pos]+a[pos+1:]
  if k not in z:
   z[k]=w;cells+=S.cells(w)
   if trace:back[k]=a[pos]
  else:
   q=z[k];y=S.add(q,w,L)if isinstance(S,Poly)else S.add(q,w);cells+=S.cells(y)-S.cells(q);z[k]=y
   if trace and (S.better(w,q)or w==q and a[pos]<back[k]):back[k]=a[pos]
  L.check(z,cells)
 return Factor(scope,z),(scope,back)
def product_factors(A,S,L):
 A=list(A)
 if not A:return Factor((),{():S.one})
 while len(A)>1:
  A.sort(key=lambda x:(len(x.T),len(x.scope),x.scope));a,b=A[:2];A[:2]=[join(a,b,S,L)]
 return A[0]
def eliminate(A,dims,S,L,trace=False):
 # Incrementally maintain exact same weighted min induced-domain heuristic.
 # Only variables in an eliminated bucket have changed factor incidence.
 F0={};inc={v:set()for v in dims};serial=0;V=set(dims);order=[];backs={};width=0;dense=0
 def add_factor(f):
  nonlocal serial
  j=serial;serial+=1;F0[j]=f
  for v in f.scope:inc[v].add(j);L.tick('incidence_updates')
  return j
 for f in A:
  L.check(f.T,sum(S.cells(x)for x in f.T.values()))
  if not f.T:return None,None,dict(order=(),ledger=L.report())
  add_factor(f)
 def rank(v):
  J=set()
  for j in inc[v]:
   J.update(F0[j].scope);L.tick('order_scope_checks')
  return(prod(dims[j]for j in J),len(J),v)
 keys={};stamp=Counter();heap=[]
 def update(v):
  q=rank(v);stamp[v]+=1;keys[v]=q;heappush(heap,(q,stamp[v]));L.tick('order_heap_push')
 for v in V:update(v)
 while V:
  while True:
   q,k=heappop(heap);L.tick('order_heap_pop');v=q[2]
   if v in V and stamp[v]==k:break
  size,n,_=q;width=max(width,n);dense=max(dense,size);V.remove(v);order.append(v)
  idx=tuple(sorted(inc[v]));B=[F0[j]for j in idx]
  if not B:raise ValueError('every declared variable needs factor')
  J=set()
  for j in idx:
   f=F0.pop(j)
   for u in f.scope:inc[u].remove(j);J.add(u);L.tick('incidence_updates')
  T=product_factors(B,S,L);T,b=reduce_var(T,v,S,L,trace)
  if not T.T:return None,None,dict(order=order,width=width,dense_upper=dense,ledger=L.report())
  add_factor(T)
  if trace:backs[v]=b;L.tick('backpointer_rows',len(b[1]))
  for u in sorted(J&V):update(u)
  # Bound stale heap entries by live count; each rebuild amortized by
  # discarded entries. Not a model/data threshold.
  if V and len(heap)>2*len(V):
   heap=[(keys[u],stamp[u])for u in V];heapify(heap);L.tick('order_heap_rebuild',len(heap))
 T=product_factors(F0.values(),S,L)
 if T.scope:raise ArithmeticError('elimination incomplete')
 v=T.T.get((),None);x={}
 if trace and v is not None:
  for j in reversed(order):
   s,b=backs[j];x[j]=b[tuple(x[i]for i in s)]
 return v,x if trace else None,dict(order=order,width=width,dense_upper=dense,ledger=L.report())

def enumerate_fibers(Q,wire,*,budget=None,ledger=None,allowed=None,behavior_key=None):
 """Actual arbitrary codec price; one exact observed behavior evaluation per
 class assignment, actual wire per original variant when nonseparable.
 Preserve counts/minimum physical bytes; never claim observed equivalence
 means future semantic identity. Missing wire explicitly invalid (None).
 """
 if budget is not None and (type(budget)!=int or budget<0):raise ValueError('physical budget')
 L=ledger or Ledger();M=Q.masks(allowed);F0={};seen=admitted=invalid=coeff_cells=wire_bytes=max_wire=0;t=perf_counter()
 try:
  for a in product(*(range(len(x))for x in Q.GP)):
   L.tick('fiber_class_assignments')
   q=Q.evaluate(a,original=False)
   if q is None:continue
   if behavior_key is not None:q=behavior_key(q)
   for v in product(*(tuple(y for y in Q.GP[j][x]if y in M[j])for j,x in enumerate(a))):
    L.tick('actual_wire_calls');seen+=1
    w=wire(v)
    if w is None:invalid+=1;continue
    if type(w)!=bytes:raise ValueError('actual portable wire bytes')
    n=len(w);wire_bytes+=n;max_wire=max(max_wire,n)
    if budget is not None and n>budget:continue
    admitted+=1
    if q not in F0:F0[q]=dict(count=0,by_bytes=Counter(),best=None)
    f=F0[q];f['count']+=1
    if n not in f['by_bytes']:coeff_cells+=1
    f['by_bytes'][n]+=1
    k=(n,w,v)
    if f['best'] is None or k<f['best']:f['best']=k
    L.check(F0,coeff_cells)
  complete=True;reason=None
 except Refused as e:complete=False;reason=str(e)
 return F0,dict(complete=complete,reason=reason,original_wire_calls=seen,admitted=admitted,invalid=invalid,known_behavior_fibers=len(F0),wire_bytes_generated=wire_bytes,max_wire_bytes=max_wire,retained_best_wire_bytes=sum(f['best'][0]for f in F0.values()),seconds=perf_counter()-t,ledger=L.report())

class BehaviorCache:
 """Reuse an EXACT consumer function of observed behavior, not the
 candidate identity. For whole raw SIO key also needs fixed base, gate,
 raw framing and every active position incl empty, complete/censor event
 masses. Equal support alone permits upper reuse ONLY.
 """
 def __init__(self,entries=None):
  if entries is not None and (type(entries)!=int or entries<0):raise ValueError('cache entry cap')
  self.cap=entries;self.C=OrderedDict();self.hits=0;self.calls=0
 def get(self,context,behavior,fn):
  k=(context,behavior)
  if k in self.C:
   self.hits+=1;x=self.C.pop(k);self.C[k]=x;return x
  x=fn(behavior);self.calls+=1
  if self.cap!=0:
   self.C[k]=x
   if self.cap is not None and len(self.C)>self.cap:self.C.popitem(last=False)
  return x

def exact_fiber_select(F0,consumer,context,base_bytes,cache=None):
 """Exact full-score ratio consumer supplied as function of behavior.
 Test only exact rational ratios; directed raw intervals require external
 strict comparison. F0 minima exact only if fiber enumeration complete.
 """
 C=cache or BehaviorCache();best=None;seen=0
 if type(base_bytes)!=int or base_bytes<0:raise ValueError('base bytes')
 for behavior,f in F0.items():
  n,w,a=f['best'];q=F(C.get(context,behavior,consumer))
  if q<0:raise ValueError('nonnegative exact score ratio')
  v=q*F(1<<(8*(base_bytes-n)))if n<=base_bytes else q/F(1<<(8*(n-base_bytes)))
  k=(v,-n)
  if best is None or k>best[0]or k==best[0]and w<best[1]:best=(k,w,a,behavior,q)
  seen+=1
 return best,dict(fibers=seen,score_calls=C.calls,cache_hits=C.hits)
