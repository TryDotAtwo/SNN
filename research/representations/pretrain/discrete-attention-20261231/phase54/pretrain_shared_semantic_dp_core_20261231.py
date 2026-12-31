"""Exact collapsed shared semantic-operation law (Dirichlet process).
Hard output constraints on an implicit finite function space. CRP
constraint clusters and projected Dirichlet count mixtures, bidirectional
lossless switching (with prior conditional refinement), no corpus."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from functools import lru_cache
from math import prod,comb,factorial
from dataclasses import dataclass

Z=F(0);O=F(1)
class Refuse(Exception):pass
def add(D,k,v):
 if v:D[k]+=v
def join(a,b):
 A=dict(a)
 for i,x in b:
  if i in A and A[i]!=x:return None
  A[i]=x
 return tuple(sorted(A.items()))
def rising(x,n):return prod((x+i for i in range(n)),start=O)
def comps(n,k):
 if k==1:yield (n,);return
 if k<1:raise ValueError("positive cells")
 for a in range(n+1):
  for b in comps(n-a,k-1):yield (a,*b)
def multinomial(n,C):
 z=1
 for c in C:z*=comb(n,c);n-=c
 return z
@lru_cache(None)
def partcount(n):
 # Counts unlabeled size-histogram states (ordinary partitions).
 a=[1]+[0]*n
 for s in range(1,n+1):
  for i in range(s,n+1):a[i]+=a[i-s]
 return a[n]
def partitions(n,minsize=1):
 # Unique nondecreasing size list, later run-compress.
 if not n:yield ();return
 for s in range(minsize,n+1):
  for r in partitions(n-s,s):yield (s,*r)
def ewens(n,a):
 if n==0:yield (),O;return
 d=rising(a,n)
 for s in partitions(n):
  C=tuple(Counter(s).items())
  p=F(factorial(n),1)/d*prod((F(1,factorial(m))*F(a,k)**m for k,m in C),start=O)
  yield C,p

class ProductBase:
 """Implicit Cartesian prior, no list of full functions. Coordinate
 values may be arbitrary hashable sortable labels, actual function
 space equality is full coordinate identity."""
 def __init__(self,rows):
  self.rows=tuple({v:F(p)for v,p in r.items()}for r in rows);self.D=len(self.rows);self.log=Counter();self._mass={}
  if not self.rows or any(not r or any(p<=0 for p in r.values())or sum(r.values(),Z)!=1 for r in self.rows):raise ValueError("proper prior")
 def mass(self,S):
  if S is None:return Z
  if S not in self._mass:
   if tuple(sorted(dict(S).items()))!=S or any(not 0<=i<self.D for i,v in S):raise ValueError("canonical constraint")
   self._mass[S]=prod((self.rows[i].get(v,Z)for i,v in S),start=O);self.log["mass_coordinates"]+=len(S);self.log["mass_queries"]+=1
  return self._mass[S]
 def count(self,S=()):
  if not self.mass(S):return 0
  J=set(i for i,v in S)
  return prod(len(r)for i,r in enumerate(self.rows)if i not in J)
 def projection_size(self,J):
  return prod(len(self.rows[i])for i in J)
 def projection(self,J,cap=None):
  J=tuple(J);n=self.projection_size(J)
  if cap is not None and n>cap:raise Refuse("projected prior class cap")
  R=tuple(tuple(zip(J,x))for x in product(*(tuple(sorted(self.rows[i]))for i in J)))
  self.log["projected_classes_materialized"]+=len(R);return R

class FiniteBase:
 """Arbitrary correlated semantic prior, explicit support comparator."""
 def __init__(self,P):
  self.P=dict(P);self.D=len(next(iter(P)));self.log=Counter();self._mass={};self._count={};self._proj={}
  if any(len(v)!=self.D or F(p)<=0 for v,p in P.items())or sum(P.values(),Z)!=1:raise ValueError("proper prior")
 def matches(self,f,S):return all(f[i]==v for i,v in S)
 def mass(self,S):
  if S is None:return Z
  if S not in self._mass:
   if tuple(sorted(dict(S).items()))!=S or any(not 0<=i<self.D for i,v in S):raise ValueError("constraint")
   Q=tuple(p for f,p in self.P.items()if self.matches(f,S));self.log["mass_support_tests"]+=len(self.P);self._mass[S]=sum(Q,Z);self._count[S]=len(Q)
  return self._mass[S]
 def count(self,S=()):
  self.mass(S);return self._count[S]
 def _projection(self,J):
  if J not in self._proj:
   self._proj[J]=tuple(sorted(set(tuple((i,f[i])for i in J)for f in self.P)));self.log["projection_support_tests"]+=len(self.P)
  return self._proj[J]
 def projection_size(self,J):return len(self._projection(tuple(J)))
 def projection(self,J,cap=None):
  R=self._projection(tuple(J))
  if cap is not None and len(R)>cap:raise Refuse("projected prior class cap")
  return R

@dataclass(frozen=True)
class Charts:
 n:int
 rows:tuple # each (end,nonnegative relative factor,constraint or None)
 def __post_init__(self):
  if self.n!=len(self.rows):raise ValueError("chart")
  for u,R in enumerate(self.rows):
   for v,c,S in R:
    if not u<v<=self.n or c<0:raise ValueError("forward DAG")
 def coords(self):return {i for E in self.rows for v,c,S in E if S is not None and c for i,x in S}
 def envelope(self):
  b=[Z]*(self.n+1);b[-1]=O
  for u in range(self.n-1,-1,-1):
   b[u]=sum((c*b[v]for v,c,S in self.rows[u]),Z)
  return tuple(b)

class Cluster:
 """Unlabeled latent table-cluster signatures. A bucket (partial
 constraint, size, multiplicity) denotes independent cluster base
 draws with same conditional law. Singleton semantic classes may
 pool total size across same signature, not general partial sets."""
 def __init__(self,H,alpha):
  self.H=H;self.a=F(alpha);self.log=Counter();self.cache={}
  if self.a<=0:raise ValueError("alpha")
 def canonical(self,C):
  M=Counter();fixed=Counter()
  for S,n,m in C:
   if not m:continue
   if n<1 or m<1 or not self.H.mass(S):raise ValueError("cluster")
   if self.H.count(S)==1:fixed[S]+=n*m
   else:M[S,n]+=m
  for S,n in fixed.items():M[S,n]+=1
  return tuple((S,n,m)for (S,n),m in sorted(M.items())if m)
 def n(self,state):return sum(n*m for S,n,m in state)
 def step(self,state,C):
  if C is None or C==():return ((state,O),)
  if not self.H.mass(C):return ()
  key=state,C
  if key in self.cache:self.log["cache_hits"]+=1;return self.cache[key]
  H=self.H;den=self.a+self.n(state);R=defaultdict(F)
  def insert(c,k,u,s):
   M=list(state)
   if k is not None:
    S,n,m=M.pop(k)
    if m>1:M.append((S,n,m-1))
   M.append((u,s,1));add(R,self.canonical(M),c)
  insert(self.a*H.mass(C)/den,None,C,1);self.log["new_terms"]+=1
  for j,(S,n,m)in enumerate(state):
   U=join(S,C);p=H.mass(U);self.log["join_tests"]+=1
   if p:insert(F(n*m,1)*p/(den*H.mass(S)),j,U,n+1);self.log["join_terms"]+=1
  A=tuple(R.items());self.cache[key]=A;return A

class Counts:
 """Latent categorical count mixture on a concrete observable
 partition, using DP pushforward prior. Future newly visible
 classes require prior-conditional refinement, not arbitrary split."""
 def __init__(self,H,alpha,J=(),class_cap=None):
  self.H=H;self.a=F(alpha);self.J=tuple(sorted(J));self.log=Counter();self.cache={}
  if len(set(self.J))!=len(self.J)or self.a<=0:raise ValueError("partition")
  self.classes=H.projection(self.J,class_cap);self.mass=tuple(self.a*H.mass(S)for S in self.classes)
  if sum(self.mass,Z)!=self.a or not all(x>0 for x in self.mass):raise ValueError("partition")
  self.zero=(0,)*len(self.classes)
 def step(self,state,C):
  if C is None or C==():return ((state,O),)
  if not set(i for i,v in C)<=set(self.J):raise ValueError("refine before observing")
  key=state,C
  if key in self.cache:self.log["cache_hits"]+=1;return self.cache[key]
  den=self.a+sum(state);A=[]
  for j,S in enumerate(self.classes):
   self.log["class_tests"]+=1
   if join(S,C) is not None:
    q=list(state);q[j]+=1;A.append((tuple(q),(self.mass[j]+state[j])/den));self.log["count_terms"]+=1
  self.cache[key]=tuple(A);return self.cache[key]

def forward(X,prior,backend,state_cap=None,*,bounded=False):
 """Positive chronological DP. Logical pending-state cap, NOT physical
 RSS; refusal leaves input state untouched. Optional interval only
 (discarded states NEVER accepted as exact posterior)."""
 if any(p<0 for p in prior.values()):raise ValueError('positive prior weights')
 A=[defaultdict(F)for _ in range(X.n+1)];A[0].update(prior);live=len(prior);L=Counter();L["peak_pending_states"]=live;lost=Z;b=X.envelope()if bounded else None
 if state_cap is not None and live>state_cap:raise Refuse("initial state cap")
 for u,E in enumerate(X.rows):
  U=A[u];A[u]=None;live-=len(U);L["source_states"]+=len(U)
  for state,p in U.items():
   for v,c,S in E:
    if not c:continue
    for new,r in backend.step(state,S):
     w=p*c*r;L["forward_terms"]+=1
     if not w:continue
     if new not in A[v]:
      if state_cap is not None and live>=state_cap:
       if not bounded:raise Refuse("pending posterior state cap")
       lost+=w*b[v];L["omitted_terms"]+=1;continue
      live+=1;L["peak_pending_states"]=max(live,L["peak_pending_states"])
     A[v][new]+=w
 lo=sum(A[-1].values(),Z);hi=lo+lost
 return dict(A[-1]),(lo,hi),dict(L)

def dm(n,a):
 if n==0:yield (0,)*len(a),O;return
 z=rising(sum(a,Z),n)
 for C in comps(n,len(a)):
  p=F(multinomial(n,C),1)*prod((rising(b,c)for b,c in zip(a,C)),start=O)/z
  if p:yield C,p

def refine_plan(old,newJ,prior,class_cap=None,state_cap=None):
 J=tuple(sorted(newJ));H=old.H
 if not set(old.J)<=set(J):raise ValueError("monotone refinement")
 nc=H.projection_size(J)
 if class_cap is not None and nc>class_cap:return None,dict(classes=nc,reason="class cap")
 new=Counts(H,old.a,J,class_cap);G=[[]for _ in old.classes];ix={S:i for i,S in enumerate(old.classes)};J0=set(old.J)
 for i,S in enumerate(new.classes):G[ix[tuple((j,v)for j,v in S if j in J0)]].append(i)
 total=sum(prod(comb(n+len(R)-1,len(R)-1)for n,R in zip(C,G))for C in prior)
 L=dict(classes=nc,expansion_records=total)
 if state_cap is not None and total>state_cap:L["reason"]="refinement expansion cap";return None,L
 return (new,tuple(tuple(r)for r in G)),L

def refine(old,prior,newJ,class_cap=None,state_cap=None,plan=None):
 if plan is None:plan,L=refine_plan(old,newJ,prior,class_cap,state_cap)
 else:L={}
 if plan is None:raise Refuse(L.get("reason","refine"))
 new,G=plan;R=defaultdict(F);D={}
 for C,w in prior.items():
  Ax=[(new.zero,w)]
  for n,ix in zip(C,G):
   if not n:continue
   k=n,tuple(new.mass[j]for j in ix)
   if k not in D:D[k]=tuple(dm(*k))
   T=[]
   for row,p in Ax:
    for q,v in D[k]:
     a=list(row)
     for j,x in zip(ix,q):a[j]=x
     T.append((tuple(a),p*v))
   Ax=T
  for row,p in Ax:add(R,row,p)
 if sum(R.values(),Z)!=sum(prior.values(),Z):raise AssertionError("refinement mass")
 return new,dict(R),dict(L,states=len(R),dm_laws=len(D))

def count_cluster_plan(old,prior,state_cap=None):
 # Exact number of unmerged result records of conditional partitions;
 # cheap necessary lower bound avoids O(n^2) for already impossible.
 n=0
 for C in prior:
  w=1
  for S,c in zip(old.classes,C):
   if c and old.H.count(S)>1:
    if state_cap is not None and n+w*(c//2+1)>state_cap:return None
    w*=partcount(c)
    if state_cap is not None and n+w>state_cap:return None
  n+=w
  if state_cap is not None and n>state_cap:return None
 return n
def count_to_cluster(old,prior,state_cap=None):
 work=count_cluster_plan(old,prior,state_cap)
 if work is None:raise Refuse("partition expansion cap")
 B=Cluster(old.H,old.a);R=defaultdict(F);D={}
 for C,w in prior.items():
  A=[((),w)]
  for S,n,a in zip(old.classes,C,old.mass):
   if not n:continue
   k=n,a
   if old.H.count(S)==1:Q=((((n,1),),O),)
   else:
    if k not in D:D[k]=tuple(ewens(n,a))
    Q=D[k]
   A=[(s+tuple((S,z,m)for z,m in v),p*r)for s,p in A for v,r in Q]
  for s,p in A:add(R,B.canonical(s),p)
 if sum(R.values(),Z)!=sum(prior.values(),Z):raise AssertionError("cluster conversion")
 return B,dict(R),dict(expansion_records=work,states=len(R),conditional_partition_laws=len(D))

def cluster_count_plan(old,prior,J,class_cap=None,state_cap=None):
 J=tuple(sorted(J));H=old.H;nc=H.projection_size(J)
 if any(any(i not in J for i,v in S)for state in prior for S,n,m in state):raise ValueError("projection drops observed constraints")
 if class_cap is not None and nc>class_cap:return None,dict(classes=nc,reason="class cap")
 new=Counts(H,old.a,J,class_cap);M={}
 for state in prior:
  for S,n,m in state:
   if S not in M:
    M[S]=tuple((i,H.mass(U)/H.mass(S))for i,C in enumerate(new.classes)if (U:=join(S,C))is not None and H.mass(U))
    if sum((p for i,p in M[S]),Z)!=1:raise AssertionError("projection")
 total=sum(prod(comb(m+len(M[S])-1,len(M[S])-1)for S,n,m in state)for state in prior)
 L=dict(classes=nc,expansion_records=total,signature_projection_classes=sum(map(len,M.values())))
 if state_cap is not None and total>state_cap:L["reason"]="cluster conversion cap";return None,L
 return (new,M),L

def cluster_to_count(old,prior,J,class_cap=None,state_cap=None,plan=None):
 if plan is None:plan,L=cluster_count_plan(old,prior,J,class_cap,state_cap)
 else:L={}
 if plan is None:raise Refuse(L.get("reason","conversion"))
 new,M=plan;R=defaultdict(F)
 for state,w in prior.items():
  A=[(new.zero,w)]
  for S,n,m in state:
   Q=M[S];D=[]
   for C in comps(m,len(Q)):
    p=F(multinomial(m,C),1)*prod((q**c for (i,q),c in zip(Q,C)),start=O)
    D.append((C,p))
   T=defaultdict(F)
   for row,p in A:
    for C,q in D:
     r=list(row)
     for (i,v),z in zip(Q,C):r[i]+=n*z
     add(T,tuple(r),p*q)
   A=list(T.items())
  for row,p in A:add(R,row,p)
 if sum(R.values(),Z)!=sum(prior.values(),Z):raise AssertionError("count conversion")
 return new,dict(R),dict(L,states=len(R))
