"""Positive causal donor attention: projective calibration and exact
all-future additive residual/coarse positive state.
No learned feature acquisition, arbitrary raw-key provider external.
"""
from latent_frame import *
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict,deque

Z=F(0);O=F(1)
def uint(x):return isinstance(x,int)and not isinstance(x,bool)and x>=0
def vec(x,n=None):
 a=tuple(map(exact,x))
 if n is not None and len(a)!=n or any(v<0 for v in a):raise ValueError("nonnegative vector")
 return a
def pmf(x,n=None):
 a=vec(x,n)
 if sum(a)!=1:raise ValueError("proper distribution")
 return a
def plus(a,b):return tuple(x+y for x,y in zip(a,b))
def scale(a,w):return tuple(x*w for x in a)
def dot(a,b):return sum((x*y for x,y in zip(a,b)if x and y),Z)
def parallel(a,b):return a==scale(b,sum(a))
def law(B,r,J):
 a=plus(scale(B,r),J);s=sum(a)
 if s<=0:raise ValueError("reserve")
 return tuple(v/s for v in a)

def episode_probe(B,r,columns,weights):
 B=pmf(B);r=exact(r);C=tuple(vec(x,len(B))for x in columns);w=vec(weights,len(C))
 if r<=0:raise ValueError("reserve")
 s=(Z,)*len(B)
 for p,a in zip(w,C):s=plus(s,scale(a,p))
 return law(B,r,s)

def calibrated(B,N,oracle):
 """Recover J_i/r using only exact singleton 1/2 and an active
 anchor+neutral pair. If all offered donors neutral, magnitudes
 unobservable. Oracle counts vary independently in this same episode.
 """
 B=pmf(B)
 if not uint(N):raise ValueError("offers")
 def run(*items):
  n=[0]*N
  for i,w in items:n[i]+=w
  return pmf(oracle(tuple(n)),len(B))
 if run()!=B:raise ValueError("different empty reserve law")
 P=tuple(run((i,1))for i in range(N));V=[None]*N;probe_count=1+N
 active=[i for i,a in enumerate(P)if a!=B]
 if not active:return {"active":False,"ratios":None,"probe_count":probe_count}
 for i in active:
  a=P[i];b=run((i,2));probe_count+=1;k=next(j for j in range(len(B))if a[j]!=B[j])
  rho=(b[k]-B[k])/(a[k]-B[k])
  if not 1<rho<2:raise ValueError("not a positive reserve mixture")
  if any(b[j]-B[j]!=rho*(a[j]-B[j])for j in range(len(B))):raise ValueError("inconsistent doubling")
  m=(2-rho)/(2*(rho-1));v=tuple((1+m)*p-q for p,q in zip(a,B))
  if min(v)<0 or sum(v)!=m:raise ValueError("invalid recovered mass")
  V[i]=v
 h=active[0];a=P[h];k=next(j for j in range(len(B))if a[j]!=B[j]);m=sum(V[h])
 for i,p in enumerate(P):
  if i in active:continue
  b=run((h,1),(i,1));probe_count+=1;rho=(b[k]-B[k])/(a[k]-B[k])
  if not 0<rho<=1:raise ValueError("invalid neutral dilution")
  if any(b[j]-B[j]!=rho*(a[j]-B[j])for j in range(len(B))):raise ValueError("inconsistent dilution")
  v=(1+m)*(1/rho-1);V[i]=scale(B,v)
 return {"active":True,"ratios":tuple(V),"probe_count":probe_count}

def gauge(episodes,J,K):
 """Exact equivalence for all independently variable nonnegative
 integer multiplicities WITHIN each declared coavailable episode.
 Shared descriptor keys are actual same joint vectors across episodes.
 Separate reserve masses may differ but empty law B shared per episode.
 """
 N={};active=[];compat={};seen=defaultdict(list);neutral=defaultdict(list);witness=None
 for e,(B,r,s,keys) in enumerate(episodes):
  B=pmf(B);r=exact(r);s=exact(s);keys=tuple(keys)
  if r<=0 or s<=0 or len(set(keys))!=len(keys):raise ValueError("episode")
  A=tuple(vec(J[k],len(B))for k in keys);C=tuple(vec(K[k],len(B))for k in keys)
  act=any(not parallel(a,B)for a in A)
  if act:
   lam=s/r;active.append(e);N[e]=lam
   ok=all(c==scale(a,lam)for a,c in zip(A,C))
   for k,a in zip(keys,A):
    if any(a):seen[k].append(e)
  else:
   ok=all(parallel(c,B)for c in C)
   for k in keys:neutral[k].append(B)
  if not ok:
   # Same finite singleton/double/anchor-pair probes suffice.
   h=next((i for i,a in enumerate(A)if not parallel(a,B)),None);V=[(i,)for i in range(len(keys))]+[(i,i)for i in range(len(keys))]
   if h is not None:V.extend((h,i)for i in range(len(keys))if i!=h)
   for M in V:
    w=tuple(M.count(i)for i in range(len(keys)))
    p=episode_probe(B,r,A,w);q=episode_probe(B,s,C,w)
    if p!=q:witness=(e,w,p,q);break
   if witness is None:raise AssertionError("finite probe theorem")
   return {"equivalent":False,"witness":witness}
  compat[e]=act
 parent={e:e for e in active}
 def find(e):
  while parent[e]!=e:parent[e]=parent[parent[e]];e=parent[e]
  return e
 for V in seen.values():
  if V:
   a=V[0]
   for b in V[1:]:parent[find(b)]=find(a)
 C=defaultdict(list)
 for e in active:C[find(e)].append(e)
 for V in C.values():
  if len({N[e]for e in V})!=1:raise AssertionError("shared nonzero gauge")
 return {"equivalent":True,"active":tuple(active),"gauges":tuple((tuple(V),N[V[0]])for V in sorted(C.values())),"inactive":tuple(e for e in compat if not compat[e])}

def exact_mass_equal(B,r,S,T,added=()):
 """Pairwise projective witness via an admissible common add-on.
 Return no witness if all declared additions leave these projective
 rays equal. A pair of nonparallel add-ons suffices to calibrate."""
 B=pmf(B);r=exact(r);S=vec(S,len(B));T=vec(T,len(B))
 if r<=0:raise ValueError("reserve")
 P=law(B,r,S);Q=law(B,r,T)
 if P!=Q:return {"equal":False,"addition":None,"p":P,"q":Q}
 for i,a in enumerate(added):
  a=vec(a,len(B));p=law(B,r,plus(S,a));q=law(B,r,plus(T,a))
  if p!=q:return {"equal":False,"addition":i,"p":p,"q":q}
 return {"equal":True,"mass_equal":S==T}

# Explicit rational vector/matrix wire: choose actual dense vs sparse.
def rat(x):
 x=exact(x)
 if x<0:raise ValueError("nonnegative")
 return u(x.numerator)+u(x.denominator)
def vwire(v):
 A=b"\0"+b"".join(rat(x)for x in v)
 nz=tuple((i,x)for i,x in enumerate(v)if x)
 B=b"\1"+u(len(nz))+b"".join(u(i)+rat(x)for i,x in nz)
 return min((A,B),key=lambda x:(len(x),x))
def takev(b,i,n):
 tag,i=get(b,i)
 def take():
  nonlocal i
  x,i=get(b,i);return x
 def r():return F(take(),take())
 if tag==0:v=tuple(r()for _ in range(n))
 elif tag==1:
  s=[Z]*n;last=-1
  for _ in range(take()):
   j=take();x=r()
   if not last<j<n or not x:raise ValueError("sparse vector")
   last=j;s[j]=x
  v=tuple(s)
 else:raise ValueError("vector tag")
 return v,i
def matrix(x,n,m):
 x=tuple(x)
 if len(x)!=n:raise ValueError("matrix shape")
 return tuple(vec(a,m)for a in x)
def matvec(M,v,me=None):
 z=[]
 for row in M:
  if me is not None:me.charge("matvec_products",sum(bool(x and y)for x,y in zip(row,v)))
  z.append(dot(row,v))
 return tuple(z)
def rowmat(v,M,me=None):
 n=len(M);z=[Z]*len(M[0])if n else []
 for x,row in zip(v,M):
  if not x:continue
  for j,y in enumerate(row):
   if y:
    if me is not None:me.charge("rowmat_products")
    z[j]+=x*y
 return tuple(z)

class Bank:
 """Actual finite nonnegative joint-kernel realization, arbitrary
 finite raw key/query strings. Events are public causal byte classes;
 unlisted birth emits zero, unlisted query returns common reserve.
 """
 def __setattr__(self,k,v):
  if getattr(self,"_sealed",False):raise AttributeError("immutable bank")
  object.__setattr__(self,k,v)
 def __init__(self,D,Y,default,events,births,queries,fallback):
  if not uint(D)or not uint(Y)or not D or not Y:raise ValueError("shape")
  self.D=D;self.Y=Y;self.default=matrix(default,D,D);self.fallback=pmf(fallback,Y)
  if any(x<=0 for x in self.fallback):raise ValueError("positive reserve")
  E={};B={};Q={}
  for c,A in events.items():
   if not uint(c)or c>=256:raise ValueError("event")
   E[c]=matrix(A,D,D)
  for k,v in births.items():
   if not isinstance(k,bytes):raise ValueError("key")
   B[k]=vec(v,D)
  for k,(r,p,M) in queries.items():
   if not isinstance(k,bytes):raise ValueError("query")
   r=exact(r);p=pmf(p,Y);M=matrix(M,Y,D)
   if r<=0 or any(x<=0 for x in p):raise ValueError("positive reserve")
   Q[k]=(r,p,M)
  self.events=MappingProxyType(E);self.births=MappingProxyType(B);self.queries=MappingProxyType(Q)
  self.non_neutral=frozenset(k for k,(r,p,M) in Q.items()if any(not parallel(tuple(row[j]for row in M),p)for j in range(D)))
  self.zero=(Z,)*D;self.cp=self.pack();self._sealed=True
 def update(self,c):
  if not uint(c)or c>=256:raise ValueError("event byte")
  return self.events.get(c,self.default)
 def birth(self,k):
  if not isinstance(k,bytes):raise ValueError("key")
  return self.births.get(k,self.zero)
 def active(self,k):return k in self.non_neutral
 def predict(self,k,v,me=None):
  if k not in self.queries:return self.fallback
  r,B,M=self.queries[k]
  if not self.active(k):return B
  return law(B,r,matvec(M,vec(v,self.D),me))
 def pack(self):
  z=b"PAK1"+u(self.D)+u(self.Y)+vwire(self.fallback)+b"".join(vwire(a)for a in self.default)+u(len(self.events))
  for c,M in sorted(self.events.items()):z+=u(c)+b"".join(vwire(a)for a in M)
  z+=u(len(self.births))
  for k,v in sorted(self.births.items()):z+=blob(k)+vwire(v)
  z+=u(len(self.queries))
  for k,(r,B,M) in sorted(self.queries.items()):z+=blob(k)+rat(r)+vwire(B)+b"".join(vwire(a)for a in M)
  return z
 @classmethod
 def read(cls,b):
  if b[:4]!=b"PAK1":raise ValueError("magic")
  i=4
  def take():
   nonlocal i
   x,i=get(b,i);return x
  def v(n):
   nonlocal i
   x,i=takev(b,i,n);return x
  def key():
   nonlocal i
   x,i=readblob(b,i);return x
  def r():return F(take(),take())
  D,Y=take(),take();B0=v(Y);M=tuple(v(D)for _ in range(D));E={};B={};Q={}
  for _ in range(take()):
   c=take()
   if c in E:raise ValueError("duplicate event")
   E[c]=tuple(v(D)for _ in range(D))
  for _ in range(take()):
   k=key()
   if k in B:raise ValueError("duplicate birth")
   B[k]=v(D)
  for _ in range(take()):
   k=key()
   if k in Q:raise ValueError("duplicate query")
   Q[k]=r(),v(Y),tuple(v(D)for _ in range(Y))
  P=cls(D,Y,M,E,B,Q,B0)
  if i!=len(b)or P.pack()!=b:raise ValueError("canonical bank")
  return P

class RowSpace:
 """Actual independent row representatives and exact signed expansion.
 Algebraic helper: observable rowspace, not a positive-realization
 existence theorem."""
 def __init__(self,D,meter):self.D=D;self.me=meter;self.rows=[];self.piv=[]
 def reduce(self,v):
  a=list(v);c=defaultdict(F)
  for j,row,q in self.piv:
   f=a[j]
   if not f:continue
   self.me.charge("basis_elimination_cells",self.D);a=[x-f*y for x,y in zip(a,row)]
   for k,x in q:
    self.me.charge("basis_coefficients");c[k]+=f*x
  return tuple(a),c
 def add(self,v):
  a,c=self.reduce(v);j=next((j for j,x in enumerate(a)if x),None)
  if j is None:return False
  i=len(self.rows);self.me.charge("basis_rows");self.rows.append(tuple(v));f=a[j];q={k:-x/f for k,x in c.items()if x};q[i]=1/f
  self.piv.append((j,tuple(x/f for x in a),tuple(sorted(q.items()))));return True
 def express(self,v):
  x,c=self.reduce(v)
  if any(x):raise ValueError("outside observable span")
  return tuple(c.get(i,Z)for i in range(len(self.rows)))

class Observable:
 """Compile actual all-future readout span under declared common
 update alphabet. Coordinates are nonnegative on any valid positive
 state (basis rows actual nonnegative); reduced update coefficients
 may be signed. Neutral query rows can be omitted since prediction B
 independent of donor mass, not because their raw masses equal zero."""
 def __init__(self,B,meter=None):
  self.B=B;self.me=Meter()if meter is None else meter;S=RowSpace(B.D,self.me)
  self.active=tuple(k for k in sorted(B.queries)if B.active(k))
  matrices=tuple(dict.fromkeys((B.default,*B.events.values())))
  for k in self.active:
   for r in B.queries[k][2]:S.add(r)
  j=0
  while j<len(S.rows):
   r=S.rows[j]
   for A in matrices:S.add(rowmat(r,A,self.me))
   j+=1
  self.rows=tuple(S.rows);self.R=len(self.rows);self.space=S
  U={}
  for A in matrices:U[A]=tuple(S.express(rowmat(r,A,self.me))for r in self.rows)
  self.T=MappingProxyType(U);self.read=MappingProxyType({k:tuple(S.express(r)for r in B.queries[k][2])for k in self.active})
  self.positive=all(x>=0 for M in U.values()for r in M for x in r)and all(x>=0 for M in self.read.values()for r in M for x in r)
 def signature(self,v,me=None):return matvec(self.rows,v,me)
 def shift(self,z,c,me=None):
  y=matvec(self.T[self.B.update(c)],z,me)
  if any(v<0 for v in y):raise ValueError("not a valid reachable residual state")
  return y
 def predict(self,k,z,me=None):
  if k not in self.B.queries:return self.B.fallback
  r,B,M=self.B.queries[k]
  if k not in self.read:return B
  J=matvec(self.read[k],z,me)
  if any(x<0 for x in J):raise ValueError("not valid reachable residual state")
  return law(B,r,J)

def dependence(V,me):
 """One exact rational relation among actual column signatures,
 maintained via row-echelon representatives with original coefficients."""
 if not V:return None
 D=len(V[0]);P=[]
 for i,a in enumerate(V):
  x=list(a);c=defaultdict(F,{i:O})
  for j,b,q in P:
   f=x[j]
   if not f:continue
   me.charge("coreset_elimination_cells",D);x=[u-f*v for u,v in zip(x,b)]
   for k,v in q:
    me.charge("coreset_relation_coefficients");c[k]-=f*v
  j=next((k for k,v in enumerate(x)if v),None)
  if j is None:return {k:v for k,v in c.items()if v}
  f=x[j];P.append((j,tuple(v/f for v in x),tuple((k,v/f)for k,v in sorted(c.items())if v)))
 return None

@dataclass(frozen=True)
class Atom:
 """One actual current donor descriptor: either full feature vector,
 or fully paid replay from birth key and common public event word.
 Synthetic full-state atom is allowed only after dense compression
 discarded original donor identities."""
 kind:int
 a:object
 events:bytes=b""
 @staticmethod
 def direct(v):return Atom(0,tuple(v))
 @staticmethod
 def recipe(k,w=b""):return Atom(1,k,w)
 def wire(self):
  if self.kind==0:return u(0)+vwire(self.a)
  if self.kind==1:return u(1)+blob(self.a)+blob(self.events)
  raise ValueError("atom kind")
 def resolve(self,B,me):
  if self.kind==0:return vec(self.a,B.D)
  if self.kind!=1 or self.a not in B.births:raise ValueError("recipe base")
  v=B.birth(self.a)
  for c in self.events:
   me.charge("recipe_replay_events");v=matvec(B.update(c),v,me)
  return v
 @classmethod
 def read(cls,b,i,D):
  t,i=get(b,i)
  if t==0:v,i=takev(b,i,D);return Atom.direct(v),i
  if t==1:k,i=readblob(b,i);w,i=readblob(b,i);return Atom.recipe(k,w),i
  raise ValueError("atom kind")

def atom_prefer(a,v):
 b=Atom.direct(v)
 return min((a,b),key=lambda x:(len(x.wire()),x.wire()))

def combine_atoms(A):
 T=defaultdict(F)
 for a,w in A:
  w=exact(w)
  if w<0:raise ValueError("atom weight")
  if w:T[a]+=w
 return tuple(sorted(T.items(),key=lambda x:x[0].wire()))

def reduce_atoms(A,sig,me):
 """Exact positive conic coreset of actual descriptors under common
 future residual shifts. Only dependent columns removed. All weights
 remain nonnegative, zero residual atoms safely invisible forever.
 A entries (Atom, actual vector, weight); sig maps to full or quotient.
 """
 S=[(a,v,w,sig(v))for a,v,w in A if w]
 E=[(a,v,w,z)for a,v,w,z in S if any(z)]
 while E:
  c=dependence(tuple(z for a,v,w,z in E),me)
  if c is None:break
  p=[i for i,x in c.items()if x>0]
  if not p:raise AssertionError("nonnegative nonzero columns")
  t=min(E[i][2]/c[i]for i in p);Q=[]
  for i,(a,v,w,z)in enumerate(E):
   w-=t*c.get(i,Z)
   if w<0:raise AssertionError("negative coreset weight")
   if w:Q.append((a,v,w,z))
  if len(Q)>=len(E):raise AssertionError("non-reducing relation")
  me.charge("coreset_removals",len(E)-len(Q));E=Q
 return tuple((a,w)for a,v,w,z in E)

@dataclass(frozen=True)
class State:
 kind:int # 0 full dense/sparse vector, 1 exact observable vector, 2 positive descriptor mixture
 data:tuple
 def pack(self):
  if self.kind in (0,1):return b"PAS1"+u(self.kind)+vwire(self.data)
  if self.kind==2:
   A=combine_atoms(self.data)
   return b"PAS1"+u(2)+u(len(A))+b"".join(blob(a.wire())+rat(w)for a,w in A)
  raise ValueError("state kind")
 @classmethod
 def read(cls,b,B,obs=None):
  if b[:4]!=b"PAS1":raise ValueError("magic")
  k,i=get(b,4)
  if k in (0,1):
   n=B.D if k==0 else obs.R if obs is not None else None
   if n is None:raise ValueError("observable ABI")
   V,i=takev(b,i,n);Q=State(k,V)
  elif k==2:
   n,i=get(b,i);A=[]
   for _ in range(n):
    x,i=readblob(b,i);a,j=Atom.read(x,0,B.D)
    if j!=len(x)or a.kind==1 and a.a not in B.births:raise ValueError("descriptor")
    p,i=get(b,i);q,i=get(b,i);w=F(p,q)
    if not w:raise ValueError("zero atom")
    A.append((a,w))
   Q=State(k,combine_atoms(A))
  else:raise ValueError("kind")
  if i!=len(b)or Q.pack()!=b:raise ValueError("canonical state")
  return Q

class Engine:
 """State routes preserve ALL future conditional raw predictions under
 declared common linear shifts and births. Model parameters separate
 frozen PAK1; actual state bytes PAS1, no external unpriced raw replay.
 Pointwise route choice is not a claim of optimal future temporal cost.
 """
 def __init__(self,B,meter=None,compile_observable=True):
  self.B=B;self.me=Meter()if meter is None else meter;self.obs=None;self.refused=None
  if compile_observable:
   try:self.obs=Observable(B,self.me)
   except Refused as e:self.refused=str(e)
 def empty(self,kind=2):
  if kind==0:return State(0,self.B.zero)
  if kind==1:
   if self.obs is None:raise Refused("observable compiler")
   return State(1,(Z,)*self.obs.R)
  if kind==2:return State(2,())
  raise ValueError("state")
 def resolve(self,S):
  if S.kind!=2:raise ValueError("descriptor state")
  return tuple((a,a.resolve(self.B,self.me),w)for a,w in S.data)
 def full(self,S):
  if S.kind==0:return S.data
  if S.kind==1:raise Refused("discarded unobservable coordinates")
  z=self.B.zero
  for a,v,w in self.resolve(S):z=plus(z,scale(v,w))
  return z
 def signature(self,S):
  if self.obs is None:return self.full(S)
  if S.kind==1:return S.data
  if S.kind==0:return self.obs.signature(S.data,self.me)
  z=(Z,)*self.obs.R
  for a,v,w in self.resolve(S):z=plus(z,scale(self.obs.signature(v,self.me),w))
  return z
 def predict(self,S,k):
  if S.kind==1:
   if self.obs is None:raise ValueError("observable ABI")
   return self.obs.predict(k,S.data,self.me)
  if S.kind==0:return self.B.predict(k,S.data,self.me)
  if k not in self.B.queries:return self.B.fallback
  r,B,M=self.B.queries[k]
  if not self.B.active(k):return B
  J=(Z,)*self.B.Y
  for a,v,w in self.resolve(S):J=plus(J,scale(matvec(M,v,self.me),w))
  return law(B,r,J)
 def next(self,S,c,births=(),route="auto",memory_cap=None,query=None,work_cap=None,positive_only=False):
  """Current code/work route selector. Caller can lock route to avoid
  losing explicit old descriptors. Residual-only state cannot recover
  original feature coordinates or donor identities. Returned status
  unavailable if no exact candidate meets declared current limits.
  """
  B=self.B;me=self.me
  if route not in ("auto","full","residual","atoms","raw_atoms")or memory_cap is not None and not uint(memory_cap)or work_cap is not None and not uint(work_cap):raise ValueError("state policy")
  births=tuple((k,exact(w))for k,w in births)
  if any(not isinstance(k,bytes)or w<0 for k,w in births):raise ValueError("birth")
  A=B.update(c);X=[];C={};v=None;z=None;obs=self.obs;reason=self.refused
  useobs=obs is not None and (not positive_only or obs.positive)
  def metric(x):return len(x.pack()),self.query_work(x,query)
  def feasible(x):
   n,w=metric(x);return (memory_cap is None or n<=memory_cap)and(work_cap is None or w<=work_cap)
  if S.kind==1:
   if not useobs:raise Refused("residual state requires actual compiled ABI")
   z=obs.shift(S.data,c,me)
   for k,w in births:
    if w:z=plus(z,scale(obs.signature(B.birth(k),me),w))
   C["residual"]=State(1,z)
   if route not in ("auto","residual"):reason="residual_only_no_inverse"
  elif S.kind==0:
   v=matvec(A,S.data,me)
   for k,w in births:
    if w:v=plus(v,scale(B.birth(k),w))
   C["full"]=State(0,v)
   if route in ("auto","residual")and useobs:C["residual"]=State(1,obs.signature(v,me))
   # No free original donor recovery. One synthetic full-vector atom
   # valid if forced, but cannot become old key replay.
   if route in ("atoms","raw_atoms"):
    C[route]=State(2,((Atom.direct(v),O),)if any(v)else ())
  else:
   if S.kind!=2:raise ValueError("state")
   V=[]
   for a,w in S.data:
    x=matvec(A,a.resolve(B,me),me)
    if not any(x):continue
    d=Atom.recipe(a.a,a.events+bytes((c,)))if a.kind==1 else Atom.direct(x)
    V.append((atom_prefer(d,x),x,w))
   for k,w in births:
    x=B.birth(k)
    if w and any(x):V.append((atom_prefer(Atom.recipe(k),x),x,w))
   D={}
   for a,x,w in V:
    if a in D:
     y,t=D[a]
     if y!=x:raise AssertionError("descriptor collision")
     D[a]=(x,t+w)
    else:D[a]=(x,w)
   X=tuple((a,x,w)for a,(x,w)in sorted(D.items(),key=lambda it:it[0].wire()))
   v=B.zero
   for a,x,w in X:v=plus(v,scale(x,w))
   if route in ("auto","full"):C["full"]=State(0,v)
   if route in ("auto","residual")and useobs:
    z=obs.signature(v,me);C["residual"]=State(1,z)
   if route not in ("full","residual"):
    C["raw_atoms"]=State(2,tuple((a,w)for a,x,w in X))
    C["raw_direct"]=State(2,combine_atoms((Atom.direct(x),w)for a,x,w in X))
   if route in ("auto","atoms"):
    if z is None:z=obs.signature(v,me)if obs is not None else v
    do_reduce=True
    if not any(z):
     C["atoms"]=State(2,());do_reduce=False
    elif route=="auto" and X:
     # Every nonempty positive subset must pay at least one actual
     # descriptor blob + positive rational weight. Safe current-code
     # prune; strict only, not a prediction of future representation.
     lower=6+min(len(blob(a.wire()))for a,x,w in X)+2
     feasible_bytes=[metric(x)[0]for x in C.values()if feasible(x)]
     if feasible_bytes and min(feasible_bytes)<lower:
      do_reduce=False;me.charge("coreset_code_prunes")
    if do_reduce:
     try:
      sig=(lambda x:obs.signature(x,me))if obs is not None else (lambda x:x)
      R=reduce_atoms(X,sig,me);C["atoms"]=State(2,R)
      C["atoms_direct"]=State(2,combine_atoms((Atom.direct(D[a][0]),w)for a,w in R))
     except Refused as e:reason=str(e) # exact raw/full fallback
  if route=="auto":allowed=C
  elif route=="atoms":allowed={k:x for k,x in C.items()if k in ("atoms","atoms_direct","raw_atoms","raw_direct")}
  elif route=="raw_atoms":allowed={k:x for k,x in C.items()if k in ("raw_atoms","raw_direct")}
  else:allowed={k:x for k,x in C.items()if k==route}
  O0=[]
  for k,x in allowed.items():
   n,w=metric(x)
   if (memory_cap is None or n<=memory_cap)and(work_cap is None or w<=work_cap):O0.append((n,w,k,x))
  alternatives={k:metric(x)for k,x in C.items()}
  if not O0:return {"status":"unavailable","alternatives":alternatives,"refusal":reason}
  n,w,k,x=min(O0,key=lambda t:t[:3])
  return {"status":"exact","state":x,"route":k,"bytes":n,"query_work":w,"alternatives":alternatives,"refusal":reason}
 def query_work(self,S,k):
  B=self.B
  if k is None:return 0 # caller did not specify next query, no guessed workload
  if k not in B.queries or not B.active(k):return 0
  def nz(M):return sum(bool(x)for r in M for x in r)
  if S.kind==0:return nz(B.queries[k][2])
  if S.kind==1:return nz(self.obs.read.get(k,()))
  return sum(sum(nz(B.update(c))for c in a.events)+nz(B.queries[k][2])+B.Y for a,w in S.data)

def band(exact_state,approx_state):
 """Coordinate multiplicative band c*S<=S_hat<=d*S, with c<=1<=d
 to include future equal nonnegative additions/reserve. None upper
 if approximate mass appears on exact zero support."""
 A=vec(exact_state);B=vec(approx_state,len(A));c=d=O
 for x,y in zip(A,B):
  if not x:
   if y:return Z,None
  else:
   r=y/x;c=min(c,r);d=max(d,r)
 return c,d
def compose_band(old,local):
 c,d=old;a,b=local
 if d is None or b is None:return Z,None
 return c*a,d*b
def law_band(C):
 """All-future normalized raw law ratio and a rational TV upper
 under common nonnegative updates/additions, provided input band
 truly certified on current original nonnegative feature state."""
 c,d=C
 if not c or d is None:return {"ratio":None,"tv_upper":O}
 return {"ratio":(c/d,d/c),"tv_upper":(d-c)/(d+c),"nll_factor":d/c}

def dyadic_floor(v,b):
 """b significant bits plus explicit (unbounded) exponent. Not a
 claim of b physical bits; actual save uses rational wire or separately
 paid exponent format. Positive support never rounded to zero."""
 v=exact(v)
 if v<0 or not uint(b)or not b:raise ValueError("precision")
 if not v:return Z
 e=v.numerator.bit_length()-v.denominator.bit_length()
 p=F(1<<e)if e>=0 else F(1,1<<(-e))
 if p>v:e-=1;p/=2
 s=p/F(1<<(b-1));m=v//s
 if not (1<<(b-1))<=m<(1<<b):raise AssertionError("mantissa")
 return m*s

def precision_menu(S,widths,prior=(O,O),max_nll_factor=None,memory_cap=None):
 """Choose actual post-quantization rational PAS1 payload + explicit
 band fields from declared significant-bit menu, exact candidate
 included. Full future ratio certificate, no hidden format assumption.
 """
 S=vec(S);C=tuple(widths);prior=tuple(map(exact,prior))
 if len(prior)!=2 or not 0<prior[0]<=1<=prior[1]:raise ValueError("prior band")
 if any(not uint(b)or not b for b in C):raise ValueError("precision menu")
 lim=None if max_nll_factor is None else exact(max_nll_factor)
 if lim is not None and lim<1 or memory_cap is not None and not uint(memory_cap):raise ValueError("precision limit")
 O0=[]
 for b in (None,*dict.fromkeys(C)):
  V=S if b is None else tuple(dyadic_floor(x,b)for x in S);Q=compose_band(prior,band(S,V))
  R=law_band(Q)
  if Q[1]is None or not Q[0]:continue
  wire=b"PAQ1"+rat(Q[0])+rat(Q[1])+vwire(V)
  if (lim is None or R["nll_factor"]<=lim)and(memory_cap is None or len(wire)<=memory_cap):
   O0.append((len(wire),R["nll_factor"],-1 if b is None else b,V,Q,wire))
 if not O0:return None
 n,r,b,V,Q,W=min(O0,key=lambda x:x[:3])
 return {"bytes":n,"significant_bits":None if b<0 else b,"state":V,"band":Q,"wire":W,"ratio":r}

def precision_read(w,D):
 if not uint(D)or w[:4]!=b"PAQ1":raise ValueError("precision state")
 i=4
 def take():
  nonlocal i
  x,i=get(w,i);return x
 c=F(take(),take());d=F(take(),take());V,i=takev(w,i,D)
 if not 0<c<=1<=d or i!=len(w)or w!=b"PAQ1"+rat(c)+rat(d)+vwire(V):raise ValueError("canonical band state")
 return V,(c,d)

def age_power_two(a):
 return a>0 and a&(a-1)==0
def isolated_ages(ages):
 """General simultaneous age witness for nonnegative kernel
 indicator positive powers of two. Caller supplies actual coavailable
 distinct nonnegative ages, no benchmark-specific learned syntax."""
 A=tuple(ages)
 if not A or len(set(A))!=len(A)or any(not uint(a)for a in A):raise ValueError("ages")
 w=max(A)-min(A);p=1
 while p<max(A)or p//2<=w:p*=2
 V=tuple(p-a for a in A)
 M=tuple(tuple(int(age_power_two(a+t))for a in A)for t in V)
 if M!=tuple(tuple(int(i==j)for j in range(len(A)))for i in range(len(A))):raise AssertionError("isolation")
 return V,M

class Design:
 """Arbitrary actual causal coavailability and multiplicity schedule
 (no independent-probe assumption). Known positive reserve and exact
 normalized target law per episode; donor joint vectors shared by key.
 """
 def __init__(self,keys,Y,episodes):
  self.keys=tuple(keys);self.Y=Y
  if len(set(self.keys))!=len(self.keys)or not uint(Y)or not Y:raise ValueError("design")
  E=[];A=[];b=[]
  for base,r,counts,p in episodes:
   B=pmf(base,Y);r=exact(r);P=pmf(p,Y)
   if r<=0 or set(counts)-set(self.keys):raise ValueError("reserve/design keys")
   n=tuple(exact(counts.get(k,0))for k in self.keys)
   if any(w<0 for w in n):raise ValueError("multiplicity")
   E.append((B,r,n,P))
   for y,u0 in enumerate(P):
    A.append(tuple(w*(F(y==z)-u0)for w in n for z in range(Y)));b.append(r*(u0-B[y]))
  self.E=tuple(E);self.A=tuple(A);self.b=tuple(b);self.D=len(self.keys)*Y
 def vector(self,J):
  return tuple(x for k in self.keys for x in vec(J[k],self.Y))
 def decode(self,x):return {k:tuple(x[i*self.Y:(i+1)*self.Y])for i,k in enumerate(self.keys)}
 def satisfies(self,J):return matvec(self.A,self.vector(J))==self.b
 def unique(self,J,meter=None):
  x=self.vector(J)
  if matvec(self.A,x)!=self.b:raise ValueError("reference law inconsistent")
  r=nonnegative_unique(self.A,x,meter)
  if r["status"]=="ambiguous":
   r["candidate"]=self.decode(r["candidate"])
   if not self.satisfies(r["candidate"]):raise AssertionError("invalid projective witness")
  return r

def nonnegative_unique(A,x,meter=None):
 """Exact uniqueness of a known feasible nonnegative vector x in
 affine equations A v=A x. Positive-support null direction, else
 origin-in-convex-hull of zero-column projections modulo positive
 span. Reference exact finite-basis enumeration; cap unresolved.
 """
 from itertools import combinations
 me=Meter()if meter is None else meter;x=vec(x);D=len(x);A=tuple(tuple(map(exact,r))for r in A)
 if any(len(r)!=D for r in A):raise ValueError("affine design shape")
 C=tuple(tuple(r[i]for r in A)for i in range(D));P=tuple(i for i,v in enumerate(x)if v);Q=tuple(i for i,v in enumerate(x)if not v);R=len(A)
 def result(v,kind):
  if not any(v)or any(v[i]<0 for i in Q)or any(dot(a,v)for a in A):raise AssertionError("feasible nonzero null direction")
  theta=min((x[i]/(-v[i])for i in P if v[i]<0),default=O)
  y=plus(x,scale(v,theta))
  if any(a<0 for a in y)or y==x or matvec(A,y)!=matvec(A,x):raise AssertionError("affine feasible witness")
  return {"status":"ambiguous","kind":kind,"direction":tuple(v),"candidate":tuple(y),"counts":dict(me.count)}
 try:
  d=dependence(tuple(C[i]for i in P),me)
  if d is not None:
   v=[Z]*D
   for j,a in d.items():v[P[j]]=a
   return result(v,"positive_support_rank")
  S=RowSpace(R,me)
  for i in P:
   if not S.add(C[i]):raise AssertionError("positive independent")
  rest=[];coeff=[]
  for i in Q:
   v,c=S.reduce(C[i]);rest.append(v);coeff.append(tuple(c.get(j,Z)for j in range(len(P))))
  T=RowSpace(R,me)
  for a in rest:T.add(a)
  r=len(T.rows);target=(Z,)*R+(O,)
  # Convex Carathéodory: if zero in projected convex hull, some
  # affinely independent subset of <=r+1 points represents it.
  for k in range(1,min(len(Q),r+1)+1):
   for I in combinations(range(len(Q)),k):
    me.charge("design_subsets");B=RowSpace(R+1,me);ok=True
    for j in I:
     if not B.add(rest[j]+(O,)):ok=False;break
    if not ok:continue
    a,q=B.reduce(target)
    if any(a):continue
    w=tuple(q.get(j,Z)for j in range(k))
    if any(v<0 for v in w):continue
    v=[Z]*D
    for j,z in zip(I,w):v[Q[j]]=z
    for j,i in enumerate(P):v[i]=-sum(z*coeff[k0][j]for k0,z in zip(I,w))
    return result(v,"zero_face_origin")
  return {"status":"unique","positive_rank":len(P),"zero_projection_rank":r,"counts":dict(me.count)}
 except Refused as e:return {"status":"unresolved","reason":str(e),"counts":dict(me.count)}
