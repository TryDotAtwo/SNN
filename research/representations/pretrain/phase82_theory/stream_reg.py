"""SRG1: stochastic streaming concatenation/register transducer.
No fixed input or output length; simultaneous old-value rewrites.
Exact regular/weighted observer pullback implemented separately.
"""
from latent_frame import *
from regular_operand import Word,scc,invert
from symbolic_vm import Marked
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict,deque

IN=256;DEFAULT=-1
ZERO=F(0);ONE=F(1)

def uint(x):return isinstance(x,int)and not isinstance(x,bool)and x>=0
def expr(x,R,final=False):
 a=tuple(x)
 if any(not isinstance(t,int)or isinstance(t,bool)or not -R<=t<=IN or final and t==IN for t in a):raise ValueError("expression")
 return a
def ewire(a):return u(len(a))+b"".join(u(t if t>=0 else IN-t)for t in a)

@dataclass(frozen=True,order=True)
class Rewrite:
 dst:int
 regs:tuple
 def valid(self,K,R):
  if not uint(self.dst)or self.dst>=K or len(self.regs)!=R:raise ValueError("rewrite")
  return Rewrite(self.dst,tuple(expr(a,R)for a in self.regs))

def row(x,D,normalizer):
 T=defaultdict(int)
 for a,t in x:
  if not uint(t):raise ValueError("ticket")
  y=normalizer(a)
  if t:T[y]+=t
 if sum(T.values())!=D:raise ValueError("proper tickets")
 return tuple(sorted(T.items()))

class Register:
 def __setattr__(self,k,v):
  if getattr(self,"_sealed",False):raise AttributeError("immutable register model")
  object.__setattr__(self,k,v)
 def __init__(self,K,R,b,q0,initial,rows,final):
  if any(not uint(x)for x in (K,R,b,q0))or not K or q0>=K:raise ValueError("shape")
  self.K=K;self.R=R;self.b=b;self.D=1<<b;self.q0=q0
  A=tuple(initial)
  if len(A)!=R or any(not isinstance(x,bytes)for x in A):raise ValueError("initial")
  self.initial=A;T={}
  def normalize(a):
   if not isinstance(a,Rewrite):raise ValueError("rewrite")
   return a.valid(K,R)
  for (q,c),r in rows.items():
   if not uint(q)or q>=K or not isinstance(c,int)or isinstance(c,bool)or not -1<=c<256:raise ValueError("dispatch")
   T[q,c]=row(r,self.D,normalize)
  if any((q,DEFAULT)not in T for q in range(K)):raise ValueError("default")
  V={}
  for q,r in final.items():
   if not uint(q)or q>=K:raise ValueError("final")
   V[q]=row(r,self.D,lambda a:expr(a,R,True))
  if set(V)!=set(range(K)):raise ValueError("proper exit rows")
  self.rows=MappingProxyType(T);self.final=MappingProxyType(V)
  self.keys=tuple(sorted(T));self.cp=self.pack();self._sealed=True
 def key(self,q,c):return (q,c)if (q,c)in self.rows else (q,DEFAULT)
 def pack(self):
  z=b"SRG1"+b"".join(u(x)for x in (self.K,self.R,self.b,self.q0,len(self.rows)))+b"".join(blob(a)for a in self.initial)
  for k in self.keys:
   q,c=k;r=self.rows[k];z+=u(q)+u(c+1)+u(len(r))+b"".join(u(a.dst)+u(t)+b"".join(ewire(x)for x in a.regs)for a,t in r)
  for q in range(self.K):
   r=self.final[q];z+=u(len(r))+b"".join(ewire(a)+u(t)for a,t in r)
  return z
 @classmethod
 def read(cls,b):
  if b[:4]!=b"SRG1":raise ValueError("magic")
  i=4
  def take():
   nonlocal i
   x,i=get(b,i);return x
  def takeblob():
   nonlocal i
   x,i=readblob(b,i);return x
  def ex():
   A=[]
   for _ in range(take()):
    t=take();A.append(t if t<=IN else IN-t)
   return tuple(A)
  K,R,p,q,N=(take()for _ in range(5));I=tuple(takeblob()for _ in range(R));T={}
  for _ in range(N):
   k=take(),take()-1
   if k in T:raise ValueError("duplicate")
   A=[]
   for _ in range(take()):
    d,t=take(),take();A.append((Rewrite(d,tuple(ex()for _ in range(R))),t))
   T[k]=tuple(A)
  V={q:tuple((ex(),take())for _ in range(take()))for q in range(K)}
  P=cls(K,R,p,q,I,T,V)
  if i!=len(b)or P.pack()!=b:raise ValueError("canonical")
  return P
 def concrete(self,w,meter=None):
  """Finite reference word law; potentially enormous output support.
  Only called with explicitly finite w. Output may be empty."""
  if not isinstance(w,bytes):raise ValueError("input")
  me=Meter()if meter is None else meter
  def eval(e,c,A):
   X=tuple(A[-t-1]if t<0 else bytes((c if t==IN else t,))for t in e)
   me.charge("concrete_output_bytes",sum(map(len,X)));return b"".join(X)
  U={(self.q0,self.initial):ONE}
  for c in w:
   V=defaultdict(F)
   for (q,A),p in U.items():
    for a,t in self.rows[self.key(q,c)]:
     B=tuple(eval(e,c,A)for e in a.regs);me.charge("concrete_states");V[a.dst,B]+=p*F(t,self.D)
   U=V
  Q=defaultdict(F)
  for (q,A),p in U.items():
   for e,t in self.final[q]:Q[eval(e,None,A)]+=p*F(t,self.D)
  assert sum(Q.values())==1
  return dict(Q)

@dataclass(frozen=True)
class Step:
 dst:int
 byte:int
 rw:Rewrite
 weight:F
 marks:tuple
@dataclass(frozen=True)
class Exit:
 e:tuple
 weight:F
 marks:tuple

class Product:
 """Reachable source/control product, independent of observation
 representation. Edges IDs/terminal IDs are actual prior choices."""
 def __init__(self,W,P,meter=None):
  self.W=W;self.P=P;self.me=Meter()if meter is None else meter
  self.S=[];self.lookup={};self.edges=[];self.rev=[];self.exits=[];self.init={};self.steps=[]
  by=defaultdict(list)
  for x,c,y,p in W.E:by[x].append((c,y,p))
  def node(s):
   if s not in self.lookup:
    self.me.charge("controller_states");self.lookup[s]=len(self.S);self.S.append(s);self.edges.append([]);self.rev.append([]);self.exits.append([])
   return self.lookup[s]
  for x,p in enumerate(W.a):
   if p:self.init[node((x,P.q0))]=p
  j=0
  while j<len(self.S):
   x,q=self.S[j]
   if W.s[x]:
    for e,t in P.final[q]:
     self.me.charge("controller_exits")
     self.exits[j].append(Exit(e,W.s[x]*F(t,P.D),(("source_stop",x),("program_final",q,e))))
   for c,y,p in by[x]:
    k=P.key(q,c)
    for a,t in P.rows[k]:
     self.me.charge("controller_edges");d=node((y,a.dst));z=p*F(t,P.D)
     b=Step(d,c,a,z,(("source_byte",x,c,y),("program_step",k,a)))
     n=len(self.steps);self.steps.append((j,b));self.edges[j].append((n,b));self.rev[d].append((n,j,b))
   if sum(b.weight for _,b in self.edges[j])+sum(b.weight for b in self.exits[j])!=1:raise AssertionError("controller row")
   j+=1

def profile(e,R):
 a=[0]*R
 for t in e:
  if t<0:a[-t-1]+=1
 return tuple(a)
def before(m,rw,R):
 A=[0]*R
 for j,e in enumerate(rw.regs):
  if m[j]:
   for t in e:
    if t<0:A[-t-1]+=m[j]
 return tuple(A)
def copyless(rw,R):
 a=[0]*R
 for e in rw.regs:
  for t in e:
   if t<0:
    j=-t-1;a[j]+=1
    if a[j]>1:return False
 return True

def demand_profiles(G):
 """Least reachable syntactic continuation-use profile closure.
 With no explicit cap, require a finite-ambiguity certificate first.
 A cap or missing finite certificate is not an observer-law rejection."""
 if G.me.limits.get("demand_profiles")is None and not all(copyless(b.rw,G.P.R)for _,b in G.steps):
  if demand_ambiguity(G)["status"]!="finite":raise Refused("unbounded syntactic profile set")
 R=G.P.R;A=set();Q=deque()
 def add(q,m):
  k=q,m
  if k not in A:G.me.charge("demand_profiles");A.add(k);Q.append(k)
 for q,V in enumerate(G.exits):
  for x in V:add(q,profile(x.e,R))
 while Q:
  q,m=Q.popleft()
  for n,p,b in G.rev[q]:
   G.me.charge("demand_profile_edges");add(p,before(m,b.rw,R))
 return A

def demand_ambiguity(G):
 """Exact syntactic boundedness decision by finite NFA ambiguity
 (EDA/IDA). Each reverse occurrence edge retains its own path ID.
 Finite implies a finite degree closure; infinite only rejects this
 syntactic certificate, not every possible observation realization."""
 R=G.P.R;N=len(G.S)*R;start=N;E=[defaultdict(list)for _ in range(N+1)];n=0
 def add(x,y,label):
  nonlocal n
  G.me.charge("demand_nfa_edges");E[x][label].append((y,n));n+=1
 for k,(p,b) in enumerate(G.steps):
  for j,e in enumerate(b.rw.regs):
   for t in e:
    if t<0:add(b.dst*R+j,p*R-t-1,k)
 k=len(G.steps)
 for q,V in enumerate(G.exits):
  for ex in V:
   for t in ex.e:
    if t<0:add(start,q*R-t-1,k)
   k+=1
 live={start};Q=[start]
 while Q:
  p=Q.pop()
  for L in E[p].values():
   for q,n in L:
    if q not in live:live.add(q);Q.append(q)
 if len(live)==1:return {"status":"finite","states":0,"certificate":"no_register_use"}
 A=tuple(sorted(live-{start}))
 def double(p):
  s=p,p,False;Q=deque([s]);seen={s};parent={s:None}
  while Q:
   x,y,d=Q.popleft()
   for c in E[x].keys()&E[y].keys():
    for a,i in E[x][c]:
     for b,j in E[y][c]:
      G.me.charge("demand_eda_edges");v=a,b,d or i!=j
      if v in seen:continue
      seen.add(v);parent[v]=((x,y,d),c)
      if v==(p,p,True):
       W=[];q=v
       while parent[q]is not None:q,c0=parent[q];W.append(c0)
       return tuple(reversed(W))
      Q.append(v)
  return None
 def triple(p,q):
  s=p,p,q;end=p,q,q;Q=deque([s]);seen={s};parent={s:None}
  while Q:
   x,y,z=Q.popleft()
   for c in E[x].keys()&E[y].keys()&E[z].keys():
    # Multiplicity irrelevant for the IDA existence test.
    for a,b,d in product({r for r,i in E[x][c]},{r for r,i in E[y][c]},{r for r,i in E[z][c]}):
     G.me.charge("demand_ida_edges");v=a,b,d
     if v in seen:continue
     seen.add(v);parent[v]=((x,y,z),c)
     if v==end:
      W=[];r=v
      while parent[r]is not None:r,c0=parent[r];W.append(c0)
      return tuple(reversed(W))
     Q.append(v)
  return None
 for p in A:
  w=double(p)
  if w is not None:return {"status":"unbounded_syntactic","kind":"EDA","p":p,"word":w,"states":len(A)}
 # Distinct product controls have no common next reverse edge label.
 for p in A:
  for q in A:
   if p==q or p//R!=q//R:continue
   w=triple(p,q)
   if w is not None:return {"status":"unbounded_syntactic","kind":"IDA","p":p,"q":q,"word":w,"states":len(A)}
 return {"status":"finite","states":len(A),"certificate":"no_EDA_or_IDA"}

def ident(K):return tuple(tuple(F(i==j)for j in range(K))for i in range(K))
def zeros(K):return tuple((ZERO,)*K for _ in range(K))
def mat(A,K):
 T=tuple(tuple(map(exact,r))for r in A)
 if len(T)!=K or any(len(r)!=K or any(x<0 for x in r)or sum(r)>1 for r in T):raise ValueError("substochastic matrix")
 return T
def rowsparse(A):
 return tuple(tuple((j,v)for j,v in enumerate(r)if v)for r in A)

class Observer:
 """Bounded nonnegative word score a M_w v with normalized a,
 sub-stochastic byte rows, 0<=v<=1. A regular Boolean event is
 the deterministic map special case. A stochastic continuation
 event may be weighted; its learned parameters/codec external."""
 def __init__(self,a,v,default,overrides=None):
  a=tuple(map(exact,a));v=tuple(map(exact,v));K=len(a)
  if not K or len(v)!=K or min(a)<0 or sum(a)!=1 or min(v)<0 or max(v)>1:raise ValueError("observer")
  A=mat(default,K);P={}
  for c,T in ({}if overrides is None else overrides).items():
   if not uint(c)or c>=256:raise ValueError("observer byte")
   P[c]=mat(T,K)
  self.K=K;self.a=a;self.v=v;self.A=A;self.P=MappingProxyType(P);self.I=ident(K)
  self.E=MappingProxyType({None:rowsparse(A),**{c:rowsparse(T)for c,T in P.items()}})
  maps={}
  for c,M in ((None,A),*P.items()):
   R=[]
   for row in M:
    L=[i for i,w in enumerate(row)if w]
    if len(L)>1 or L and row[L[0]]!=1:R=None;break
    R.append(L[0]if L else K)
   if R is None:self.maps=None;break
   maps[c]=tuple(R+[K])
  else:self.maps=MappingProxyType(maps)
 def M(self,c):return self.P.get(c,self.A)
 def sparse(self,c):return self.E[c]if c in self.E else self.E[None]
 def map(self,c):return self.maps[c]if c in self.maps else self.maps[None]
 def word(self,w,me=None):
  P=self.I
  for c in w:P=matmul(P,self.M(c),me)
  return P
 def score(self,M):return sum(self.a[i]*w*self.v[j]for i,r in enumerate(M)for j,w in enumerate(r)if w)
 def mapscore(self,m):return sum(self.a[i]*self.v[j]for i,j in enumerate(m[:self.K])if j<self.K)
 @staticmethod
 def literal(w,kind="stop"):
  if not isinstance(w,bytes)or kind not in ("prefix","stop"):raise ValueError("literal event")
  n=len(w);K=n+1 # missing row mass is dead
  def A(c):
   return tuple(tuple(F(i<n and c==w[i]and j==i+1 or i==n and kind=="prefix"and j==n)for j in range(K))for i in range(K))
  return Observer((ONE,)+(ZERO,)*n,(ZERO,)*n+(ONE,),A(None),{c:A(c)for c in set(w)})

class Pullback:
 """Compile one stochastic streaming register consumer against a finite
 deterministic-map observation. Input byte transitions are proper;
 terminal reward is actual probability of downstream observation.
 All consumer step/final choices retain true tied-row occurrence marks.
 """
 def __init__(self,P,O,meter=None,namespace="consumer"):
  if O.maps is None or getattr(O,"has_marks",False):raise ValueError("unmarked deterministic output observer")
  me=Meter()if meter is None else meter;self.me=me;self.P=P;self.O=O;self.has_marks=True
  if namespace is None:raise ValueError("consumer parameter namespace")
  C={};self.classes={};rep=[]
  for c in range(256):
   k=tuple(P.key(q,c)for q in range(P.K)),O.map(c)
   if k not in C:
    me.charge("pullback_byte_classes");C[k]=len(rep);rep.append(c)
   self.classes[c]=C[k]
  S=[];ix={};T=[[]for _ in rep];V=[]
  def node(k):
   if k not in ix:
    me.charge("pullback_states");ix[k]=len(S);S.append(k)
   return ix[k]
  node((P.q0,tuple(emap(tuple(w),None,(),O)for w in P.initial)))
  j=0
  while j<len(S):
   q,A=S[j];z=Marked(ZERO)
   for e,t in P.final[q]:
    me.charge("pullback_exit_symbols",len(e));p=F(t,P.D)*O.mapscore(emap(e,None,A,O))
    if p:z+=Marked(p).mark(("consumer_final",namespace,q,e))
   V.append(z)
   for k,c in enumerate(rep):
    row=defaultdict(F);key=P.key(q,c)
    for a,t in P.rows[key]:
     me.charge("pullback_update_symbols",sum(map(len,a.regs)));B=tuple(emap(e,c,A,O)for e in a.regs);d=node((a.dst,B))
     me.charge("pullback_edges");row[d]+=Marked(F(t,P.D)).mark(("consumer_step",namespace,key,a))
    if sum(w.mass for w in row.values())!=1:raise AssertionError("proper consumer")
    T[k].append(tuple(sorted(row.items())))
   j+=1
  self.K=len(S);self.states=tuple(S);self.a=(ONE,)+(ZERO,)*(self.K-1);self._v=tuple(V);self.v=tuple(w.mass for w in V)
  self.marked=tuple(tuple(R)for R in T);self.E=tuple(tuple(tuple((d,w.mass)for d,w in row)for row in T0)for T0 in self.marked)
  maps=[]
  for T0 in self.E:
   if any(len(row)!=1 or row[0][1]!=1 for row in T0):
    self.maps=None;break
   maps.append(tuple(row[0][0]for row in T0)+(self.K,))
  else:self.maps=tuple(maps)
  self._dense={};self._I=None
 def sparse(self,c):return self.E[self.classes[c]]
 def marked_sparse(self,c):return self.marked[self.classes[c]]
 def final_mark(self,j):return self._v[j]
 def map(self,c):return self.maps[self.classes[c]]
 @property
 def I(self):
  if self._I is None:self.me.charge("pullback_dense_cells",self.K**2);self._I=ident(self.K)
  return self._I
 def M(self,c):
  k=self.classes[c]
  if k not in self._dense:
   self.me.charge("pullback_dense_cells",self.K**2);T=[]
   for row in self.E[k]:
    A=[ZERO]*self.K
    for j,v in row:A[j]=v
    T.append(tuple(A))
   self._dense[k]=tuple(T)
  return self._dense[k]
 def word(self,w,me=None):
  P=self.I
  for c in w:P=matmul(P,self.M(c),me)
  return P
 def score(self,M):return sum(self.a[i]*w*self.v[j]for i,row in enumerate(M)for j,w in enumerate(row)if w)
 def mapscore(self,m):return sum(self.a[i]*self.v[j]for i,j in enumerate(m[:self.K])if j<self.K)

def mapcat(a,b):return tuple(b[j]for j in a)
def emap(e,c,A,O):
 m=tuple(range(O.K+1))
 for t in e:m=mapcat(m,A[-t-1]if t<0 else O.map(c if t==IN else t))
 return m
def muladd(z,a,b,me):
 # Explicit optional conservative per-entry intermediate bit bound,
 # separate from work and total process memory. Refusal before product.
 cap=None if me is None else me.limits.get("matrix_entry_bits")
 if cap is not None:
  nb=a.numerator.bit_length()+b.numerator.bit_length();db=a.denominator.bit_length()+b.denominator.bit_length()
  bound=max(nb,db)
  if z:
   zn=z.numerator.bit_length();zd=z.denominator.bit_length()
   bound=max(bound,zd+db,max(zn+db,nb+zd)+1)
  if bound>cap:raise Refused("matrix_entry_bits")
  me.count["matrix_entry_bits_bound_peak"]=max(me.count["matrix_entry_bits_bound_peak"],bound)
 return z+a*b
def matmul(A,B,me=None):
 K=len(A);T=[]
 for i,row in enumerate(A):
  z=[ZERO]*K
  for j,a in enumerate(row):
   if not a:continue
   for k,b in enumerate(B[j]):
    if not b:continue
    if me is not None:me.charge("matrix_products")
    z[k]=muladd(z[k],a,b,me)
  T.append(tuple(z))
 return tuple(T)
def emat(e,c,A,O,me=None):
 m=O.I
 for t in e:m=matmul(m,A[-t-1]if t<0 else O.M(c if t==IN else t),me)
 return m

class Closure:
 """Nonnegative finite linear network, not assumed row stochastic.
 Used only where convergence proved from proper source + either exact
 finite deterministic summary or finite nonnegative polynomial closure.
 """
 def __init__(self,edges,meter):
  self.me=meter;N=len(edges);A=[defaultdict(F)for _ in range(N)];B=[defaultdict(F)for _ in range(N)]
  for i,V in enumerate(edges):
   for j,p,marks in V:
    if p:
     A[i][j]+=p;B[j][i]+=p
  self.A=tuple(A);self.B=tuple(B);self.C,self.cid=scc(A,B);self.inv={}
 def solve(self,b,left=False,skip=()):
  if len(b)!=len(self.A):raise ValueError("RHS")
  skip=set(skip)
  V=[ZERO]*len(b)
  for i in (range(len(self.C))if left else range(len(self.C)-1,-1,-1)):
   S=self.C[i];A=self.B if left else self.A
   if any(x in skip for x in S):
    if not all(x in skip for x in S):raise ValueError("partial SCC skip")
    continue
   z=[b[x]+sum(p*V[y]for y,p in A[x].items()if self.cid[y]!=i)for x in S]
   M=self.inv.get(i)
   if M is None:
    if len(S)==1:
     d=1-self.A[S[0]].get(S[0],ZERO)
     if d<=0:raise AssertionError("noncontracting singleton")
     M=((1/d,),);self.me.charge("observe_scalar_closures")
    else:
     self.me.charge("observe_closure_cells",4*len(S)**2)
     M=invert(tuple(tuple(F(x==y)-self.A[x].get(y,ZERO)for y in S)for x in S),self.me)
     if any(x<0 for r in M for x in r):raise AssertionError("nonpositive inverse")
    self.inv[i]=M
   for k,x in enumerate(S):
    self.me.charge("observe_closure_rhs",len(S))
    V[x]=sum(z[j]*(M[j][k]if left else M[k][j])for j in range(len(S)))
  if any(x<0 for x in V):raise AssertionError("negative linear result")
  return tuple(V)

class Network:
 """Linear graph score and exact actual source/program edge posterior.
 Auxiliary observer coefficient edges carry all actual local row marks;
 no extra multiplicity for shared parameter serialization."""
 def __init__(self,me):
  self.me=me;self.S=[];self.ids={};self.edges=[];self.exits=[];self.init=[];self.edge_marks=[];self.exit_marks=[];self.init_marks=[]
 def node(self,k):
  if k not in self.ids:
   self.me.charge("linear_states");self.ids[k]=len(self.S);self.S.append(k);self.edges.append([]);self.exits.append([]);self.edge_marks.append([]);self.exit_marks.append([])
  return self.ids[k]
 @staticmethod
 def split(w):return (w.mass,w.counts)if isinstance(w,Marked)else (w,())
 def edge(self,s,t,w,marks):
  if w:
   self.me.charge("linear_edges");w,C=self.split(w);self.edges[s].append((t,w,marks));self.edge_marks[s].append(C)
 def finish(self,s,w,marks):
  if w:
   self.me.charge("linear_exits");w,C=self.split(w);self.exits[s].append((w,marks));self.exit_marks[s].append(C)
 def initial(self,s,w,mark):
  if w:
   w,C=self.split(w);self.init.append((s,w,mark));self.init_marks.append(C)
 def value(self,credit=False):
  C=Closure(self.edges,self.me);b=tuple(sum(w for w,m in A)for A in self.exits);B=C.solve(b)
  z=sum(w*B[i]for i,w,m in self.init)
  if not 0<=z<=1:raise AssertionError("bounded observation")
  if not credit or not z:return z,{}
  alpha=[ZERO]*len(B);N=defaultdict(F)
  for (i,w,m),Z in zip(self.init,self.init_marks):
   alpha[i]+=w;N[m]+=w*B[i]
   for k,v in Z:N[k]+=v*B[i]
  A=C.solve(tuple(alpha),True)
  for i,p in enumerate(A):
   if not p:continue
   for (j,w,M),Z in zip(self.edges[i],self.edge_marks[i]):
    v=p*w*B[j]
    for m in M:N[m]+=v
    for k,a in Z:N[k]+=p*B[j]*a
   for (w,M),Z in zip(self.exits[i],self.exit_marks[i]):
    v=p*w
    for m in M:N[m]+=v
    for k,a in Z:N[k]+=p*a
  return z,{k:v/z for k,v in N.items()if v}

def monoid_network(G,O):
 if O.maps is None:raise ValueError("finite deterministic observer")
 me=G.me;N=Network(me);I=tuple(emap(tuple(w),None,(),O)for w in G.P.initial)
 for q,w in G.init.items():N.initial(N.node((q,I)),w,("source_initial",G.S[q][0]))
 j=0
 while j<len(N.S):
  q,A=N.S[j]
  for x in G.exits[q]:
   me.charge("monoid_exit_symbols",len(x.e));z=O.mapscore(emap(x.e,None,A,O));N.finish(j,x.weight*z,x.marks)
  for k,b in G.edges[q]:
   me.charge("monoid_update_symbols",sum(map(len,b.rw.regs)));B=tuple(emap(e,b.byte,A,O)for e in b.rw.regs)
   N.edge(j,N.node((b.dst,B)),b.weight,b.marks)
  j+=1
 return N

class Polynomial:
 """Sparse nonnegative matrix entry polynomials in old register entries.
 Monomials are sorted (register, row, column) triples with multiplicity."""
 def __init__(self,O,me,cache_limit=0,max_degree=None,observer_credit=False):
  if not uint(cache_limit)or max_degree is not None and not uint(max_degree):raise ValueError("polynomial budget")
  self.O=O;self.me=me;self.cache={};self.subcache={};self.cache_limit=cache_limit;self.max_degree=max_degree;self.mark=bool(observer_credit)
  if self.mark and not getattr(O,"has_marks",False):raise ValueError("marked consumer unavailable")
  self.one=Marked(ONE)if self.mark else ONE
 def admit(self,n):
  if self.max_degree is not None and n>self.max_degree:raise Refused("monomial_degree")
 def add(self,V,k,w):
  if w:
   if k not in V:self.me.charge("polynomial_terms")
   V[k]+=w
 def entry(self,e,c,i,j):
  key=e,c,i,j
  if key in self.cache:self.me.charge("polynomial_cache_hits");return self.cache[key]
  self.admit(sum(t<0 for t in e));H=self.O.K;V={(i,()):self.one}
  for t in e:
   U=defaultdict(F)
   for (x,m),a in V.items():
    if t<0:
     r=-t-1
     for y in range(H):
      self.me.charge("polynomial_products");self.add(U,(y,tuple(sorted(m+((r,x,y),)))),a)
    else:
     k=c if t==IN else t;E=self.O.marked_sparse(k)if self.mark else self.O.sparse(k)
     for y,b in E[x]:
      self.me.charge("polynomial_products");self.add(U,(y,m),a*b)
   V=U
  Q={m:p for (x,m),p in V.items()if x==j and p}
  if self.cache_limit and len(self.cache)<self.cache_limit:
   self.me.charge("polynomial_cache_records");self.cache[key]=Q
  return Q
 def exit(self,e):
  T=defaultdict(F)
  for i,a in enumerate(self.O.a):
   if not a:continue
   for j,b in enumerate(self.O.v):
    if b:
     if self.mark:b=self.O.final_mark(j)
     for m,p in self.entry(e,None,i,j).items():self.add(T,m,a*p*b)
  return dict(T)
 def substitute(self,b,m):
  key=b.rw,b.byte,m
  if key in self.subcache:self.me.charge("substitution_cache_hits");return self.subcache[key]
  self.admit(sum(sum(t<0 for t in b.rw.regs[r])for r,i,j in m))
  T={():self.one}
  for r,i,j in m:
   V=defaultdict(F);Q=self.entry(b.rw.regs[r],b.byte,i,j)
   for x,a in T.items():
    for y,z in Q.items():
     self.me.charge("polynomial_products");self.add(V,tuple(sorted(x+y)),a*z)
   T=V
   if not T:break
  if self.cache_limit and len(self.subcache)<self.cache_limit:
   self.me.charge("substitution_cache_records");self.subcache[key]=T
  return T

def polynomial_network(G,O,cache_limit=0,max_degree=None,observer_credit=False):
 """Build actual positive monomial closure backwards from exit reward.
 All loops kept as a finite linear network; no truncation of admitted
 monomial basis. An unbounded or cap-refused basis is unresolved."""
 me=G.me;P=Polynomial(O,me,cache_limit,max_degree,observer_credit);N=Network(me);D=0
 def node(q,m):
  nonlocal D
  D=max(D,len(m))
  if max_degree is not None and len(m)>max_degree:raise Refused("monomial_degree")
  return N.node((q,m))
 for q,V in enumerate(G.exits):
  for x in V:
   for m,z in P.exit(x.e).items():N.finish(node(q,m),x.weight*z,x.marks)
 j=0
 while j<len(N.S):
  q,m=N.S[j]
  for k,p,b in G.rev[q]:
   for a,z in P.substitute(b,m).items():N.edge(node(p,a),j,b.weight*z,b.marks)
  j+=1
 # Query only actual initial literal-matrix entries used by the
 # reached basis. No K^2 matrix allocation for sparse observer path.
 for i,(q,m) in enumerate(N.S):
  a=G.init.get(q,ZERO)
  if a:
   z=a*P.one
   for r,x,y in m:
    z=z*P.entry(tuple(G.P.initial[r]),None,x,y).get((),ZERO)
    if not z:break
   N.initial(i,z,("source_initial",G.S[q][0]))
 return N,D

def interval(G,O,H):
 """General exact positive finite-prefix lower / survival upper. Never
 materialize output words; carry actual register matrices. Even an
 irrational marginal can be bounded arbitrarily tightly as H grows.
 Cap refusal returns last fully processed level and exact residual."""
 if not uint(H):raise ValueError("horizon")
 me=G.me;I=tuple(O.word(w,me)for w in G.P.initial);U={(q,I):a for q,a in G.init.items()};L=ZERO
 for h in range(H+1):
  alive=sum(U.values());z=ZERO;tail=ZERO
  try:
   for (q,A),p in U.items():
    for x in G.exits[q]:
     me.charge("interval_exit_evaluations");z+=p*x.weight*O.score(emat(x.e,None,A,O,me))
    tail+=p*sum(b.weight for _,b in G.edges[q])
  except Refused:return {"status":"partial","lower":L,"upper":L+alive,"processed_lengths":h}
  L+=z
  if not tail or h==H:return {"status":"exact"if not tail else "interval","lower":L,"upper":L+tail,"processed_lengths":h+1}
  V=defaultdict(F)
  try:
   for (q,A),p in U.items():
    for k,b in G.edges[q]:
     me.charge("interval_edges");B=tuple(emat(e,b.byte,A,O,me)for e in b.rw.regs);s=b.dst,B
     if s not in V:me.charge("interval_states")
     V[s]+=p*b.weight
  except Refused:return {"status":"partial","lower":L,"upper":L+tail,"processed_lengths":h+1}
  U=V
 raise AssertionError("horizon")

def solve(W,P,O,meter=None,credit=False,route="auto",cache_limit=0,max_degree=None,interval_horizon=None,observer_credit=False):
 """Consumer-native exact route choice. Deterministic finite maps
 bypass every syntactic copy bound. For weighted score, copyless
 updates directly certify bounded per-register multiplicity; otherwise
 exact dependency ambiguity decision if admitted. Unbounded certificate
 does NOT exclude a finite observer-specific positive polynomial basis.
 Such route needs an explicit degree/state cap or interval fallback.
 """
 me=Meter()if meter is None else meter
 if route not in ("auto","monoid","polynomial","interval")or not uint(cache_limit)or max_degree is not None and not uint(max_degree):raise ValueError("route/budget")
 if observer_credit and (not credit or not getattr(O,"has_marks",False)or route in ("monoid","interval")):raise ValueError("exact marked observer requires polynomial route")
 if route=="monoid" and O.maps is None:raise ValueError("observer has no deterministic map route")
 if interval_horizon is not None and not uint(interval_horizon):raise ValueError("horizon")
 try:G=Product(W,P,me)
 except Refused as e:return {"status":"unresolved","reason":str(e),"counts":dict(me.count)}
 if route=="interval":
  if interval_horizon is None:raise ValueError("interval horizon")
  try:z=interval(G,O,interval_horizon)
  except Refused as e:return {"status":"unresolved","reason":str(e),"counts":dict(me.count)}
  return {**z,"route":"interval","counts":dict(me.count)}
 if route=="auto"and O.maps is not None and observer_credit:
  try:
   z,C,I=deterministic_consumer(G,O)
   return {"status":"exact","route":"monoid_marked","value":z,"credit":C,"observer_credit":True,"infinite_counts":I,"credit_status":"infinite"if I else "finite","counts":dict(me.count)}
  except Refused as e:reason=str(e)
  if interval_horizon is not None:
   try:z=interval(G,O,interval_horizon);return {**z,"route":"interval","credit_unresolved":True,"prior_refusal":reason,"counts":dict(me.count)}
   except Refused as e:reason=str(e)
  return {"status":"unresolved","reason":reason,"credit_unresolved":True,"counts":dict(me.count)}
 if route=="monoid"or route=="auto"and O.maps is not None and not observer_credit:
  try:N=monoid_network(G,O);z,C=N.value(credit);return {"status":"exact","route":"monoid","value":z,"credit":C,"counts":dict(me.count)}
  except Refused as e:reason=str(e)
  D={"status":"finite_observer_maps"}
 else:
  # For copyless globally simultaneous assignments, max per-register
  # future use never rises under reverse substitution.
  if all(copyless(b.rw,P.R)for _,b in G.steps):
   D={"status":"finite","certificate":"copyless"}
  else:
   try:D=demand_ambiguity(G)
   except Refused as e:D={"status":"unknown","reason":str(e)}
  # Exact observer-specific finite basis may exist even if unbounded
  # syntactic use. Prevent an uncapped potentially infinite closure.
  if D["status"]=="finite"or max_degree is not None or me.limits.get("linear_states")is not None:
   try:
    N,d=polynomial_network(G,O,cache_limit,max_degree,observer_credit);z,C=N.value(credit)
    return {"status":"exact","route":"polynomial","degree":d,"value":z,"credit":C,"observer_credit":bool(observer_credit),"demand":D,"counts":dict(me.count)}
   except Refused as e:reason=str(e)
  else:reason="no_finite_demand_certificate"
 if interval_horizon is not None:
  try:z=interval(G,O,interval_horizon);return {**z,"route":"interval","prior_refusal":reason,"demand":D,"credit_unresolved":bool(credit),"counts":dict(me.count)}
  except Refused as e:reason=str(e)
 return {"status":"unresolved","reason":reason,"demand":D,"counts":dict(me.count)}

class Serial:
 """SRS1 proper two-stage streaming semantic source, fully priced
 original regular source and both reusable model banks. Observation
 is external consumer query, not model payload."""
 def __init__(self,W,P,Q):
  if not isinstance(W,Word)or not isinstance(P,Register)or not isinstance(Q,Register):raise ValueError("serial")
  self.W=W;self.P=P;self.Q=Q;self.cp=b"SRS1"+blob(W.cp)+blob(P.cp)+blob(Q.cp)
 @classmethod
 def read(cls,b):
  if b[:4]!=b"SRS1":raise ValueError("magic")
  x,i=readblob(b,4);y,i=readblob(b,i);z,i=readblob(b,i)
  S=cls(Word.read(x),Register.read(y),Register.read(z))
  if i!=len(b)or S.cp!=b:raise ValueError("canonical")
  return S
 def observe(self,O,meter=None,credit=False,**kw):
  me=Meter()if meter is None else meter
  try:B=Pullback(self.Q,O,me)
  except Refused as e:return {"status":"unresolved","reason":str(e),"counts":dict(me.count)}
  return solve(self.W,self.P,B,me,credit=credit,observer_credit=credit,**kw)

def length_controls(G,O):
 """Actual source/program transition graph, optionally augmented by
 finite output-observer maps for an event-weighted length moment."""
 if O is None:
  return G.S,tuple(tuple((b.dst,b)for k,b in V)for V in G.edges),G.exits,G.init
 if O.maps is None:raise ValueError("deterministic observer")
 me=G.me;S=[];ids={};E=[];X=[];I={}
 def add(k):
  if k not in ids:
   me.charge("length_control_states");ids[k]=len(S);S.append(k);E.append([]);X.append([])
  return ids[k]
 A=tuple(emap(tuple(w),None,(),O)for w in G.P.initial)
 for q,p in G.init.items():I[add((q,A))]=p
 j=0
 while j<len(S):
  q,A=S[j]
  for x in G.exits[q]:
   me.charge("length_control_exits");z=x.weight*O.mapscore(emap(x.e,None,A,O))
   if z:X[j].append(Exit(x.e,z,x.marks))
  for k,b in G.edges[q]:
   me.charge("length_control_edges");B=tuple(emap(e,b.byte,A,O)for e in b.rw.regs);E[j].append((add((b.dst,B)),b))
  j+=1
 return S,E,X,I

def spectral_component(C,k,me,tag):
 """Exact finite SCC criterion for a nonnegative coefficient graph
 restricted to relevant positive source/exit paths."""
 J=C.C[k];Q=tuple(tuple(F(i==j)-C.A[i].get(j,ZERO)for j in J)for i in J)
 me.charge(tag,len(J)**2);x=None
 try:
  M=invert(Q,me)if len(J)>1 else ((ONE/Q[0][0],),)
  x=tuple(sum(v)for v in M)
  if any(v<=0 for v in x):return "no_positive_solution_to_I_minus_A_x_eq_1",x
 except (ValueError,ZeroDivisionError):return "singular_I_minus_A",None
 C.inv[k]=M;return None,x

def reachable(st,adj):
 Q=list(st);V=set(Q)
 while Q:
  i=Q.pop()
  for j in adj[i]:
   if j not in V:V.add(j);Q.append(j)
 return V

def expected_length(W,P,O=None,meter=None):
 """Exact finite/infinite expected output length for any proper
 stochastic register source. Optional regular event conditions on
 its actual output. Affine nonnegative length update; retain only
 coefficient paths from nonzero actual initial to positive exit.
 A relevant SCC converges iff (I-A)x=1 has positive solution.
 """
 me=Meter()if meter is None else meter
 try:
  G=Product(W,P,me);S,E,X,I=length_controls(G,O);R=P.R+1;N=len(S)*R
  me.charge("length_coefficients",N)
  A=[defaultdict(F)for _ in range(N)];b=[ZERO]*N;alpha=[ZERO]*N
  for q,p in I.items():
   alpha[q*R]=p
   for j,w in enumerate(P.initial):alpha[q*R+j+1]=p*len(w)
  for q,V in enumerate(X):
   for ex in V:
    b[q*R]+=ex.weight*sum(t>=0 for t in ex.e)
    for j,m in enumerate(profile(ex.e,P.R)):
     if m:b[q*R+j+1]+=ex.weight*m
  def add(i,j,w):
   if w:
    me.charge("length_coefficient_edges");A[i][j]+=w
  for q,V in enumerate(E):
   for d,e in V:
    p=e.weight;add(q*R,d*R,p)
    for j,ex in enumerate(e.rw.regs):
     add(q*R,d*R+j+1,p*sum(t>=0 for t in ex))
     for i,m in enumerate(profile(ex,P.R)):
      if m:add(q*R+i+1,d*R+j+1,p*m)
  B=[set()for _ in A]
  for i,row in enumerate(A):
   for j in row:B[j].add(i)
  live=tuple(sorted(reachable((i for i,v in enumerate(alpha)if v),A)&reachable((i for i,v in enumerate(b)if v),B)))
  mp={v:i for i,v in enumerate(live)};me.charge("length_live_coefficients",len(live))
  C=Closure(tuple(tuple((mp[j],w,())for j,w in A[i].items()if j in mp)for i in live),me)
  for k,J in enumerate(C.C):
   reason,x=spectral_component(C,k,me,"length_spectral_cells")
   if reason is not None:
    return {"status":"infinite","witness":tuple((S[live[i]//R],live[i]%R)for i in J),"reason":reason,"solution":x,"counts":dict(me.count)}
  z=sum(alpha[i]*v for i,v in zip(live,C.solve(tuple(b[i]for i in live))))
  out={"status":"finite","weighted_length":z}
  if O is None:out["expected_length"]=z
  else:
   # Same augmented controls, actual scalar event probability; not
   # a length-normalized approximate law.
   C0=Closure(tuple(tuple((d,e.weight,())for d,e in V)for V in E),me)
   v=C0.solve(tuple(sum(x.weight for x in V)for V in X));p=sum(a*v[q]for q,a in I.items())
   out["event_probability"]=p;out["expected_length"]=z/p if p else None
  return {**out,"counts":dict(me.count)}
 except Refused as e:return {"status":"unresolved","reason":str(e),"counts":dict(me.count)}

def annotation(e,c,A,h,O,me):
 """Deterministic effective consumer map plus additive expected-mark
 annotation. Returns final state, old register uses (reg,start)
 and actual literal-transition marks. Every used byte is consumed once."""
 q=h;V=Counter();C=defaultdict(F)
 for t in e:
  me.charge("annotation_symbols")
  if t<0:
   r=-t-1;V[r,q]+=1;q=A[r][q]
  else:
   k=c if t==IN else t;row=O.marked_sparse(k)[q]
   if len(row)!=1 or row[0][1].mass!=1:raise AssertionError("non-deterministic marked map")
   q,w=row[0]
   for key,v in w.counts:C[key]+=v
 return q,V,dict(C)

def deterministic_consumer(G,O):
 """Exact regular event AND actual all-use downstream marks under a
 deterministic effective observer map. Arbitrary copyful producer.
 A proper finite input guarantees finite producer counts, not finite
 consumer count. Each divergent marked coordinate reported explicitly.
 """
 if O.maps is None or not getattr(O,"has_marks",False):raise ValueError("marked deterministic consumer")
 me=G.me;S,E,X,I=length_controls(G,O)
 C0=Closure(tuple(tuple((d,b.weight,())for d,b in Q)for Q in E),me)
 beta=C0.solve(tuple(sum(x.weight for x in Q)for Q in X));z=sum(p*beta[q]for q,p in I.items())
 if not z:return z,{},()
 alpha=[ZERO]*len(S)
 for q,p in I.items():alpha[q]=p
 occ=C0.solve(tuple(alpha),True);N=defaultdict(F)
 for q,p in I.items():
  s,m=S[q];N["source_initial",G.S[s][0]]+=p*beta[q]
 for q,Q in enumerate(E):
  for d,b in Q:
   w=occ[q]*b.weight*beta[d]
   for k in b.marks:N[k]+=w
  for ex in X[q]:
   for k in ex.marks:N[k]+=occ[q]*ex.weight
 R=G.P.R;K=O.K;L=R*K;M=len(S)*L;me.charge("annotation_coefficients",M)
 V=[defaultdict(F)for _ in range(M)];seed=[ZERO]*M;birth=[defaultdict(F)for _ in range(M)]
 def ix(q,r,h):return q*L+r*K+h
 def add_edge(i,j,w):
  if w:
   me.charge("annotation_edges");V[i][j]+=w
 def add_birth(j,C,w):
  for k,v in C.items():
   if w*v:
    if k not in birth[j]:me.charge("annotation_birth_marks")
    birth[j][k]+=w*v
 # Actual initial literal origins.
 for q,p in I.items():
  for r,u in enumerate(G.P.initial):
   for h in range(K):
    y,U,B=annotation(tuple(u),None,(),h,O,me);add_birth(ix(q,r,h),B,p)
 # Every update copies old contributions linearly and creates new
 # literal origins, weighted by actual proper controller occupancy.
 for q,Q in enumerate(E):
  s,A=S[q]
  for d,b in Q:
   for r,e in enumerate(b.rw.regs):
    for h in range(K):
     y,U,B=annotation(e,b.byte,A,h,O,me);j=ix(d,r,h)
     for (r0,h0),mult in U.items():add_edge(ix(q,r0,h0),j,b.weight*mult)
     add_birth(j,B,occ[q]*b.weight)
  # Actual terminal source/producer choices: acceptance determined by
  # effective final state, not by hidden marks along deterministic maps.
  for ex in G.exits[s]:
   for h,p in enumerate(O.a):
    if not p:continue
    y,U,B=annotation(ex.e,None,A,h,O,me);w=ex.weight*p;v=w*O.v[y]
    for (r,h0),mult in U.items():seed[ix(q,r,h0)]+=v*mult
    for k,c in B.items():N[k]+=occ[q]*v*c
    for k,c in O.final_mark(y).counts:N[k]+=occ[q]*w*c
 rev=[set()for _ in V]
 for i,Q in enumerate(V):
  for j,w in Q.items():rev[j].add(i)
 live=tuple(sorted(reachable((i for i,C in enumerate(birth)if C),V)&reachable((i for i,w in enumerate(seed)if w),rev)))
 mp={i:j for j,i in enumerate(live)}
 C=Closure(tuple(tuple((mp[j],w,())for j,w in V[i].items()if j in mp)for i in live),me)
 bad=set()
 for k,J in enumerate(C.C):
  reason,_=spectral_component(C,k,me,"annotation_spectral_cells")
  if reason is not None:bad.update(J)
 # Only origins that reach a divergent relevant SCC are infinite.
 # All other nodes have no edge to this skipped upstream set.
 skip=reachable(bad,C.B);inf=set()
 for j in skip:inf.update(birth[live[j]])
 D=C.solve(tuple(seed[i]for i in live),skip=skip)
 for j,i in enumerate(live):
  if j in skip:continue
  for k,v in birth[i].items():N[k]+=v*D[j]
 return z,{k:v/z for k,v in N.items()if v and k not in inf},tuple(sorted(inf,key=repr))
