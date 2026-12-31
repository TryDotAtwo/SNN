"""LVM1: learned variable-arity finite byte-address program source.
No predefined arithmetic/function names. Generic memory/effect operations,
all control and output rows arbitrary low-bit program weights.
"""
from latent_frame import *
from dataclasses import dataclass
from types import MappingProxyType

HALT,READ_F,READ_B,SEEK_F,SEEK_B,EMIT,LAST,JUMP=range(8)
EOF=256;BOS=257;DEFAULT=-1

@dataclass(frozen=True,order=True)
class Ins:
 kind:int
 arg:int=0
 dst:int=0
 def valid(self,K,R):
  if any(not isinstance(x,int)or isinstance(x,bool)for x in (self.kind,self.arg,self.dst))or not 0<=self.kind<=7 or not 0<=self.dst<K:raise ValueError("instruction")
  if self.kind in (READ_F,READ_B,SEEK_F,SEEK_B):
   if not 0<=self.arg<R:raise ValueError("address")
  elif self.kind==EMIT:
   if not 0<=self.arg<=255:raise ValueError("byte")
  elif self.arg!=0:raise ValueError("canonical unused operand")
  if self.kind==HALT and self.dst:raise ValueError("canonical halt")
 def wire(self):return u(self.kind)+u(self.arg)+u(self.dst)

def prow(row,D,K,R):
 A=Counter()
 for a,t in row:
  if not isinstance(a,Ins)or not isinstance(t,int)or isinstance(t,bool)or t<0:raise ValueError("row")
  a.valid(K,R)
  if t:A[a]+=t
 if sum(A.values())!=D:raise ValueError("row normalization")
 return tuple(sorted(A.items()))
def prowwire(k,R):
 q,last=k;return u(q)+u(last+1)+u(len(R))+b"".join(a.wire()+u(t)for a,t in R)

def edge_summary(w,H):
 """Canonical arbitrary-word summary for at most H end-relative moves.
 Long lengths saturate; middle cannot be read by this ABI."""
 if w is None:w=b""
 if not isinstance(w,bytes)or not isinstance(H,int)or isinstance(H,bool)or H<0:raise ValueError("summary")
 if len(w)<=2*H:return w
 return w[:H]+b"\0"+(w[-H:]if H else b"")
def summary_cat(a,b,H):return edge_summary(a+b,H)

@dataclass(frozen=True)
class Prepared:
 """Trusted causal result of Program.prepare, not self-authenticating
 original-spelling proof after discarding middle bytes."""
 fuel:int
 words:tuple
 lengths:tuple

class Program:
 def __setattr__(self,k,v):
  if getattr(self,"_sealed",False):raise AttributeError("immutable program")
  object.__setattr__(self,k,v)
 def __init__(self,K,R,b,base,coeff,fallback,roots,rows):
  if any(not isinstance(v,int)or isinstance(v,bool)for v in (K,R,b,base,fallback))or K<1 or R<0 or b<0 or base<1 or not 0<=fallback<=255:raise ValueError("shape")
  self.K=K;self.R=R;self.b=b;self.D=1<<b;self.base=base;self.fallback=fallback
  self.coeff=tuple(coeff);self.roots=tuple(roots)
  if len(self.coeff)!=R or any(not isinstance(c,int)or isinstance(c,bool)or c<0 for c in self.coeff):raise ValueError("fuel coefficients")
  if not self.roots or any(not isinstance(q,int)or isinstance(q,bool)or not 0<=q<K for q in self.roots):raise ValueError("roots")
  A={}
  for (q,last),row in rows.items():
   if any(not isinstance(x,int)or isinstance(x,bool)for x in (q,last))or not 0<=q<K or not DEFAULT<=last<=BOS:raise ValueError("row key")
   A[q,last]=prow(row,self.D,K,R)
  if any((q,DEFAULT)not in A for q in range(K)):raise ValueError("default row")
  self.rows=MappingProxyType(A);self.keys=tuple(sorted(A))
  self.cp=self.pack();self._sealed=True
 def fuel(self,lengths):
  L=tuple(lengths)
  if len(L)!=self.R or any(not isinstance(n,int)or isinstance(n,bool)or n<0 for n in L):raise ValueError("lengths")
  return self.base+sum(c*n for c,n in zip(self.coeff,L))
 def key(self,q,last):return (q,last)if (q,last)in self.rows else (q,DEFAULT)
 def prepare(self,caps,summary=True):
  C=tuple(b""if x is None else x for x in caps)
  if len(C)!=self.R or any(not isinstance(x,bytes)for x in C):raise ValueError("capture values")
  L=tuple(map(len,C));H=self.fuel(L)
  return Prepared(H,tuple(edge_summary(w,H)for w in C)if summary else C,L)
 def header(self):
  return b"LVM1"+b"".join(u(v)for v in (self.K,self.R,self.b,self.base,self.fallback,len(self.roots),len(self.rows)))+b"".join(u(v)for v in self.coeff+self.roots)
 def pack(self):return self.header()+b"".join(prowwire(k,self.rows[k])for k in self.keys)
 @classmethod
 def read(cls,b):
  if b[:4]!=b"LVM1":raise ValueError("magic")
  i=4
  def take():
   nonlocal i
   x,i=get(b,i);return x
  K,R,p,H,f,A,N=(take()for _ in range(7));coef=tuple(take()for _ in range(R));roots=tuple(take()for _ in range(A));rows={}
  for _ in range(N):
   q,last=take(),take()-1
   if (q,last)in rows:raise ValueError("duplicate")
   rows[q,last]=tuple((Ins(*(take()for _ in range(3))),take())for _ in range(take()))
  P=cls(K,R,p,H,coef,f,roots,rows)
  if i!=len(b)or P.pack()!=b:raise ValueError("canonical")
  return P
 def changed(self,rows):return Program(self.K,self.R,self.b,self.base,self.coeff,self.fallback,self.roots,rows)
 def law(self,caps,root=0,meter=None,summary=True):return Law(self,self.prepare(caps,summary),root,meter)
 def bank(self,meter=None,cache_limit=0):
  """Provider IDs 1..len(roots). Optional named cache entry cap (0=no
  persistent cache); actual capture source/outer model memory separate."""
  if not isinstance(cache_limit,int)or cache_limit<0:raise ValueError("cache")
  C={}
  def getlaw(root):
   def p(h,caps):
    A=self.prepare(caps);key=(root,A.fuel,A.words)
    if key in C:return C[key]
    L=Law(self,A,root,meter)
    if cache_limit and len(C)<cache_limit:C[key]=L
    return L
   return p
  return {r+1:getlaw(r)for r in range(len(self.roots))}

class PMenu:
 """Finite shared program row choices; fixed shape/fuel/address/root
 interface. Other program topologies/arity are separately priced."""
 def __init__(self,P,options=None):
  self.P=P;options={}if options is None else options
  if set(options)-set(P.keys):raise ValueError("row dispatch")
  self.rows={}
  for k in P.keys:
   R=tuple(dict.fromkeys(prow(row,P.D,P.K,P.R)for row in options.get(k,(P.rows[k],))))
   if not R:raise ValueError("empty program menu")
   self.rows[k]=R
  self.arms={k:tuple(sorted({a for row in O for a,t in row}))for k,O in self.rows.items()}
 def fee(self,R):return len(self.P.header())+sum(min(len(prowwire(k,row))for row in O)for k,O in R.items())
 def realize(self,R):return self.P.changed({k:O[0]for k,O in R.items()})

@dataclass(frozen=True)
class End:
 length:int # -1 mismatch; otherwise complete/prefix endpoint

class PChart:
 """Finite exact program graph for one frozen capture invocation.
 Weighted endpoint mode: payoff[j] on complete observed-prefix length j
 before horizon; payoff[n] on reaching horizon (complete or strict).
 STOP-only mode: exactly observed complete word, not mere prefix.
 Row options local adaptive max is an upper, never emitted program.
 """
 def __init__(self,menu,caps,root,w,payoff=None,stop=False,meter=None):
  P=self.P=menu.P;self.menu=menu;self.meter=Meter()if meter is None else meter
  if not isinstance(w,bytes)or not isinstance(root,int)or isinstance(root,bool)or not 0<=root<len(P.roots):raise ValueError("query")
  A=caps if isinstance(caps,Prepared)else P.prepare(caps);self.caps=A;H=A.fuel
  if not isinstance(H,int)or H<1 or len(A.words)!=P.R or len(A.lengths)!=P.R or H!=P.fuel(A.lengths):raise ValueError("prepared contract")
  if any(not isinstance(x,bytes)or not isinstance(n,int)or n<0 or len(x)!=min(n,2*H+1)and len(x)!=n for x,n in zip(A.words,A.lengths)):raise ValueError("prepared summaries")
  self.meter.charge("invocations");self.meter.charge("fuel_budget",H);self.meter.charge("input_payload",sum(map(len,A.words)))
  n=len(w);self.w=w;self.stop=bool(stop)
  if stop:
   if payoff is not None:raise ValueError("STOP or endpoint payoff")
   V=None
  else:
   V=None if payoff is None else tuple(exact(x)for x in payoff)
   if V is not None and (len(V)!=n+1 or any(v<0 for v in V)):raise ValueError("endpoint payoff")
  self.payoff=V
  X=A.words;levels={};self.states=[];self.edges=[];self.keys=[];self.order=[]
  Z=F(0)if stop else End(-1)
  def emitted(r,c):
   return r+1 if r<n and w[r]==c else None
  def end(r):
   if not r:
    r=emitted(0,P.fallback)
    if r is None:return Z
   return F(r==n)if stop else End(r)
  def node(f,s):
   r=s[3]
   if not stop and r==n:return End(n)
   if f==0:return end(r)
   L=levels.setdefault(f,{})
   if s not in L:
    self.meter.charge("program_nodes");L[s]=len(self.states);self.states.append((f,s));self.edges.append(None);self.keys.append(None)
   return L[s]
  self.root=node(H,(P.roots[root],BOS,(0,)*P.R,0))
  def act(f,s,a):
   q,last,ptr,r=s;c=None;k=a.kind;j=a.arg
   if k==HALT:return end(r)
   if k in (READ_F,READ_B,SEEK_F,SEEK_B):
    z=list(ptr);pos=z[j];x=X[j]
    if k==READ_F:
     if pos<len(x):last=x[pos];z[j]=pos+1
     else:last=EOF
    elif k==READ_B:
     if pos>0:last=x[pos-1];z[j]=pos-1
     else:last=EOF
    elif k==SEEK_F:z[j]=0
    else:z[j]=len(x)
    ptr=tuple(z)
   elif k==EMIT:c=j
   elif k==LAST:c=last if last<256 else P.fallback
   if c is not None:
    r=emitted(r,c)
    if r is None:return Z
   return node(f-1,(a.dst,last,ptr,r))
  # Fuel strictly decreases every instruction, including silent.
  # Sparse levels avoid allocating huge admitted fuel horizon in advance.
  f=H
  while levels:
   L=levels.pop(f,{})
   for s,x in L.items():
    self.order.append(x);k=P.key(s[0],s[1]);self.keys[x]=k;E={}
    for a in menu.arms[k]:
     self.meter.charge("program_edges");E[a]=act(f,s,a)
    self.edges[x]=E
   f-=1
 def _resolver(self,payoff):
  if self.stop:
   if payoff is not None:raise ValueError("STOP-only")
   return lambda y:y
  V=self.payoff if payoff is None else payoff
  if V is None:raise ValueError("endpoint payoff required")
  if not callable(V):
   V=tuple(exact(v)for v in V)
   if len(V)!=len(self.w)+1 or any(v<0 for v in V):raise ValueError("payoff")
  cache={}
  def term(y):
   if y.length<0:return F(0)
   if y.length not in cache:
    z=exact(V(y.length)if callable(V)else V[y.length])
    if z<0:raise ValueError("negative payoff")
    cache[y.length]=z
   return cache[y.length]
  return term
 def _back(self,R,upper=False,forbid=None,payoff=None):
  V=[F(0)]*len(self.states);D=self.P.D;term=self._resolver(payoff)
  def child(y):return V[y]if isinstance(y,int)else term(y)
  for x in reversed(self.order):
   k=self.keys[x];options=R[k]if upper else (R[k],);E=self.edges[x]
   def vv(a):
    return F(0)if forbid is not None and a.kind in (READ_F,READ_B)and a.arg==forbid else child(E[a])
   V[x]=max(sum((F(t,D)*vv(a)for a,t in row),F(0))for row in options)
   self.meter.charge("program_value_nodes")
  return child(self.root),V,term
 def value(self,rows=None,credit=False,visited=False,forbid=None,payoff=None):
  R=self.P.rows if rows is None else rows
  Z,V,term=self._back(R,False,forbid,payoff)
  if not credit:return Z
  if forbid is not None:raise ValueError("credit of unmasked law")
  if not Z:raise ValueError("zero event payoff")
  A=[F(0)]*len(V);N=defaultdict(F);D=self.P.D
  if isinstance(self.root,int):A[self.root]=F(1)
  for x in self.order:
   k=self.keys[x]
   for a,t in R[k]:
    p=A[x]*F(t,D);y=self.edges[x][a];v=V[y]if isinstance(y,int)else term(y)
    N[k,a]+=p*v/Z
    if isinstance(y,int):A[y]+=p
  out={"counts":dict(N)}
  if visited:out["read_probability"]={i:1-self._back(R,False,i,payoff)[0]/Z for i in range(self.P.R)}
  return Z,out
 def upper(self,R=None,payoff=None):return self._back(self.menu.rows if R is None else R,True,None,payoff)[0]
 def endpoint_vector(self,rows=None):
  """Single exact forward pass: matching complete endpoints before
  horizon, total strict+complete prefix at horizon. No independent
  endpoint overcount; discarded mismatching mass not renormalized."""
  if self.stop:raise ValueError("weighted endpoint graph required")
  R=self.P.rows if rows is None else rows;D=self.P.D;A=[F(0)]*len(self.states);T=defaultdict(F)
  def add(y,m):
   if isinstance(y,int):A[y]+=m
   elif y.length>=0:T[y.length]+=m
  add(self.root,F(1))
  for x in self.order:
   for a,t in R[self.keys[x]]:add(self.edges[x][a],A[x]*F(t,D))
   self.meter.charge("program_vector_nodes")
  if sum(T.values())>1:raise AssertionError("endpoint mass")
  return {j:p for j,p in T.items()if p}

class Law:
 """Immutable semantic word law, hash/equality by exact CP, root and
 actual fuel+edge representative. Cached computation is not free state."""
 def __init__(self,P,A,root,meter=None):
  if not isinstance(root,int)or isinstance(root,bool)or not 0<=root<len(P.roots):raise ValueError("root")
  self.P=P;self.A=A;self.root=root;self.meter=Meter()if meter is None else meter;self._key=(P.cp,root,A.fuel,A.words);self.cache={}
 def __hash__(self):return hash(self._key)
 def __eq__(self,other):return isinstance(other,Law)and self._key==other._key
 def mass(self,w,kind):
  if not isinstance(w,bytes)or kind not in ("prefix","stop"):raise ValueError("query")
  if not w:return F(kind=="prefix")
  if len(w)>self.A.fuel:return F(0)
  k=w,kind
  if k not in self.cache:
   payoff=(F(0),)*len(w)+(F(1),)if kind=="prefix"else None
   C=PChart(PMenu(self.P),self.A,self.root,w,payoff,kind=="stop",self.meter)
   z=C.value();self.meter.charge("law_cache_records");self.cache[k]=z
  return self.cache[k]
 def reward(self,w,payoff,menu=None,upper=False,credit=False,visited=False):
  M=PMenu(self.P)if menu is None else menu
  if M.P.cp!=self.P.cp:raise ValueError("program shape/bank mismatch")
  C=PChart(M,self.A,self.root,w,payoff,False,self.meter)
  if upper:
   if credit:raise ValueError("adaptive upper not posterior")
   return C.upper()
  return C.value(credit=credit,visited=visited)
