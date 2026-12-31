"""Boundary-neutral latent raw event grammar with causal captures.
No declared internal frames. Exact external-prefix law (finite documents
can use a common public STOP hazard at every byte). Source reference.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict, Counter
from numbers import Rational
from itertools import product
from math import prod

class Refused(RuntimeError): pass

def exact(x):
 if isinstance(x,bool) or not isinstance(x,Rational):raise ValueError("exact rational required")
 return F(x)

def u(n):
 if not isinstance(n,int) or isinstance(n,bool) or n<0:raise ValueError("uint")
 out=bytearray()
 while n>=128:out.append(128+(n&127));n>>=7
 out.append(n);return bytes(out)

def get(b,i):
 n=k=0;j=i
 while i<len(b):
  x=b[i];i+=1;n|=(x&127)<<k
  if x<128:
   if b[j:i]!=u(n):raise ValueError("noncanonical uint")
   return n,i
  k+=7
 raise ValueError("truncated uint")

def blob(x):return u(len(x))+x
def readblob(b,i):
 n,i=get(b,i)
 if i+n>len(b):raise ValueError("truncated blob")
 return b[i:i+n],i+n

@dataclass(frozen=True,order=True)
class Action:
 dst:int
 effect:int=0 # keep, capture, clear, clear-all, append
 slot:int=0
 kind:int=0 # fixed length / geometric positive hazard tickets
 duration:int=1
 provider:int=0 # 0 means ordinary shadow only; otherwise frozen bank id
 gate:int=0 # positive shared activation group index
 def wire(self):return b"".join(u(v) for v in (self.dst,self.effect,self.slot,self.kind,self.duration,self.provider,self.gate))
 def validate(self,K,R,D,G):
  if any(not isinstance(v,int) or isinstance(v,bool) for v in (self.dst,self.effect,self.slot,self.kind,self.duration,self.provider,self.gate)):raise ValueError("integer action")
  if not 0<=self.dst<K or not 0<=self.effect<=4 or self.kind not in (0,1) or self.duration<1 or (self.kind==1 and self.duration>D):raise ValueError("action")
  if self.effect in (1,2,4):
   if not 0<=self.slot<R:raise ValueError("capture slot")
  elif self.slot!=0:raise ValueError("canonical slot")
  if self.provider<0 or not 0<=self.gate<G or bool(self.provider)!=bool(self.gate):raise ValueError("provider/gate")
 def finish(self,caps,w):
  if self.effect==0:return (self.dst,caps)
  if self.effect==3:return (self.dst,(None,)*len(caps))
  c=list(caps)
  if self.effect==1:c[self.slot]=w
  elif self.effect==2:c[self.slot]=None
  else:c[self.slot]=(c[self.slot] or b"")+w
  return (self.dst,tuple(c))
 def shadow(self,l,D): # complete length l
  if self.kind==0:return F(l==self.duration)
  p=F(self.duration,D);return p*(1-p)**(l-1)
 def tail(self,l,D): # duration >= l, includes terminal completion
  if self.kind==0:return F(l<=self.duration)
  return (1-F(self.duration,D))**(l-1)

def normrow(row,D):
 r=Counter()
 for a,w in row:
  if not isinstance(a,Action) or not isinstance(w,int) or isinstance(w,bool) or w<0:raise ValueError("row")
  if w:r[a]+=w
 if sum(r.values())!=D:raise ValueError("row total")
 return tuple(sorted(r.items()))

def rowwire(key,row):
 q,h=key
 return u(q)+blob(h)+u(len(row))+b"".join(a.wire()+u(w) for a,w in row)

class Model:
 def __init__(self,K,R,b,gates,rows):
  if any(not isinstance(v,int) or isinstance(v,bool) for v in (K,R,b)) or K<1 or R<0 or b<0:raise ValueError("shape")
  self.K=K;self.R=R;self.b=b;self.D=1<<b
  self.gates=tuple(gates)
  if not self.gates or self.gates[0]!=0 or any(not isinstance(v,int)or isinstance(v,bool)or not 0<=v<self.D for v in self.gates):raise ValueError("gate")
  self.rows={}
  for (q,h),row in rows.items():
   if not isinstance(q,int) or isinstance(q,bool)or not 0<=q<K or not isinstance(h,bytes):raise ValueError("row key")
   r=normrow(row,self.D)
   for a,w in r:a.validate(K,R,self.D,len(self.gates))
   self.rows[q,h]=r
  if any((q,b"") not in self.rows for q in range(K)):raise ValueError("missing default")
  self.keys=tuple(sorted(self.rows));self.byq=tuple(tuple(sorted((k for k in self.keys if k[0]==q),key=lambda k:(-len(k[1]),k[1]))) for q in range(K))
 @property
 def initial(self):return (0,(None,)*self.R)
 def key(self,h,q):
  return next(k for k in self.byq[q] if h.endswith(k[1]))
 def header(self):return b"FRA1"+u(self.K)+u(self.R)+u(self.b)+u(len(self.gates)-1)+u(len(self.rows))
 def pack(self):return self.header()+b"".join(u(v) for v in self.gates[1:])+b"".join(rowwire(k,self.rows[k]) for k in self.keys)
 @classmethod
 def read(cls,b):
  if b[:4]!=b"FRA1":raise ValueError("magic")
  i=4
  def take():
   nonlocal i
   x,i=get(b,i);return x
  K,R,prec,G,N=(take() for _ in range(5));g=(0,)+tuple(take() for _ in range(G));rows={}
  for _ in range(N):
   q=take();h,i=readblob(b,i);r=[]
   for _ in range(take()):r.append((Action(*(take() for _ in range(7))),take()))
   if (q,h)in rows:raise ValueError("duplicate row")
   rows[q,h]=tuple(r)
  M=cls(K,R,prec,g,rows)
  if i!=len(b)or M.pack()!=b:raise ValueError("canonical wire")
  return M
 def changed(self,rows=None,gates=None):return Model(self.K,self.R,self.b,self.gates if gates is None else gates,self.rows if rows is None else rows)

@dataclass(frozen=True)
class Flat:
 """Exact proper nonempty finite-word provider. Equality is extensional."""
 items:tuple
 def __post_init__(self):
  d=defaultdict(F)
  for w,p in self.items:
   p=exact(p)
   if not isinstance(w,bytes)or not w or p<0:raise ValueError("word")
   if p:d[w]+=p
  if sum(d.values())!=1:raise ValueError("improper law")
  object.__setattr__(self,"items",tuple(sorted(d.items())))
 def mass(self,w,kind):
  if kind=="stop":return sum((p for v,p in self.items if v==w),F(0))
  if kind=="prefix":return sum((p for v,p in self.items if v.startswith(w)),F(0))
  raise ValueError("kind")

class Meter:
 """Named records and work only; no full RAM, bit-limb or wall guarantee."""
 def __init__(self,limits=None):self.limits={} if limits is None else dict(limits);self.count=Counter()
 def charge(self,k,n=1):
  z=self.count[k]+n
  if k in self.limits and z>self.limits[k]:raise Refused(k)
  self.count[k]=z

class Menu:
 """Fixed causal row dispatch, finite independent row/gate choices.
 Any support in an option can be born. All code fields are charged."""
 def __init__(self,M,row_options=None,gate_options=None,extra_bytes=0):
  self.M=M;self.extra=extra_bytes
  if not isinstance(extra_bytes,int)or extra_bytes<0:raise ValueError("extra fee")
  row_options={} if row_options is None else row_options
  if set(row_options)-set(M.keys):raise ValueError("new dispatch key requires new menu")
  self.rows={}
  for k in M.keys:
   O=tuple(dict.fromkeys(normrow(r,M.D)for r in row_options.get(k,(M.rows[k],))))
   if not O:raise ValueError("empty row menu")
   for r in O:
    for a,w in r:a.validate(M.K,M.R,M.D,len(M.gates))
   self.rows[k]=O
  gate_options={} if gate_options is None else gate_options
  if set(gate_options)-set(range(1,len(M.gates))):raise ValueError("gate keys")
  self.gates={g:tuple(sorted(set(gate_options.get(g,(M.gates[g],)))))for g in range(1,len(M.gates))}
  if any(not O or any(not isinstance(v,int)or isinstance(v,bool)or not 0<=v<M.D for v in O)for O in self.gates.values()):raise ValueError("gate menu")
  self.arms={k:tuple(sorted({a for r in O for a,w in r}))for k,O in self.rows.items()}
 def fee(self,R,G):
  return len(self.M.header())+self.extra+sum(min(len(rowwire(k,r))for r in O)for k,O in R.items())+sum(min(len(u(v))for v in O)for O in G.values())
 def realize(self,R,G):return self.M.changed({k:O[0]for k,O in R.items()},(0,)+tuple(G[g][0]for g in self.gates))

class Chart:
 """Union of all potentially reachable boundary/capture states for a
 fixed raw external-prefix tape. No latent record boundaries supplied.
 mode seed: construct shadow support only, native local reward still exact.
 base(h,byte) = proper causal conditional byte probability. provider bank
 index maps to pure callback(h,caps)-> immutable nonempty law or None.
 In chart only, future observed suffix used to score already frozen offer.
 """
 def __init__(self,menu,w,base,providers,seed=False,meter=None):
  if not isinstance(w,bytes):raise ValueError("bytes")
  self.menu=menu;self.M=menu.M;self.w=w;self.seed=seed;self.meter=Meter()if meter is None else meter;self.n=len(w)
  N=self.n;D=self.M.D
  self.meter.charge("tape_bytes",N);self.meter.charge("positions",N)
  self.level=[{}for _ in range(N)];self.states=[];self.edges=[];self.keys=[];self.bonus=[];self.pref=[F(1)]
  for i,c in enumerate(w):
   self.meter.charge("base_calls");p=exact(base(w[:i],c))
   if not 0<p<=1:raise ValueError("positive observed base path required")
   self.pref.append(self.pref[-1]*p)
  def node(i,s):
   if i==N:return -1
   m=self.level[i]
   if s not in m:
    self.meter.charge("nodes")
    self.meter.charge("capture_bytes",sum(len(x)for x in s[1]if x is not None))
    m[s]=len(self.states);self.states.append((i,s));self.edges.append(None);self.keys.append(None);self.bonus.append(None)
   return m[s]
  self.root=node(0,self.M.initial);self.order=[]
  for i,level in enumerate(self.level):
   # Reuse every immutable causal offer and its match vector across all
   # action/hidden-control alternatives with same captures and provider.
   native_cache={};shadow_cache={}
   def shadow(a):
    key=(a.kind,a.duration)
    if key not in shadow_cache:
     if a.kind==0:
      S={min(i+a.duration,N):F(1)}
     elif a.duration==D:S={i+1:F(1)}
     else:
      p=F(a.duration,D);z=F(1);S={}
      for j in range(i+1,N+1):
       self.meter.charge("duration_coefficients")
       S[j]=z if j==N else p*z;z*=1-p
     if sum(S.values())!=1:raise AssertionError("shadow normalization")
     self.meter.charge("shadow_cache_records",len(S));shadow_cache[key]=S
    return shadow_cache[key]
   def native(a,caps):
    if not a.provider:return None
    key=(a.provider,caps)
    if key not in native_cache:
     self.meter.charge("offers")
     if a.provider not in providers:raise ValueError("missing provider")
     law=providers[a.provider](w[:i],caps)
     if law is None:native_cache[key]=None;return None
     self.meter.charge("oracle_calls",2)
     if exact(law.mass(b"","prefix"))!=1 or exact(law.mass(b"","stop"))!=0:raise ValueError("proper nonempty provider contract")
     Ncoef={};strict=F(1)
     for j in range(i+1,N+1):
      self.meter.charge("oracle_calls")
      p=exact(law.mass(w[i:j],"prefix"))
      if not 0<=p<=strict:raise ValueError("prefix mass")
      if not p:break
      if j==N:m=p
      else:
       self.meter.charge("oracle_calls");m=exact(law.mass(w[i:j],"stop"))
       if not 0<=m<=p:raise ValueError("complete mass")
      if m:Ncoef[j]=m*self.pref[i]/self.pref[j]
      strict=p-m
      if not strict:break
     self.meter.charge("native_cache_records",len(Ncoef));native_cache[key]=Ncoef
    return native_cache[key]
   for s,x in level.items():
    self.order.append(x);q,caps=s;k=self.M.key(w[:i],q);self.keys[x]=k;E={};B={}
    for a in menu.arms[k]:
     self.meter.charge("arms");S=shadow(a);R=native(a,caps)
     if R is None:R=S
     B[a]=sum(R.values(),F(0))-1;arcs=[]
     for j in sorted(S.keys() if seed else S.keys()|R.keys()):
      ds=S.get(j,F(0));dn=F(0)if seed else R.get(j,F(0))
      if ds or dn:
       self.meter.charge("arcs")
       dst=node(j,a.finish(caps,w[i:j]))if j<N else -1
       arcs.append((dst,ds,dn))
     E[a]=tuple(arcs)
    self.edges[x]=E;self.bonus[x]=B
 def value(self,rows,gates,credit=False):
  if self.seed:raise ValueError("seed chart lacks native destination support")
  if self.root==-1:return (F(1),{}, {}, {})if credit else F(1)
  D=self.M.D;V=[F(0)]*len(self.states)
  def child(y):return F(1)if y==-1 else V[y]
  for x in reversed(self.order):
   V[x]=sum((F(w,D)*sum(((1-F(gates[a.gate],D))*s+F(gates[a.gate],D)*r)*child(y) for y,s,r in self.edges[x][a])for a,w in rows[self.keys[x]]),F(0))
  Z=V[self.root]
  if not credit:return Z
  if Z<=0:raise ValueError("impossible observed prefix")
  A=[F(0)]*len(V);A[self.root]=F(1);RC=defaultdict(F);GC=defaultdict(F);DC=defaultdict(F)
  for x in self.order:
   k=self.keys[x]
   for a,w in rows[k]:
    h=F(gates[a.gate],D);m=A[x]*F(w,D)
    sV=rV=F(0)
    for y,s,r in self.edges[x][a]:
     if y!=-1:A[y]+=m*((1-h)*s+h*r)
     sV+=s*child(y);rV+=r*child(y)
    RC[k,a]+=m*((1-h)*sV+h*rV)/Z
    if a.gate:
     GC[a.gate,0]+=m*(1-h)*sV/Z;GC[a.gate,1]+=m*h*rV/Z
     DC[a.gate]+=m*(rV-sV)/Z
  return Z,dict(RC),dict(GC),dict(DC)
 def upper(self,R,G):
  """Adaptive local row/gate relaxation, not a realizable shared model."""
  if self.seed:raise ValueError("seed chart")
  if self.root==-1:return F(1)
  V=[F(0)]*len(self.states);D=self.M.D
  for x in reversed(self.order):
   k=self.keys[x];A={}
   for a,w in self.edges[x].items():
    s=sum((z*(F(1)if y==-1 else V[y])for y,z,r in w),F(0))
    r=sum((r*(F(1)if y==-1 else V[y])for y,z,r in w),F(0))
    g=(max(G[a.gate])if r>=s else min(G[a.gate]))if a.gate else 0
    A[a]=s+F(g,D)*(r-s)
   V[x]=max(sum((F(t,D)*A[a]for a,t in row),F(0))for row in R[k])
  return V[self.root]
 def seed_credit(self,rows,direction=None,upper=False):
  """Exact all-use cold-start gate directional derivative and row adjoint.
  upper=True: rows are finite menus; return adaptive upper, not credit.
  direction on gate probabilities (not integer tickets).
  """
  D=self.M.D;n=len(self.states);v=[F(0)]*n
  d=(F(0),)+tuple(F(1)for _ in self.M.gates[1:])if direction is None else tuple(map(exact,direction))
  if len(d)!=len(self.M.gates)or d[0]!=0:raise ValueError("direction")
  if self.root==-1:return F(0)if upper else (F(0),{}, {})
  Q=[None]*n
  for x in reversed(self.order):
   k=self.keys[x];aV={}
   for a,E in self.edges[x].items():
    aV[a]=d[a.gate]*self.bonus[x][a]+sum((s*v[y]for y,s,r in E if y!=-1),F(0))
   Q[x]=aV
   R=rows[k]if upper else (rows[k],)
   v[x]=max(sum((F(w,D)*aV[a]for a,w in row),F(0))for row in R)
  if upper:return v[self.root]
  A=[F(0)]*n;A[self.root]=F(1);grad=defaultdict(F);adj=defaultdict(F)
  for x in self.order:
   k=self.keys[x]
   for a in self.edges[x]:adj[k,a]+=A[x]*Q[x][a]
   for a,w in rows[k]:
    m=A[x]*F(w,D)
    if a.gate:grad[a.gate]+=m*self.bonus[x][a]
    for y,s,r in self.edges[x][a]:
     if y!=-1:A[y]+=m*s
  if sum((d[g]*z for g,z in grad.items()),F(0))!=v[self.root]:raise AssertionError("adjoint")
  return v[self.root],dict(grad),dict(adj)

def search(menu,charts,max_nodes=0,max_wire=0,incumbent=None):
 """Exact finite menu B&B vs OFF. All graphs must share declared menu.
 Resource cap leaves unresolved, never an asserted global optimum."""
 if not charts or any(C.menu is not menu or C.seed for C in charts):raise ValueError("menu charts")
 best=F(1);BM=None;stats=Counter();D=menu.M.D
 if incumbent is not None:
  if incumbent.K!=menu.M.K or incumbent.R!=menu.M.R or incumbent.b!=menu.M.b or incumbent.keys!=menu.M.keys or len(incumbent.gates)!=len(menu.M.gates):raise ValueError("incumbent shape")
  if any(incumbent.rows[k]not in O for k,O in menu.rows.items())or any(incumbent.gates[g]not in O for g,O in menu.gates.items()):raise ValueError("incumbent menu")
  fee=len(incumbent.pack())+menu.extra
  if not max_wire or fee<=max_wire:
   s=prod(C.value(incumbent.rows,incumbent.gates)for C in charts)/2**(8*fee)
   if s>best:best=s;BM=incumbent
 stack=[(menu.rows,menu.gates)];remain=F(1)
 while stack:
  if max_nodes and stats["nodes"]>=max_nodes:return {"status":"unresolved","model":BM,"paid":best,"stats":dict(stats),"unvisited":len(stack)}
  R,G=stack.pop();stats["nodes"]+=1;fee=menu.fee(R,G)
  if max_wire and fee>max_wire:stats["wire_prune"]+=1;continue
  U=prod(C.upper(R,G)for C in charts)/2**(8*fee)
  if U<=best:stats["bound_prune"]+=1;continue
  opts=[(len(O),0,k)for k,O in R.items()if len(O)>1]+[(len(O),1,g)for g,O in G.items()if len(O)>1]
  if not opts:
   M=menu.realize(R,G)
   if fee!=len(M.pack())+menu.extra:raise AssertionError("wire")
   z=prod(C.value(M.rows,M.gates)for C in charts)/2**(8*fee)
   if z!=U:raise AssertionError("singleton bound")
   stats["leaves"]+=1
   if z>best:best=z;BM=M
   continue
  _,typ,k=max(opts,key=lambda a:(a[0],a[1]));O=(G if typ else R)[k];m=len(O)//2
  for H in (O[:m],O[m:]):
   X=dict(G if typ else R);X[k]=H
   stack.append((R,X)if typ else (X,G))
  stats["splits"]+=1
 return {"status":"exact","model":BM,"paid":best,"stats":dict(stats),"unvisited":0}

@dataclass(frozen=True)
class Pending:
 a:Action
 caps:tuple
 residual:object # fixed remaining integer, or None for memoryless shadow
 law:object # None shadow; immutable hashable provider otherwise
 seen:bytes # shadow capture only; native strict prefix for exact residue

class Online:
 """Exact causal prefix filter. All live captured bytes and prefix supplied
 to provider retained in this reference, no free history. Shadow pending
 keys merge by future-equivalent duration residual; only capture/append
 keeps shadow segment bytes. Native providers immutable/hashable equality
 correct, or use distinct identity. Boundaries and strict pending disjoint.
 """
 def __init__(self,M,base,providers,meter=None):
  self.M=M;self.base=base;self.providers=providers;self.h=b""
  self.B={M.initial:F(1)};self.P={};self.meter=Meter()if meter is None else meter
 def launch(self):
  D=self.M.D;R=defaultdict(F,self.P)
  for (q,caps),m in self.B.items():
   k=self.M.key(self.h,q)
   for a,w in self.M.rows[k]:
    x=m*F(w,D);g=F(self.M.gates[a.gate],D);L=None
    if g:
     if a.provider not in self.providers:raise ValueError("missing provider")
     L=self.providers[a.provider](self.h,caps)
     if L is not None and (exact(L.mass(b"","prefix"))!=1 or exact(L.mass(b"","stop"))!=0):raise ValueError("provider contract")
    if L is None:g=F(0)
    # Keep old captures in provider pins as required. Public effect will
    # overwrite/clear only on completion; no pending semantic shortcut.
    if x*(1-g):R[Pending(a,caps,a.duration if a.kind==0 else None,None,b"")]+=x*(1-g)
    if x*g:R[Pending(a,caps,None,L,b"")]+=x*g
  if sum(R.values())!=1:raise AssertionError("launch normalization")
  return R
 def step_plan(self,c,plan=None,update=False):
  if not isinstance(c,int)or isinstance(c,bool)or not 0<=c<=255:raise ValueError("byte")
  if plan is None:plan=self.launch()
  D=self.M.D;B=defaultdict(F);P=defaultdict(F);w=bytes((c,));bp=exact(self.base(self.h,c))
  if not 0<=bp<=1:raise ValueError("base row")
  for p,m in plan.items():
   self.meter.charge("pending_visits")
   a=p.a
   if p.law is None:
    x=m*bp
    z=(F(p.residual==1)if a.kind==0 else F(a.duration,D))
    stop=x*z;cont=x*(1-z);v=p.seen+w if a.effect in (1,4) else b""
    remain=p.residual-1 if a.kind==0 else None
    new=Pending(a,p.caps,remain,None,v)
   else:
    strict=exact(p.law.mass(p.seen,"prefix"))-exact(p.law.mass(p.seen,"stop"))
    if strict<=0:raise AssertionError("nonpositive pending source")
    v=p.seen+w;prefix=exact(p.law.mass(v,"prefix"));end=exact(p.law.mass(v,"stop"))
    if not 0<=end<=prefix<=strict:raise ValueError("provider mass")
    stop=m*end/strict;cont=m*(prefix-end)/strict
    new=Pending(a,p.caps,None,p.law,v)
   if stop:B[a.finish(p.caps,v)]+=stop
   if cont:P[new]+=cont
  mass=sum(B.values())+sum(P.values())
  if not 0<=mass<=1:raise AssertionError("byte mass")
  if update:
   if not mass:raise ValueError("impossible byte")
   payload=len(self.h)+1+sum(sum(len(x)for x in caps if x is not None)for q,caps in B)+sum(len(p.seen)+sum(len(x)for x in p.caps if x is not None)for p in P)
   # Cumulative named observation work; per-step postbuild payload caps
   # are not hard preallocation, provider state/limbs separate.
   self.meter.charge("updates");self.meter.count["peak_named_bytes"]=max(self.meter.count["peak_named_bytes"],payload)
   if self.meter.limits.get("live_records",len(B)+len(P))<len(B)+len(P):raise Refused("live_records")
   if self.meter.limits.get("live_bytes",payload)<payload:raise Refused("live_bytes")
   self.B={s:x/mass for s,x in B.items()};self.P={s:x/mass for s,x in P.items()};self.h+=w
  return mass
 def law(self,stop=0):
  # Optional existing public raw STOP hazard, independent of latent phase.
  # A uniform positive hazard proves a.s. document termination.
  z=exact(stop)
  if not 0<=z<=1:raise ValueError("stop hazard")
  p=self.launch();row=tuple(self.step_plan(c,p)for c in range(256))
  if sum(row)!=1:raise AssertionError("byte row must be proper")
  return z,tuple((1-z)*v for v in row)
 def observe(self,c):return self.step_plan(c,update=True)
 def feed(self,w):
  s=F(1)
  for c in w:s*=self.observe(c)
  return s
