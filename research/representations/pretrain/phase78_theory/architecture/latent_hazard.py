"""FRH1: adaptive causal segment-completion hazards and microstep chart.
Import verified FRA1 core as latent_frame.py. No raw frame labels.
"""
from latent_frame import *
from dataclasses import dataclass,replace
from collections import deque

class SuffixMachine:
 """Longest completed suffix key with trie failure transitions.
 Other byte class exact: any byte absent from every key goes to root."""
 def __init__(self,keys):
  keys=tuple(sorted(set(keys)))
  if not keys or keys[0]!=b"" or any(not isinstance(k,bytes)for k in keys):raise ValueError("suffix keys")
  C=[{}];words=[b""];exact_key=[None]
  for k in keys:
   q=0
   for c in k:
    if c not in C[q]:
     C[q][c]=len(C);C.append({});words.append(words[q]+bytes((c,)));exact_key.append(None)
    q=C[q][c]
   exact_key[q]=k
  A=sorted({c for k in keys for c in k});other=next((c for c in range(256)if c not in A),None)
  if other is not None:A.append(other)
  classes={c:i for i,c in enumerate(A)}
  self.map=tuple(classes.get(c,classes.get(other))for c in range(256))
  Q=len(C);T=[[0]*len(A)for _ in C];fail=[0]*Q;out=[b""]*Q;queue=deque()
  for i,c in enumerate(A):
   t=C[0].get(c,0);T[0][i]=t
   if t:queue.append(t)
  while queue:
   q=queue.popleft();out[q]=exact_key[q]if exact_key[q]is not None else out[fail[q]]
   for i,c in enumerate(A):
    if c in C[q]:
     t=C[q][c];T[q][i]=t;fail[t]=T[fail[q]][i];queue.append(t)
    else:T[q][i]=T[fail[q]][i]
  self.T=tuple(tuple(r)for r in T);self.out=tuple(out);self.words=tuple(words);self.A=tuple(A)
 def step(self,q,c):return self.T[q][self.map[c]]
 def tape(self,w):
  q=0;K=[self.out[0]]
  for c in w:q=self.step(q,c);K.append(self.out[q])
  return tuple(K)
 def certificate(self,rows,D):
  """Exact robust no-zero-cycle condition, all public starts and arbitrary
  causal byte process; positive hazard at least once per block."""
  zero={q for q,k in enumerate(self.out)if rows[k]==0}
  P={q:{}for q in zero};adj={q:{}for q in zero}
  for q in zero:
   for c,t in zip(self.A,self.T[q]):
    if t in zero:
     adj[q].setdefault(t,c);P[t].setdefault(q,c)
  d={q:len(P[q])for q in zero};queue=deque(sorted(q for q in zero if not d[q]));L={q:1 for q in zero};seen=set()
  while queue:
   q=queue.popleft();seen.add(q)
   for t in adj[q]:
    L[t]=max(L[t],L[q]+1);d[t]-=1
    if not d[t]:queue.append(t)
  R=zero-seen
  if R:
   # Every residual vertex has a residual predecessor. Follow reverse
   # edges to one cycle; return exact byte continuation witness.
   q=min(R);path=[];edges=[];at={}
   while q not in at:
    at[q]=len(path);path.append(q)
    x=next(t for t in sorted(P[q])if t in R);edges.append(P[q][x]);q=x
   k=at[q];cycle=bytes(reversed(edges[k:]));start=q
   # Check witness returns to start with all visited hazard zero.
   for c in cycle:
    q=self.step(q,c)
    if q not in zero:raise AssertionError("cycle")
   if q!=start:raise AssertionError("cycle")
   return {"proper":False,"prefix":self.words[start],"cycle":cycle}
  p=min(rows[k]for k in self.out if rows[k]>0)
  return {"proper":True,"block":1+max(L.values(),default=0),"min_hazard":F(p,D)}

@dataclass(frozen=True)
class Hazard:
 cap:int
 rows:tuple
 def __post_init__(self):
  R=dict(self.rows)
  if len(R)!=len(self.rows)or not isinstance(self.cap,int)or isinstance(self.cap,bool)or self.cap<0 or b"" not in R or any(not isinstance(k,bytes)or not isinstance(v,int)or isinstance(v,bool)or v<0 for k,v in R.items()):raise ValueError("hazard")
  object.__setattr__(self,"rows",tuple(sorted(R.items())))
 def wire(self):return u(self.cap)+u(len(self.rows))+b"".join(blob(k)+u(v)for k,v in self.rows)
 def cert(self,D):
  R=dict(self.rows)
  if any(v>D for v in R.values()):raise ValueError("hazard tickets")
  if self.cap:return {"proper":True,"block":self.cap,"min_hazard":F(1)}
  if min(R.values())>0:return {"proper":True,"block":1,"min_hazard":F(min(R.values()),D)}
  return SuffixMachine(R).certificate(R,D)

@dataclass(frozen=True,order=True)
class HA(Action):
 def validate(self,K,R,D,G):
  if self.kind==2:
   if not isinstance(self.kind,int)or isinstance(self.kind,bool)or not isinstance(self.duration,int)or isinstance(self.duration,bool)or self.duration<1:raise ValueError("hazard id")
   Action(self.dst,self.effect,self.slot,0,1,self.provider,self.gate).validate(K,R,D,G)
  else:super().validate(K,R,D,G)
def ha(a):return HA(a.dst,a.effect,a.slot,a.kind,a.duration,a.provider,a.gate)

class HModel(Model):
 def __init__(self,K,R,b,gates,rows,hazards):
  super().__init__(K,R,b,gates,{k:tuple((ha(a),w)for a,w in row)for k,row in rows.items()})
  self.hazards=tuple(hazards)
  for H in self.hazards:
   if not isinstance(H,Hazard)or not H.cert(self.D)["proper"]:raise ValueError("uncertified shadow termination")
  if any(a.kind==2 and a.duration>len(self.hazards)for row in self.rows.values()for a,w in row):raise ValueError("missing hazard")
  self.machines=tuple(SuffixMachine(dict(H.rows))for H in self.hazards)
 def header(self):return b"FRH1"+u(self.K)+u(self.R)+u(self.b)+u(len(self.gates)-1)+u(len(self.rows))+u(len(self.hazards))
 def pack(self):return self.header()+b"".join(u(v)for v in self.gates[1:])+b"".join(H.wire()for H in self.hazards)+b"".join(rowwire(k,self.rows[k])for k in self.keys)
 def changed(self,rows=None,gates=None,hazards=None):return HModel(self.K,self.R,self.b,self.gates if gates is None else gates,self.rows if rows is None else rows,self.hazards if hazards is None else hazards)
 @classmethod
 def read(cls,b):
  if b[:4]!=b"FRH1":raise ValueError("magic")
  i=4
  def take():
   nonlocal i
   x,i=get(b,i);return x
  K,R,prec,G,N,H=(take()for _ in range(6));g=(0,)+tuple(take()for _ in range(G));specs=[];rows={}
  for _ in range(H):
   cap=take();r=[]
   for _ in range(take()):
    k,i=readblob(b,i);r.append((k,take()))
   specs.append(Hazard(cap,tuple(r)))
  for _ in range(N):
   q=take();h,i=readblob(b,i);r=[]
   for _ in range(take()):r.append((HA(*(take()for _ in range(7))),take()))
   if (q,h)in rows:raise ValueError("duplicate")
   rows[q,h]=tuple(r)
  M=cls(K,R,prec,g,rows,specs)
  if i!=len(b)or M.pack()!=b:raise ValueError("canonical wire")
  return M

class HMenu(Menu):
 def __init__(self,M,row_options=None,gate_options=None,hazard_options=None,extra_bytes=0):
  if not isinstance(M,HModel):raise ValueError("HModel")
  ro=None if row_options is None else {k:tuple(tuple((ha(a),w)for a,w in row)for row in O)for k,O in row_options.items()}
  super().__init__(M,ro,gate_options,extra_bytes)
  if any(a.kind==2 and a.duration>len(M.hazards)for A in self.arms.values()for a in A):raise ValueError("missing hazard")
  old={(i,k):v for i,H in enumerate(M.hazards,1)for k,v in H.rows}
  options={}if hazard_options is None else hazard_options
  if set(options)-set(old):raise ValueError("new suffix key requires new menu")
  self.h={key:tuple(sorted(set(options.get(key,(v,)))))for key,v in old.items()}
  if any(not O or any(not isinstance(v,int)or isinstance(v,bool)or not 0<=v<=M.D for v in O)for O in self.h.values()):raise ValueError("hazard option")
  self._proper={}
 def hvalues(self,M=None):
  M=self.M if M is None else M
  return {(i,k):v for i,H in enumerate(M.hazards,1)for k,v in H.rows}
 def specs(self,A):
  return tuple(Hazard(H.cap,tuple((k,A[i,k])for k,v in H.rows))for i,H in enumerate(self.M.hazards,1))
 def proper(self,A):
  # Monotone in zero support. Cache exact certificates, not assumptions
  # about training-only observed byte support.
  signature=tuple(key for key in sorted(A)if A[key]==0)
  if signature not in self._proper:
   self._proper[signature]=all(H.cert(self.M.D)["proper"]for H in self.specs(A))
  return self._proper[signature]
 def fee(self,R,G,H):
  return super().fee(R,G)+sum(len(u(s.cap))+len(u(len(s.rows)))+sum(len(blob(k))+min(len(u(v))for v in H[i,k])for k,z in s.rows)for i,s in enumerate(self.M.hazards,1))
 def realize(self,R,G,H):
  return self.M.changed({k:O[0]for k,O in R.items()},(0,)+tuple(G[g][0]for g in self.gates),self.specs({k:O[0]for k,O in H.items()}))

def initial_residual(M,a):
 if a.kind==0:return a.duration
 if a.kind==1:return None
 return 0 if M.hazards[a.duration-1].cap else None

def shadow_update(M,a,residual,key,D):
 """Post-byte stop parameter or fixed ticket, and next residual.
 'key' is the actual completed public suffix for adaptive hazard."""
 if a.kind==0:
  return None,D if residual==1 else 0,residual-1
 if a.kind==1:return None,a.duration,None
 cap=M.hazards[a.duration-1].cap
 z=residual+1 if cap else None
 if cap and z>=cap:return None,D,z
 return (a.duration,key),None,z

def shadow_signature(a,caps):
 # These branch-local fields affect no future after choosing shadow;
 # native provider and gate not retained. Overwritten/cleared values
 # cannot be observed before completion on this shadow branch.
 a=HA(a.dst,a.effect,a.slot,a.kind,a.duration,0,0)
 if a.effect==3:caps=(None,)*len(caps)
 elif a.effect in (1,2):
  c=list(caps);c[a.slot]=None;caps=tuple(c)
 return a,caps

class MicroChart:
 """One raw tape, exact observed-prefix relative DAG. Boundary launch
 is same-offset acyclic epsilon into shadow; shadow consumes one byte.
 Native matches jump positive lengths. All possible row/hazard support.
 Seed mode only shadow destinations, exact local native reward."""
 def __init__(self,menu,w,base,providers,seed=False,meter=None,retain_matches=False,native_matcher=None):
  self.menu=menu;M=self.M=menu.M;self.seed=seed;self.w=w;N=self.n=len(w);D=M.D
  self.matches={}if retain_matches else None
  self.meter=Meter()if meter is None else meter;self.meter.charge("tape_bytes",N);self.meter.charge("positions",N)
  self.pref=[F(1)]
  Aall=tuple(a for A in menu.arms.values()for a in A);has_native=any(a.provider for a in Aall)
  # Optional exact streaming observed-probability adapter avoids
  # copying full raw prefixes when causal base has a compact observer.
  trace=iter(base.trace(w))if hasattr(base,"trace")else (base(w[:i],c)for i,c in enumerate(w))
  for _ in w:
   try:p=exact(next(trace))
   except StopIteration:raise ValueError("short base trace")
   self.meter.charge("base_calls")
   if not 0<p<=1:raise ValueError("positive observed base")
   if has_native:self.pref.append(self.pref[-1]*p)
  sentinel=object()
  if next(trace,sentinel)is not sentinel:raise ValueError("long base trace")
  self.hkeys={d:M.machines[d-1].tape(w)for d in sorted({a.duration for a in Aall if a.kind==2})}
  self.meter.charge("hazard_key_records",sum(len(K)for K in self.hkeys.values()))
  rowkeys={}
  def rowkey(i,q):
   if len(M.byq[q])==1:return q,b""
   if q not in rowkeys:
    K=SuffixMachine(k[1]for k in M.byq[q]).tape(w)
    self.meter.charge("dispatch_key_records",len(K));rowkeys[q]=K
   return q,rowkeys[q][i]
  self.B=[{}for _ in w];self.S=[{}for _ in w];self.states=[];self.rec=[];self.order=[]
  def node(i,phase,s):
   if i==N:return -1
   L=(self.B if phase==0 else self.S)[i]
   if s not in L:
    self.meter.charge("nodes");self.meter.charge("boundary_nodes"if phase==0 else "shadow_nodes")
    payload=sum(len(x)for x in s[1]if x is not None)+(len(s[3])if phase else 0)
    self.meter.charge("captured_payload_sum",payload)
    L[s]=len(self.states);self.states.append((i,phase,s));self.rec.append(None)
   return L[s]
  self.root=node(0,0,M.initial)
  for i in range(N):
   cache={};prefix=None
   def native(a,caps):
    nonlocal prefix
    if not a.provider:return None
    k=a.provider,caps
    if k not in cache:
     self.meter.charge("offers")
     if native_matcher is not None:
      # Scorer-only exact endpoint oracle for frozen causal provider.
      # Actual online provider ABI unchanged. Validate nonnegative mass
      # and disjoint endpoint cap, but caller proves exact law identity.
      Ncoef=native_matcher(i,a.provider,caps,w,self.pref)
      if Ncoef is None:cache[k]=None;return None
      E={j:exact(z)for j,z in Ncoef.items()}
      if any(not isinstance(j,int)or not i<j<=N or z<0 for j,z in E.items())or sum((z*self.pref[j]/self.pref[i]for j,z in E.items()),F(0))>1:raise ValueError("endpoint oracle contract")
      E={j:z for j,z in E.items()if z};self.meter.charge("native_cache_records",len(E));cache[k]=E;return E
     if a.provider not in providers:raise ValueError("provider")
     if prefix is None:prefix=w[:i]
     L=providers[a.provider](prefix,caps)
     if L is None:cache[k]=None;return None
     self.meter.charge("oracle_calls",2)
     if exact(L.mass(b"","prefix"))!=1 or exact(L.mass(b"","stop"))!=0:raise ValueError("provider contract")
     E={};strict=F(1)
     for j in range(i+1,N+1):
      self.meter.charge("oracle_calls");p=exact(L.mass(w[i:j],"prefix"))
      if not 0<=p<=strict:raise ValueError("provider mass")
      if not p:break
      if j==N:m=p
      else:
       self.meter.charge("oracle_calls");m=exact(L.mass(w[i:j],"stop"))
       if not 0<=m<=p:raise ValueError("provider stop")
      if m:E[j]=m*self.pref[i]/self.pref[j]
      strict=p-m
      if not strict:break
     self.meter.charge("native_cache_records",len(E));cache[k]=E
    return cache[k]
   for (q,caps),x in self.B[i].items():
    self.order.append(x);k=rowkey(i,q);A={}
    for a in menu.arms[k]:
     self.meter.charge("actions");sa,sc=shadow_signature(a,caps);p=node(i,1,(sa,sc,initial_residual(M,sa),b""));self.meter.charge("edges")
     Ncoef=native(a,caps)
     if self.matches is not None:
      self.meter.charge("retained_match_refs");self.matches[x,a]=Ncoef
     if Ncoef is None:A[a]=(p,None,F(0));continue
     R=sum(Ncoef.values(),F(0))-1;E=[]
     if not seed:
      for j,m in Ncoef.items():
       self.meter.charge("edges");E.append((node(j,0,a.finish(caps,w[i:j]))if j<N else -1,m))
     A[a]=(p,tuple(E),R)
    self.rec[x]=(k,A)
   for (a,caps,res,seen),x in self.S[i].items():
    self.order.append(x)
    if i+1==N:
     # Last emitted byte is a prefix event; end hazard/endpoint effect
     # integrate to 1 exactly once. No supplied final frame boundary.
     self.meter.charge("edges");self.rec[x]=(None,D,-1,None);continue
    key=self.hkeys[a.duration][i+1]if a.kind==2 else None
    h,v,nres=shadow_update(M,a,res,key,D);O=(v,)if h is None else menu.h[h]
    word=seen+w[i:i+1]if a.effect in (1,4)else b""
    f=c=None
    if max(O)>0:
     self.meter.charge("edges");f=node(i+1,0,a.finish(caps,word))
    if min(O)<D:
     self.meter.charge("edges");c=node(i+1,1,(a,caps,nres,word))
    self.rec[x]=(h,v,f,c)
 def _back(self,R,G,H,upper=False,seed=False,direction=None):
  if not seed and self.seed:raise ValueError("seed graph")
  M=self.M;D=M.D;V=[F(0)]*len(self.states);Q=[None]*len(V)
  term=F(0)if seed else F(1)
  def val(y):return term if y==-1 else F(0) if y is None else V[y]
  for x in reversed(self.order):
   if self.states[x][1]:
    h,v,f,c=self.rec[x];a=val(f);b=val(c)
    O=(v,)if h is None else H[h]if upper else (H[h],)
    p=F(max(O)if a>=b else min(O),D);V[x]=p*a+(1-p)*b
   else:
    k,A=self.rec[x];aV={}
    for a,(p,N,bonus)in A.items():
     s=V[p]
     if seed:aV[a]=s+direction[a.gate]*bonus;continue
     r=s if N is None else sum((z*val(y)for y,z in N),F(0))
     O=(0,)if not a.gate else G[a.gate]if upper else (G[a.gate],)
     g=F(max(O)if r>=s else min(O),D);aV[a]=s+g*(r-s)
    Q[x]=aV
    O=R[k]if upper else (R[k],)
    V[x]=max(sum((F(w,D)*aV[a]for a,w in row),F(0))for row in O)
  return V,Q,term
 def value(self,rows,gates,hazards,credit=False):
  V,Q,term=self._back(rows,gates,hazards)
  if self.root==-1:return (F(1),{k:{}for k in ("row_count","gate_count","gate_grad","hazard_count","hazard_grad")})if credit else F(1)
  Z=V[self.root]
  if not credit:return Z
  if not Z:raise ValueError("impossible")
  D=self.M.D;A=[F(0)]*len(V);A[self.root]=F(1);RC=defaultdict(F);GC=defaultdict(F);GD=defaultdict(F);HC=defaultdict(F);HD=defaultdict(F)
  def val(y):return F(1)if y==-1 else F(0)if y is None else V[y]
  def add(y,z):
   if y is not None and y!=-1:A[y]+=z
  for x in self.order:
   if self.states[x][1]:
    h,v,f,c=self.rec[x];p=F(v if h is None else hazards[h],D)
    add(f,A[x]*p);add(c,A[x]*(1-p))
    if h is not None:
     HC[h,1]+=A[x]*p*val(f)/Z;HC[h,0]+=A[x]*(1-p)*val(c)/Z
     if f is not None and c is not None:HD[h]+=A[x]*(val(f)-val(c))/Z
   else:
    k,E=self.rec[x]
    for a,w in rows[k]:
     p,N,bonus=E[a];g=F(gates[a.gate],D);z=A[x]*F(w,D);s=V[p];r=s if N is None else sum((m*val(y)for y,m in N),F(0))
     RC[k,a]+=z*((1-g)*s+g*r)/Z
     if a.gate:
      GC[a.gate,0]+=z*(1-g)*s/Z;GC[a.gate,1]+=z*g*r/Z;GD[a.gate]+=z*(r-s)/Z
     add(p,z if N is None else z*(1-g))
     if N is not None:
      for y,m in N:add(y,z*g*m)
  # Hazard gradients reported only for both-branch admitted parameter
  # keys; if menu has only an endpoint, outside-menu derivative unavailable.
  return Z,{k:dict(v)for k,v in (("row_count",RC),("gate_count",GC),("gate_grad",GD),("hazard_count",HC),("hazard_grad",HD))}
 def upper(self,R,G,H):
  V,Q,t=self._back(R,G,H,upper=True)
  return t if self.root==-1 else V[self.root]
 def seed_credit(self,rows,hazards,direction=None,upper=False):
  d=(F(0),)+tuple(F(1)for _ in self.M.gates[1:])if direction is None else tuple(map(exact,direction))
  if len(d)!=len(self.M.gates)or d[0]!=0:raise ValueError("direction")
  V,Q,t=self._back(rows,None,hazards,upper=upper,seed=True,direction=d)
  if self.root==-1:return F(0)if upper else (F(0),{k:{}for k in ("gate_grad","row_adj","hazard_grad")})
  if upper:return V[self.root]
  D=self.M.D;A=[F(0)]*len(V);A[self.root]=F(1);G=defaultdict(F);R=defaultdict(F);H=defaultdict(F)
  def val(y):return F(0)if y is None or y==-1 else V[y]
  def add(y,z):
   if y is not None and y!=-1:A[y]+=z
  for x in self.order:
   if self.states[x][1]:
    h,v,f,c=self.rec[x];p=F(v if h is None else hazards[h],D)
    add(f,A[x]*p);add(c,A[x]*(1-p))
    if h is not None and f is not None and c is not None:H[h]+=A[x]*(val(f)-val(c))
   else:
    k,E=self.rec[x]
    for a in E:R[k,a]+=A[x]*Q[x][a]
    for a,w in rows[k]:
     p,N,bonus=E[a];z=A[x]*F(w,D)
     if a.gate:G[a.gate]+=z*bonus
     add(p,z)
  if sum((d[g]*v for g,v in G.items()),F(0))!=V[self.root]:raise AssertionError("seed adjoint")
  return V[self.root],{"gate_grad":dict(G),"row_adj":dict(R),"hazard_grad":dict(H)}

def search_h(menu,charts,max_nodes=0,max_wire=0):
 if not charts or any(C.menu is not menu or C.seed for C in charts):raise ValueError("charts")
 best=F(1);BM=None;stats=Counter();stack=[(menu.rows,menu.gates,menu.h)]
 while stack:
  if max_nodes and stats["nodes"]>=max_nodes:return {"status":"unresolved","model":BM,"paid":best,"stats":dict(stats),"unvisited":len(stack)}
  R,G,H=stack.pop();stats["nodes"]+=1;fee=menu.fee(R,G,H)
  if max_wire and fee>max_wire:stats["wire_prune"]+=1;continue
  # If even maximal stop support has adversarial zero cycle, no
  # candidate here has a robust certificate. Otherwise recurse.
  if not menu.proper({k:max(O)for k,O in H.items()}):stats["proper_prune"]+=1;continue
  U=prod(C.upper(R,G,H)for C in charts)/2**(8*fee)
  if U<=best:stats["score_prune"]+=1;continue
  maps=(R,G,H);opts=[(len(O),i,k)for i,M in enumerate(maps)for k,O in M.items()if len(O)>1]
  if not opts:
   M=menu.realize(R,G,H)
   if fee!=len(M.pack())+menu.extra:raise AssertionError("wire")
   z=prod(C.value(M.rows,M.gates,menu.hvalues(M))for C in charts)/2**(8*fee)
   if z!=U:raise AssertionError("singleton")
   stats["leaves"]+=1
   if z>best:best=z;BM=M
   continue
  _,i,k=max(opts,key=lambda a:(a[0],a[1]));O=maps[i][k];m=len(O)//2
  for P in (O[:m],O[m:]):
   Q=list(maps);Q[i]=dict(Q[i]);Q[i][k]=P;stack.append(tuple(Q))
  stats["splits"]+=1
 return {"status":"exact","model":BM,"paid":best,"stats":dict(stats),"unvisited":0}

class HOnline(Online):
 """Same causal pending ABI as FRA1, with public suffix machines and
 content-dependent shadow completion. Only actual observed bytes update
 public hazard context; no hidden boundary label or future lookahead."""
 def __init__(self,M,base,providers,meter=None):
  if not isinstance(M,HModel):raise ValueError("HModel")
  super().__init__(M,base,providers,meter)
  self.Q=tuple(0 for _ in M.machines);self.H=tuple(dict(H.rows)for H in M.hazards)
 def launch(self):
  M=self.M;D=M.D;R=defaultdict(F,self.P)
  for (q,caps),m in self.B.items():
   for a,w in M.rows[M.key(self.h,q)]:
    x=m*F(w,D);g=F(M.gates[a.gate],D);L=None
    if g:
     if a.provider not in self.providers:raise ValueError("missing provider")
     L=self.providers[a.provider](self.h,caps)
     if L is not None and (exact(L.mass(b"","prefix"))!=1 or exact(L.mass(b"","stop"))!=0):raise ValueError("provider contract")
    if L is None:g=F(0)
    if x*(1-g):
     sa,sc=shadow_signature(a,caps)
     R[Pending(sa,sc,initial_residual(M,sa),None,b"")]+=x*(1-g)
    if x*g:R[Pending(a,caps,None,L,b"")]+=x*g
  if sum(R.values())!=1:raise AssertionError("launch normalization")
  return R
 def step_plan(self,c,plan=None,update=False):
  if not isinstance(c,int)or isinstance(c,bool)or not 0<=c<=255:raise ValueError("byte")
  M=self.M;D=M.D
  if plan is None:plan=self.launch()
  Q=tuple(A.step(q,c)for A,q in zip(M.machines,self.Q));keys=tuple(A.out[q]for A,q in zip(M.machines,Q))
  B=defaultdict(F);P=defaultdict(F);w=bytes((c,));bp=exact(self.base(self.h,c))
  if not 0<=bp<=1:raise ValueError("base")
  for p,m in plan.items():
   self.meter.charge("pending_visits");a=p.a
   if p.law is None:
    h,v,res=shadow_update(M,a,p.residual,keys[a.duration-1]if a.kind==2 else None,D)
    t=F(v if h is None else self.H[h[0]-1][h[1]],D)
    x=m*bp;stop=x*t;cont=x*(1-t);word=p.seen+w if a.effect in (1,4)else b""
    new=Pending(a,p.caps,res,None,word)
   else:
    strict=exact(p.law.mass(p.seen,"prefix"))-exact(p.law.mass(p.seen,"stop"))
    if strict<=0:raise AssertionError("pending")
    word=p.seen+w;z=exact(p.law.mass(word,"prefix"));e=exact(p.law.mass(word,"stop"))
    if not 0<=e<=z<=strict:raise ValueError("provider mass")
    stop=m*e/strict;cont=m*(z-e)/strict
    new=Pending(a,p.caps,None,p.law,word)
   if stop:B[a.finish(p.caps,word)]+=stop
   if cont:P[new]+=cont
  mass=sum(B.values())+sum(P.values())
  if not 0<=mass<=1:raise AssertionError("mass")
  if update:
   if not mass:raise ValueError("impossible")
   payload=len(self.h)+1+sum(sum(len(x)for x in caps if x is not None)for q,caps in B)+sum(len(p.seen)+sum(len(x)for x in p.caps if x is not None)for p in P)
   self.meter.charge("updates");self.meter.count["peak_named_bytes"]=max(self.meter.count["peak_named_bytes"],payload)
   if self.meter.limits.get("live_records",len(B)+len(P))<len(B)+len(P):raise Refused("live_records")
   if self.meter.limits.get("live_bytes",payload)<payload:raise Refused("live_bytes")
   self.B={s:x/mass for s,x in B.items()};self.P={s:x/mass for s,x in P.items()};self.Q=Q;self.h+=w
  return mass

def _bern_terms(t,D,S,C):
 return tuple((p,n)for p,n in ((F(t,D),S),(F(D-t,D),C))if n)

def _bern_best_positive(D,S,C,compare,allowed=None):
 """All positive integer tickets (or arbitrary sorted finite subset).
 Concave log objective on each actual ULEB byte-length plateau."""
 from bisect import bisect_left,bisect_right
 hi=D-int(C>0)
 if hi<1:return None
 if allowed is not None:
  A=tuple(x for x in allowed if 1<=x<=hi)
  if not A:return None
 q=F(D)*S/(S+C)if S+C else F(0)
 floor=q.numerator//q.denominator;ceil=-(-q.numerator//q.denominator)
 best=None;lo=1;end=127
 def candidates(l,r):
  if allowed is None:return {min(r,max(l,floor)),min(r,max(l,ceil))}
  i=bisect_left(A,l);j=bisect_right(A,r)
  if i==j:return set()
  k=bisect_left(A,q,i,j)
  return {A[min(j-1,max(i,k))],A[min(j-1,max(i,k-1))]}
 while lo<=hi:
  r=min(hi,end)
  for t in sorted(candidates(lo,r)):
   if best is None or compare(_bern_terms(t,D,S,C),len(u(t)),_bern_terms(best,D,S,C),len(u(best)))>0:best=t
  lo=end+1;end=(end+1)*128-1
 return best

def hazard_mstep(M,counts,compare,domains=None,max_nodes=0):
 """Exact code-paid M-step for all adaptive completion tickets, at fixed
 raw grammar/providers and exact COMPLETE old posterior counts.

 compare(A,feeA,B,feeB) must implement sign of sum c log(probability)
 minus 8 fee log2 with exact rational counts and certified ties;
 e.g. the project's existing directed ExactCompare. No floating score.
 domains optional finite ticket subsets; otherwise ALL 0..D, no ticket
 scan. Universal no-zero-cycle properness solved as weighted grouped
 feedback vertex hitting by witness-directed branches. Resource cap:
 return best proper paid-Jensen incumbent, status unresolved.
 """
 if not isinstance(M,HModel):raise ValueError("HModel")
 D=M.D;old={(i,k):v for i,H in enumerate(M.hazards,1)for k,v in H.rows}
 domains={}if domains is None else domains
 if set(domains)-set(old)or any(k not in old or e not in (0,1)for k,e in counts):raise ValueError("hazard key")
 N={k:(exact(counts.get((k,1),0)),exact(counts.get((k,0),0)))for k in old}
 if any(x<0 for S,C in N.values()for x in (S,C)):raise ValueError("counts")
 O={}
 for k,t in old.items():
  if k in domains:
   A=tuple(sorted(set(domains[k])))
   if not A or t not in A or any(not isinstance(v,int)or isinstance(v,bool)or not 0<=v<=D for v in A):raise ValueError("domain")
  else:A=None
  S,C=N[k]
  if (S and t==0)or(C and t==D):raise ValueError("counts outside old support")
  p=_bern_best_positive(D,S,C,compare,A)
  z=0 if not S and (A is None or 0 in A)else None
  if p is None and z is None:raise AssertionError("old feasible")
  O[k]=(p,z)
 Hnew=[];stats=Counter();status="exact"
 def score(i,R):
  terms=tuple(x for k,t in R.items()for x in _bern_terms(t,D,*N[i,k]));fee=sum(len(u(t))for t in R.values());return terms,fee
 def better(i,A,B):
  a,fa=score(i,A);b,fb=score(i,B);return compare(a,fa,b,fb)>0
 for i,H in enumerate(M.hazards,1):
  oldrows=dict(H.rows);best=oldrows
  if status=="unresolved":Hnew.append(H);continue
  I={};P={}
  for k,t in H.rows:
   p,z=O[i,k];P[k]=p
   S,C=N[i,k]
   # Positive wins ties: cannot harm properness.
   if p is None:I[k]=z
   elif z is None:I[k]=p
   else:I[k]=z if compare(_bern_terms(z,D,S,C),len(u(z)),_bern_terms(p,D,S,C),len(u(p)))>0 else p
  if H.cap:
   if better(i,I,best):best=I
   Hnew.append(Hazard(H.cap,tuple(best.items())));continue
  A=M.machines[i-1]
  stack=[frozenset()];seen=set()
  while stack:
   if max_nodes and stats["nodes"]>=max_nodes:status="unresolved";break
   U=stack.pop()
   if U in seen:continue
   seen.add(U);stats["nodes"]+=1
   R={k:(P[k]if k in U else t)for k,t in I.items()}
   if not better(i,R,best):stats["bound_prune"]+=1;continue
   cert=A.certificate(R,D)
   if cert["proper"]:
    best=R;stats["improve"]+=1;continue
   q=0
   for c in cert["prefix"]:q=A.step(q,c)
   K=set()
   for c in cert["cycle"]:
    q=A.step(q,c);k=A.out[q]
    if R[k]!=0:raise AssertionError("zero cycle")
    if P[k]is not None:K.add(k)
   if not K:stats["infeasible"]+=1;continue
   # One shared hazard key on this actual cycle must become positive.
   for k in sorted(K):stack.append(U|{k})
   stats["cycle_branches"]+=len(K)
  Hnew.append(Hazard(H.cap,tuple(best.items())))
 X=M.changed(hazards=tuple(Hnew));T={ (i,k):v for i,H in enumerate(X.hazards,1)for k,v in H.rows}
 def total(A):return tuple(x for k,t in A.items()for x in _bern_terms(t,D,*N[k]))
 delta=compare(total(T),len(X.pack()),total(old),len(M.pack()))
 if delta<0:raise AssertionError("paid M-step")
 return {"status":status,"model":X,"comparison":delta,"stats":dict(stats)}

class StaticJump:
 """Adapter to the already verified FRA1 complete-duration chart.
 Adaptive hazard bank is unused by every action in this menu."""
 def __init__(self,menu,w,base,providers,seed=False,meter=None):
  self.menu=menu;self.seed=seed;self.C=Chart(menu,w,base,providers,seed,meter);self.meter=self.C.meter
 def value(self,R,G,H,credit=False):
  z=self.C.value(R,G,credit)
  if not credit:return z
  Z,r,g,d=z
  return Z,{"row_count":r,"gate_count":g,"gate_grad":d,"hazard_count":{},"hazard_grad":{}}
 def upper(self,R,G,H):return self.C.upper(R,G)
 def seed_credit(self,R,H,direction=None,upper=False):
  z=self.C.seed_credit(R,direction,upper)
  if upper:return z
  v,g,r=z
  return v,{"gate_grad":g,"row_adj":r,"hazard_grad":{}}

def build_chart(menu,w,base,providers,seed=False,meter=None,route="auto"):
 """Choose exact static jump vs microstep using declared support
 bounds, not a fitted threshold. Both routes use same causal law.
 Dynamic-capture static worst-case can make microstep larger, so absent
 a proven/simple merge opportunity choose explicit jump. A failed route
 is charged to the same named work meter before prospective fallback."""
 M=menu.M;N=len(w);A={a for O in menu.arms.values()for a in O}
 adaptive=any(a.kind==2 for a in A);jump_ok=not adaptive and callable(base)
 if route not in ("auto","jump","micro")or route=="jump"and not jump_ok:raise ValueError("route")
 auto=route=="auto";P={"jump_admitted":jump_ok}
 if auto:
  if not jump_ok:route="micro";P["criterion"]="adaptive_or_trace_only"
  elif all(a.kind==0 or a.duration==M.D for a in A):route="jump";P["criterion"]="one_shadow_endpoint"
  elif not any(a.effect in (1,4)for a in A):
   # No capture/append births from all-None initialization: hidden
   # capture tuple remains fixed. Conservative named edge bounds,
   # common native arcs omitted. Union over row suffix keys.
   J=U=0
   for q in range(M.K):
    rows=[menu.arms[k]for k in M.byq[q]]
    f=max(sum(a.kind==0 or a.duration==M.D for a in row)for row in rows)
    g=max(sum(a.kind==1 and a.duration<M.D for a in row)for row in rows)
    J+=f*N+g*N*(N+1)//2
    U+=N*max(map(len,rows))
   sig={shadow_signature(a,(None,)*M.R)[0]for a in A}
   U+=2*N*sum(min(N,a.duration)if a.kind==0 else 1 for a in sig)
   route="micro"if U<J else "jump";P.update(criterion="named_shadow_edge_upper",jump_shadow_upper=J,micro_shadow_upper=U)
  else:route="jump";P["criterion"]="static_dynamic_capture_no_merge_bound"
 meter=Meter()if meter is None else meter
 P["attempted"]=[route]
 def run(r):
  return (StaticJump if r=="jump"else MicroChart)(menu,w,base,providers,seed,meter)
 try:C=run(route)
 except Refused:
  if not auto:raise
  alt="micro"if route=="jump"else "jump"
  if route=="micro"and not jump_ok:raise
  # Both routes' attempted named work remains charged. No silent
  # reset of a failed compilation budget or process RSS claim.
  P["attempted"].append(alt);C=run(alt);route=alt
 P["selected"]=route
 return C,P
