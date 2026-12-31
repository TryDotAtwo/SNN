"""Exact optional compiler of actual native PST1/SPX1 into same-law CPs.
No source examples needed. Original always available. Global active-action
quotient, actual contextual typed mode quotient, independent stochastic action
table and optional existing RPF/NCP factor. Named resource caps, no speed claim.
"""
from dataclasses import dataclass
from collections import defaultdict,deque,Counter
from fractions import Fraction as F
from functools import reduce
from time import perf_counter
from math import gcd
from itertools import product
from causal_native_package import (u,blob,Reader,Definition,Node,Program,Unit,Law,
 POSLAW,NAT,FNG,open_reader,from_pst,pst_config,Cost,Interval,select_costs,
 Refused,index,finish,writeints,readints)
from predictive_state_operations import Model as PM,Row
from stochastic_pst import Model as SM,primitive,make_tickets,int_rows
from frozen_context_native import ExactFrozen
from reversible_phase_factor import Graph,Edge,maximal_factor

ABI=b'QSP1-v1';QGLOBAL=32;QLOCAL=33

class Meter:
 def __init__(self,work=None,records=None,seconds=None):
  if work is not None and work<0 or records is not None and records<0 or seconds is not None and seconds<=0:raise ValueError('declared resources')
  self.cap=work;self.rc=records;self.end=None if seconds is None else perf_counter()+seconds
  self.n=0;self.peak=0
 def charge(self,n=1,records=0):
  if n<0 or records<0:raise ValueError('named charge')
  if self.cap is not None and self.n+n>self.cap or self.rc is not None and records>self.rc or self.end is not None and perf_counter()>self.end:raise Refused('named compiler budget')
  self.n+=n;self.peak=max(self.peak,records)

# Exact event-key support, no raw corpus and no enumeration of leaf x byte.
def leaf_extent(B):return (1 if b''in B.ids else 0,len(B.contexts))
def interval_count(lo,hi,residue,mod):
 if lo>hi:return 0
 return (hi-residue)//mod-(lo-1-residue)//mod
def ule_prefix(g,lo,hi,allow_byte=False):
 """Number of leaf integer encodings with raw prefix g; mode0
 may also specify one following byte. Returns key count for full
 ULEB-plus-byte when allow_byte. Empty g covers all legal leaves."""
 f=256 if allow_byte else 1
 if not g:return (hi-lo+1)*f
 v=0
 for i,x in enumerate(g):
  if 7*i>hi.bit_length()+7:return 0
  v|=(x&127)<<(7*i)
  if x<128:
   if not lo<=v<=hi or u(v)!=g[:i+1]:return 0
   tail=len(g)-i-1
   if tail==0:return f
   return int(allow_byte and tail==1)
 # Longer canonical integer must have a nonzero more significant group.
 l=7*len(g)
 if l>=hi.bit_length():return 0
 m=1<<l
 return f*interval_count(max(lo,m),hi,v,m)
def prefix_count(mode,g,lo,hi):
 if not g:return 256*(hi-lo+1)
 return ule_prefix(g,lo,hi,True)if mode==0 else ule_prefix(g[1:],lo,hi,False)
def active_guards(M,B,W):
 lo,hi=leaf_extent(B);keys=tuple(sorted(M.dispatch,key=lambda g:(len(g),g)))
 D=M.dispatch;P={b'':prefix_count(M.mode,b'',lo,hi)};parent={}
 for g in keys:
  W.charge(len(g)+1,len(keys)+len(P))
  P[g]=prefix_count(M.mode,g,lo,hi)
  parent[g]=next((g[:j]for j in range(len(g)-1,0,-1)if g[:j]in D),b'')
 N=dict(P)
 for g in keys:N[parent[g]]-=P[g]
 if min(N.values())<0 or sum(N.values())!=256*(hi-lo+1):raise ArithmeticError('laminar actual event support')
 A=tuple(g for g in keys if N[g]);active=tuple(sorted({D[g]for g in A}|({M.default}if N[b'']else set())))
 if not active:raise ArithmeticError('nonempty actual event set')
 return A,active,N

def normalized(A,K):return int_rows(A,K)
def row_wire(A):
 return b'\0'+u(A[0][0])if len(A)==1 else b'\1'+u(len(A))+b''.join(u(i)+u(w)for i,w in A)
def row_read(w,K=None):
 R=Reader(w);k=R.raw(1)[0]
 if k==0:A=((R.uint(),1),)
 elif k==1:A=tuple((R.uint(),R.uint())for _ in range(R.uint()))
 else:raise ValueError('transition row tag')
 if not A:raise ValueError('nonempty transition row')
 A=normalized(A,max(i for i,w in A)+1 if K is None else K);finish(R,row_wire(A));return A
def table_wire(T):return u(len(T))+b''.join(blob(row_wire(A))for A in T)
def table_read(w,K=None):
 R=Reader(w);T=tuple(row_read(R.blob(),K)for _ in range(R.uint()));finish(R,table_wire(T));return T
def seq_wire(A):
 A=tuple(A);D=tuple(sorted(set(A)));I={x:i for i,x in enumerate(D)}
 x=b'\0'+u(len(A))+b''.join(map(blob,A))
 y=b'\1'+u(len(D))+b''.join(map(blob,D))+u(len(A))+b''.join(u(I[a])for a in A)
 return min((x,y),key=lambda z:(len(z),z))
def seq_read(R):
 start=R.i;k=R.raw(1)[0]
 if k not in(0,1):raise ValueError('sequence tag')
 D=tuple(R.blob()for _ in range(R.uint()))if k else()
 A=tuple(D[index(R.uint(),len(D))]if k else R.blob()for _ in range(R.uint()))
 if seq_wire(A)!=R.z[start:R.i]:raise ValueError('canonical sequence')
 return A
def decode_row(w):
 R=Reader(w);r=Row.read(R);finish(R,r.wire());return r
def owner(D,k):
 return next((k[:j]for j in range(len(k),0,-1)if k[:j]in D),b'')
def redundant(D,d):
 A={}
 for g,a in sorted(D.items(),key=lambda x:(len(x[0]),x[0])):
  if A.get(owner(A,g),d)!=a:A[g]=a
 return A

class Bank:
 """Global exact positive action rows, independent action table
 identity (unlike native SPX deterministic skeleton IDs)."""
 def __init__(self,rows,acts,d,dispatch,mode):
  self.rows=tuple(rows);self.K=len(self.rows);self.mode=mode
  if not self.K or mode not in(0,1):raise ValueError('positive bank')
  self.acts=tuple(tuple(normalized(A,self.K)for A in T)for T in acts)
  if not self.acts or len(set(self.acts))!=len(self.acts)or any(len(T)!=self.K for T in self.acts):raise ValueError('distinct complete actions')
  self.d=index(d,len(self.acts));self.D=dict(dispatch)
  if any(type(g)is not bytes or not g or type(a)is not int or not 0<=a<len(self.acts)for g,a in self.D.items()):raise ValueError('event guards')
  self.det=all(len(A)==1 for T in self.acts for A in T)
 def action(self,l,c):
  k=u(l)+bytes((c,))if self.mode==0 else bytes((c,))+u(l)
  return self.acts[self.D.get(owner(self.D,k),self.d)]
 def wire(self):
  return b'QSB1'+bytes((self.mode,))+seq_wire(tuple(r.wire()for r in self.rows))+seq_wire(tuple(table_wire(T)for T in self.acts))+u(self.d)+u(len(self.D))+b''.join(blob(g)+u(a)for g,a in sorted(self.D.items()))
 @classmethod
 def read(cls,w):
  R=Reader(w)
  if R.raw(4)!=b'QSB1':raise ValueError('bank')
  m=R.raw(1)[0];rows=tuple(map(decode_row,seq_read(R)));acts=tuple(table_read(z,len(rows))for z in seq_read(R));d=R.uint();D=tuple((R.blob(),R.uint())for _ in range(R.uint()))
  X=cls(rows,acts,d,D,m)
  if len(D)!=len(X.D):raise ValueError('duplicate guard')
  finish(R,X.wire());return X
 def native(self,base,W):
  # PST if deterministic. SPX action IDs require distinct native
  # underlying deterministic map labels; pick an exact distinct
  # skeleton and represent every differing row by an actual override.
  K=self.K;N=len(self.acts);p=1
  for _ in range(K):
   p=min(N,p*K)
   if p>=N:break
  if p<N:return None
  maps=[];used=set();over=[];j=0
  def candidate(n):
   a=[0]*K
   for k in range(K-1,-1,-1):n,a[k]=divmod(n,K)
   if n:raise ArithmeticError('insufficient distinct skeletons')
   return tuple(a)
  for t,T in enumerate(self.acts):
   W.charge(K, K*N)
   f=tuple(min(A,key=lambda z:(-z[1],z[0]))[0]for A in T)
   if f in used:
    while True:
     W.charge(K,K*N);f=candidate(j);j+=1
     if f not in used:break
   maps.append(f);used.add(f)
   for i,A in enumerate(T):
    if A!=((f[i],1),):over.append((t,i,A))
  P=PM(base,self.rows,maps,self.d,self.D,self.mode)
  return SM(P,over,(K,))if over else P

def class_ids(S,signature):
 D={};return{i:D.setdefault(signature(i),len(D))for i in S}
def representatives(P):
 R={}
 for i,j in P.items():R.setdefault(j,i)
 return tuple(R[k]for k in range(len(R)))
def projected(M,a,s,P,W,K):
 R=defaultdict(F);A=M.row(a,s);W.charge(len(A))
 for t,p in primitive(A):R[P[t]]+=p
 return make_tickets(sorted(R.items()),K)

def global_bank(M,B,W):
 I=M.inc;G,A,N=active_guards(I,B,W)
 # Overapprox actual legal action words, no loss of reachable state.
 # This avoids the full public AC x private product unless worthwhile.
 seen={0};Q=deque((0,))
 while Q:
  s=Q.popleft()
  for a in A:
   R=M.row(a,s);W.charge(len(R)+1,len(seen)*len(A))
   for t,w in R:
    if t not in seen:seen.add(t);Q.append(t)
 S=tuple(sorted(seen));P=class_ids(S,lambda i:I.rows[i].wire());rounds=0;K=len(S)
 while True:
  k=len(set(P.values()));W.charge(len(S),len(S)*2)
  Q=class_ids(S,lambda s:(P[s],tuple(projected(M,a,s,P,W,k)for a in A)));rounds+=1
  if len(set(Q.values()))==len(set(P.values())):P=Q;break
  P=Q
 R=representatives(P);rows=tuple(I.rows[s]for s in R);D={};T=[]
 for a in A:
  t=tuple(projected(M,a,s,P,W,len(R))for s in R)
  if t not in T:T.append(t)
  D[a]=T.index(t)
 d=D[I.default]if N[b'']else 0
 G0=redundant({g:D[I.dispatch[g]]for g in G},d)
 return Bank(rows,T,d,G0,I.mode),dict(old_states=I.K,reachable_action_overapprox=K,new_states=len(R),old_actions=len(I.ops),active_actions=len(A),new_actions=len(T),old_guards=len(I.dispatch),active_guards=len(G),new_guards=len(G0),rounds=rounds)

def emit(rows,S,det):
 P=((S,F(1)),)if det else primitive(S);b=F(0);D=defaultdict(F)
 for i,p in P:
  r=rows[i];z=r.total;b+=p*F(r.base,z)
  for c,w in r.extra:D[c]+=p*F(w,z)
 return b,D
def transfer(rows,T,S,det,p,c,K):
 if det:return T[S][0][0]
 D=defaultdict(F)
 for i,q in primitive(S):
  w=q*rows[i].prob(p,c)
  for j,v in primitive(T[i]):D[j]+=w*v
 return make_tickets(sorted(D.items()),K)
class GlobalUnit(Unit):
 ready_in=(POSLAW,NAT);ready_out=(POSLAW,)
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('global quotient')
  self.B=Bank.read(p[0]);self.early_out=(NAT,)if self.B.det else()
 def init(self):return 0 if self.B.det else ((0,1),)
 def early(self,s):return(s,)if self.B.det else()
 def prepare(self,s,o,r):
  b,D=emit(self.B.rows,s,self.B.det);L=r[0]
  return (Law(lambda i:b*L.prob(i)+D.get(i,0),positive=True),)
 def advance(self,s,c,o,r,v):
  return transfer(self.B.rows,self.B.action(r[1],c),s,self.B.det,r[0].prob(c),c,self.B.K)
def global_program(B,base):
 return Program((Definition(FNG,(base,)),Definition(QGLOBAL,(B.wire(),))),(Node(0),Node(1,(),((0,0),(0,1)))),(1,0),ABI)

# Exact full public AC quotient modes (local hidden slots).
def prefix_nodes(B,W):
 A=sorted(B.contexts);n=1;p=b''
 for c in A:
  j=0
  for a,b in zip(c,p):
   W.charge()
   if a!=b:break
   j+=1
  n+=len(c)-j;p=c
 return n
class AC:
 def __init__(self,B,W):
  self.B=B;self.edge=[{}];L=[0];self.fail=[0]
  for c in B.contexts:
   p=0
   for x in c:
    W.charge(1,len(self.edge)*3)
    t=self.edge[p].get(x)
    if t is None:t=len(self.edge);self.edge[p][x]=t;self.edge.append({});L.append(0);self.fail.append(0)
    p=t
   L[p]=B.ids[c]
  Q=deque(self.edge[0].values());W.charge(0,3*len(self.edge))
  self.leaf=list(L);self.leaf[0]=L[0]
  while Q:
   t=Q.popleft()
   if not L[t]:self.leaf[t]=self.leaf[self.fail[t]]
   for x,j in self.edge[t].items():
    W.charge();f=self.fail[t]
    while f and x not in self.edge[f]:W.charge();f=self.fail[f]
    self.fail[j]=self.edge[f].get(x,0);Q.append(j)
  self.N=len(self.edge)
 def step(self,q,x,W=None):
  while q and x not in self.edge[q]:
   if W is not None:W.charge()
   q=self.fail[q]
  if W is not None:W.charge()
  return self.edge[q].get(x,0)
 def groups(self,M,W):
  A=[]
  for q in range(self.N):
   D=defaultdict(list);l=self.leaf[q]
   # Complete finite byte set, all legal under positive reserve.
   W.charge(256,256*(len(A)+1)+self.N*3)
   for c in range(256):D[M.action_id(l,c),self.step(q,c,W)].append(c)
   A.append(tuple((a,t,tuple(C))for(a,t),C in sorted(D.items())))
  return tuple(A)

def event_wire(A):
 if len(A)!=256:raise ValueError('complete event table')
 # Exact sparse default price without materializing all 256^2
 # candidate records. A default not present saves no override and
 # cannot beat any present default (its extra ref cost recouped).
 C=Counter(A);U={i:u(i)for i in C};S=sum(n*(1+len(U[i]))for i,n in C.items())
 a=min(C,key=lambda i:(1+len(U[i])+len(u(256-C[i]))+S-C[i]*(1+len(U[i])),U[i]))
 D=tuple((c,x)for c,x in enumerate(A)if x!=a)
 z=b'\0'+b''.join(U[i]for i in A)
 v=b'\1'+U[a]+u(len(D))+b''.join(bytes((c,))+U[x]for c,x in D)
 return min((z,v),key=lambda x:(len(x),x))
def event_read(w,n):
 R=Reader(w);k=R.raw(1)[0]
 if k==0:A=tuple(R.uint()for _ in range(256))
 elif k==1:
  B=[R.uint()]*256;last=-1
  for _ in range(R.uint()):
   c=R.raw(1)[0];x=R.uint()
   if c<=last:raise ValueError('ordered byte event override')
   B[c]=x;last=c
  A=tuple(B)
 else:raise ValueError('event codec')
 if any(not 0<=x<n for x in A):raise ValueError('event table ref')
 finish(R,event_wire(A));return A

class Local:
 """One finite public mode x variable-width private positive pool.
 Per-mode rows and actual byte→transition table; row and table bank
 globally shared. No duplicate public observer state. Public step
 reconstructed from same actual base context dictionary."""
 def __init__(self,rows,tables,event,A):
  self.rows=tuple(tuple(R)for R in rows);self.tables=tuple(tables);self.event=tuple(tuple(E)for E in event);self.A=A
  self.width=tuple(map(len,self.rows))
  if len(self.rows)!=A.N or len(self.event)!=A.N or min(self.width)<1 or not self.tables:raise ValueError('typed mode fibers')
  self.det=all(len(a)==1 for T in self.tables for a in T)
  for q,E in enumerate(self.event):
   if len(E)!=256:raise ValueError('byte event table')
   for t,k in {(t,self.width[A.step(q,c)])for c,t in enumerate(E)}:
    T=self.tables[index(t,len(self.tables))]
    if len(T)!=self.width[q]or any(any(i>=k for i,w in R)for R in T):raise ValueError('typed transition support')
 def wire(self):
  V=tuple(tuple(r.wire()for r in T)for T in self.rows)
  R=tuple(sorted({r for T in V for r in T}));I={z:i for i,z in enumerate(R)}
  T0=tuple(table_wire(t)for t in self.tables);T=tuple(sorted(set(T0)));J={z:i for i,z in enumerate(T)};J0=tuple(J[z]for z in T0)
  z=b'QSL1'+u(len(R))+b''.join(map(blob,R))+u(len(T))+b''.join(map(blob,T))+u(len(V))
  for S,E in zip(V,self.event):z+=writeints(tuple(I[r]for r in S))+blob(event_wire(tuple(J0[i]for i in E)))
  return z
 @classmethod
 def read(cls,w,A):
  R=Reader(w)
  if R.raw(4)!=b'QSL1':raise ValueError('local mode code')
  D=tuple(decode_row(R.blob())for _ in range(R.uint()));T=tuple(table_read(R.blob())for _ in range(R.uint()))
  N=R.uint();S=[];E=[]
  for _ in range(N):
   S.append(tuple(D[index(i,len(D))]for i in readints(R)));E.append(event_read(R.blob(),len(T)))
  X=cls(S,T,E,A);finish(R,X.wire());return X
def local_bank(M,B,W):
 A=AC(B,W);G=A.groups(M,W)
 # Exact reachable actual joint public modes/private states under all
 # bytes (not a sample). Group same action + next mode, all positive.
 S=[set()for _ in range(A.N)];S[0].add(0);Q=deque(((0,0),));n=1
 while Q:
  q,s=Q.popleft()
  for a,t,C in G[q]:
   R=M.row(a,s);W.charge(len(R)+1,n+256*A.N)
   for j,w in R:
    if j not in S[t]:S[t].add(j);Q.append((t,j));n+=1
 S=tuple(tuple(sorted(V))for V in S)
 if any(not V for V in S):raise ArithmeticError('actual reachable public prefix mode')
 # Exact emission equality when needed. If a common byte is absent
 # from all extras in this mode then normalized Row identity iff
 # actual law identity. Otherwise evaluate base law only once/leaf.
 dense={};P=[]
 for q,V in enumerate(S):
  R=tuple(M.inc.rows[i]for i in V);U={c for r in R for c,w in r.extra}
  if len(U)<256:P.append(class_ids(V,lambda s:M.inc.rows[s].wire()));continue
  l=A.leaf[q]
  if l not in dense:W.charge(256);dense[l]=B.weights(l)
  C={}
  for r in set(R):W.charge(256);C[r]=r.law(dense[l])
  P.append(class_ids(V,lambda s:C[M.inc.rows[s]]))
 P=tuple(P);rounds=0
 while True:
  V=[];K0=tuple(len(set(x.values()))for x in P)
  for q,S0 in enumerate(S):
   W.charge(len(S0),n*2+256*A.N)
   V.append(class_ids(S0,lambda s:(P[q][s],tuple(projected(M,a,s,P[t],W,K0[t])for a,t,C in G[q]))))
  rounds+=1
  if sum(len(set(x.values()))for x in V)==sum(len(set(x.values()))for x in P):P=tuple(V);break
  P=tuple(V)
 rows=[];tables=[];J={};event=[];K0=tuple(len(set(x.values()))for x in P)
 for q,V in enumerate(S):
  W.charge(0,n+256*A.N+len(J))
  R=representatives(P[q]);K=len(R);H=[[]for _ in R]
  for s,k in P[q].items():H[k].append(M.inc.rows[s])
  rows.append(tuple(min(D,key=lambda r:(len(r.wire()),r.wire()))for D in H))
  E=[None]*256
  for a,t,C in G[q]:
   T=tuple(projected(M,a,s,P[t],W,K0[t])for s in R)
   if T not in J:J[T]=len(tables);tables.append(T)
   for c in C:E[c]=J[T]
  event.append(tuple(E))
 X=Local(rows,tables,event,A)
 return X,dict(modes=A.N,joint_reachable=n,typed_slots=sum(X.width),max_width=max(X.width),rounds=rounds,tables=len(tables))
class LocalUnit(Unit):
 ready_out=(POSLAW,POSLAW,NAT,NAT)
 def __init__(self,p,l):
  if len(p)!=2 or l!='default':raise ValueError('local quotient payload')
  self.B=ExactFrozen(p[0]);self.A=AC(self.B,Meter());self.Q=Local.read(p[1],self.A);self.early_out=(NAT,NAT)if self.Q.det else(NAT,)
 def init(self):return(0,0 if self.Q.det else ((0,1),))
 def early(self,s):return s if self.Q.det else(s[0],)
 def prepare(self,s,o,r):
  q,S=s;l=self.A.leaf[q];L=Law(lambda i:F(0)if i==256 else self.B.probability(l,i),lambda:tuple(self.B.weights(l))+(F(0),),True)
  b,D=emit(self.Q.rows[q],S,self.Q.det)
  return Law(lambda i:b*L.prob(i)+D.get(i,0),positive=True),L,l,q
 def advance(self,s,c,o,r,v):
  q,S=s;t=self.A.step(q,c);T=self.Q.tables[self.Q.event[q][c]]
  return t,transfer(self.Q.rows[q],T,S,self.Q.det,v[1].prob(c),c,self.Q.width[t])
def local_program(X,base):
 return Program((Definition(QLOCAL,(base,X.wire())),),(Node(0),),(0,0),ABI)
def open_compiled(cp):
 if cp.startswith(b'NCP1'):
  P=Program.read(cp)
  if P.abi==ABI:return P.compile({QGLOBAL:GlobalUnit,QLOCAL:LocalUnit},abi=ABI).reader()
 return open_reader(cp)

@dataclass(frozen=True)
class Result:
 cp:bytes
 report:dict
 offers:tuple
def compile_cp(cp,work=None,records=None,seconds=None,local=True,phase=True,retain_offers=False):
 """Actual data-free post-training compiler. Default accepts only
 strictly smaller full CP with certified all-history identity.
 Actual measured equivalent runtime alternatives can be selected
 separately using NCP1 full-cost selection; not predicted here.
 All missed routes unresolved, not global optimality."""
 start=perf_counter();W=Meter(work,records,seconds);M=SM.read(cp)
 if M.wire()!=cp:raise ValueError('actual canonical native PST/SPX CP')
 B=ExactFrozen(M.base);all_offers=[('original',cp)];best=('original',cp);sizes={'original':len(cp)};status={'scope':'all-history exact offered CP transforms, no runtime/quality claim','before_bytes':len(cp),'base_bytes':len(M.base)}
 def offer(name,z):
  nonlocal best
  W.charge(0);sizes[name]=len(z)
  if retain_offers:all_offers.append((name,z))
  if len(z)<len(best[1]):best=(name,z)
 try:
  X,H=global_bank(M,B,W);status['global']=H
  Y=X.native(M.base,W)
  if Y is not None:offer('native_global',Y.wire())
  else:status['native_global']='distinct native deterministic skeleton labels impossible after quotient'
  offer('graph_global',global_program(X,M.base).wire())
  # Existing factored representation; optional full-map factor proof.
  if phase and isinstance(Y,PM):
   # Mandatory actual PCF1 and RPF1 fields lower; payloads distinct
   # actual tags, so dictionary cannot avoid these bytes.
   k=Y.K;m=len(Y.ops);lo=len(M.base)+len(pst_config(Y))+4+1+len(u(k))+1+k+len(u(m))+2*m+2
   status['phase_fee_lower']=lo
   if lo>=len(best[1]):status['phase']='safe code exclusion: mandatory phase fields'
   else:
    W.charge(m*k,m*k)
    F0=maximal_factor(Graph((k,),tuple(Edge(0,0,f)for f in Y.ops)),W.charge)
    status['phase']=dict(phases=len(F0.fibers[0]),max_local=max(map(len,F0.fibers[0])))
    G=from_pst(Y,F0,True);offer('phase_graph',G.wire())
  if local:
   # At least one public state per actual context plus root if absent.
   # Usually this cheap lower avoids constructing/sorting all trie
   # nodes. If not decisive, exact distinct-prefix node count.
   V=len(B.contexts)+int(b''not in B.ids);lo=len(M.base)+6*V
   if lo<len(best[1]):V=prefix_nodes(B,W);lo=len(M.base)+6*V
   # Every public mode reachable, at least one private state.
   # QSL1 mode record >=2 bytes row refs + >=4 event blob.
   status['local_fee_lower']=lo
   if lo>=len(best[1]):status['local']='safe code exclusion: mode-record minimum cannot beat incumbent'
   else:
    A,T=local_bank(M,B,W);status['local']=T
    offer('graph_local',local_program(A,M.base).wire())
 except (Refused,MemoryError) as e:status['unresolved']=str(e)or type(e).__name__
 name,z=best
 status.update(selected=name,after_bytes=len(z),paid_code_gain_bits=8*(len(cp)-len(z)),offer_sizes=sizes,named_work=W.n,peak_named_records=W.peak,seconds_in_compiler=perf_counter()-start)
 if not retain_offers and name!='original':all_offers.append(best)
 return Result(z,status,tuple(all_offers))

