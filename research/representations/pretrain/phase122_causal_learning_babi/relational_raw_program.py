"""KRL1 learned relational selection + finite raw renderer.
Public causal KWR framing and exact additive native arms. No task
names, gold fields/labels, fixed answer words or number spellings.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from itertools import combinations,permutations
from causal_keyed_writer import Schema,Model as KModel,Online as KOnline,Fit as KFit,lex,emit,match
from reward_transducer_search import uv,blob,Reader,Refuse
from morphology_raw_prequential import log_ticks
from relational_memory_algebra import Relation,Refused

def legal(w):
 return isinstance(w,bytes)and bool(w)and w[-1:]==b'\n'and b'\t'not in w and b'\n'not in w[:-1]
def lit(w):
 w=bytes(w)
 if b'\t'in w or b'\n'in w:raise ValueError('literal delimiter in native body')
 return w
def fields(I,n,distinct=False):
 I=tuple(I)
 if any(type(i)!=int or not 0<=i<n for i in I)or distinct and len(set(I))!=len(I):raise ValueError('relational fields')
 return I
def args_wire(I):return uv(len(I))+b''.join(map(uv,I))
def args_read(R):return tuple(R.uint()for _ in range(R.uint()))

class State:
 def __init__(self,W):
  self.W=tuple(W);a,b=len(W[0].key),len(W[0].value)
  if any(len(w.key)!=a or len(w.value)!=b for w in W):raise ValueError('typed writer group')
  self.R=Relation(a,b);self.rank={};self.t=0
 def write(self,k,v):
  if emit(v) is None:return
  self.R.write(k,v);self.t+=1;self.rank[tuple(k)]=self.t
 def line(self,X):
  for w in self.W:
   z=w.match(X)
   if z is not None:self.write(*z)
 def bound(self,B):
  return tuple((r,self.rank[r[:self.R.k]])for r in self.R.select(B))
 @staticmethod
 def project_rows(R,P):
  U={}
  for r,t in R:
   x=tuple(r[i]for i in P);U[x]=max(t,U.get(x,0))
  return tuple(sorted(U.items()))
 def query(self,B,P):return self.project_rows(self.bound(B),P)

@dataclass(frozen=True)
class Shape:
 reader:Schema
 writers:tuple
 bind:tuple
 project:tuple
 def __post_init__(self):
  W=tuple(sorted(set(self.writers),key=lambda w:w.wire()))
  if self.reader.value:raise ValueError('typed reader')
  if not W:
   if self.bind or self.project:raise ValueError('constant control has no memory fields')
   object.__setattr__(self,'writers',());object.__setattr__(self,'bind',());object.__setattr__(self,'project',());return
  if not self.bind or len(self.bind)!=len(self.reader.key):raise ValueError('typed reader/writer')
  a,b=len(W[0].key),len(W[0].value)
  if b<1 or any(len(w.key)!=a or len(w.value)!=b for w in W):raise ValueError('typed writers')
  object.__setattr__(self,'writers',W);object.__setattr__(self,'bind',fields(self.bind,a+b,True));object.__setattr__(self,'project',fields(self.project,a+b))
 def wire(self):
  return blob(self.reader.wire())+uv(len(self.writers))+b''.join(blob(w.wire())for w in self.writers)+args_wire(self.bind)+args_wire(self.project)
 @classmethod
 def read(cls,z):
  R=Reader(z);x=cls(Schema.read(R.word()),tuple(Schema.read(R.word())for _ in range(R.uint())),args_read(R),args_read(R))
  if R.i!=len(R.b)or x.wire()!=z:raise ValueError('canonical relational shape')
  return x
 def args(self,X):
  z=self.reader.match(X);return None if z is None else z[0]
 def query(self,state,args):return () if not self.writers else state.query(dict(zip(self.bind,args)),self.project)

@dataclass(frozen=True)
class Count:
 rows:tuple
 def __post_init__(self):
  R=tuple(sorted(self.rows))
  if not R or len({n for n,w in R})!=len(R)or any(type(n)!=int or n<0 or not legal(w)for n,w in R):raise ValueError('finite learned count words')
  object.__setattr__(self,'rows',R);object.__setattr__(self,'D',dict(R))
 def word(self,U):return self.D.get(len(U))
 def wire(self):return b'\0'+uv(len(self.rows))+b''.join(uv(n)+blob(w)for n,w in self.rows)

def order(U,mode):
 if mode in (0,1):return tuple(x for x,t in sorted(U,reverse=bool(mode)))
 if mode in (2,3):return tuple(x for x,t in sorted(U,key=lambda z:(z[1],z[0]),reverse=bool(mode-2)))
 raise ValueError('order')
@dataclass(frozen=True)
class List:
 mode:int
 pre:bytes
 fieldsep:bytes
 rowsep:bytes
 post:bytes
 def __post_init__(self):
  if self.mode not in (0,1,2,3):raise ValueError('finite list order')
  for k in ('pre','fieldsep','rowsep','post'):object.__setattr__(self,k,lit(getattr(self,k)))
 def word(self,U):
  w=self.pre+self.rowsep.join(self.fieldsep.join(x)for x in order(U,self.mode))+self.post+b'\n'
  return w if legal(w)else None
 def wire(self):return bytes((1,self.mode))+b''.join(blob(x)for x in(self.pre,self.fieldsep,self.rowsep,self.post))
@dataclass(frozen=True)
class One:
 """Known native singleton tuple serialization from KWR. No
 answer spelling inference here; ordinary legacy comparator."""
 def word(self,U):return emit(U[0][0])if len(U)==1 else None
 def wire(self):return b'\2'
def read_renderer(z):
 R=Reader(z);t=R.raw(1)[0]
 if t==0:x=Count(tuple((R.uint(),R.word())for _ in range(R.uint())))
 elif t==1:x=List(R.raw(1)[0],R.word(),R.word(),R.word(),R.word())
 elif t==2:x=One()
 else:raise ValueError('renderer tag')
 if R.i!=len(R.b)or x.wire()!=z:raise ValueError('canonical renderer')
 return x

@dataclass(frozen=True)
class Program:
 shape:Shape
 renderer:object
 rate:F
 def __post_init__(self):
  r=F(self.rate)
  if r<=0:raise ValueError('positive gate')
  object.__setattr__(self,'rate',r)
 def key(self):return self.shape.wire(),self.renderer.wire()
class Model:
 def __init__(self,old,programs=()):
  self.old=bytes(old);self.programs=tuple(sorted(programs,key=lambda p:p.key()))
  if self.old.startswith(b'KRL1')or len({p.key()for p in self.programs})!=len(self.programs):raise ValueError('model/base uniqueness')
 def size(self):
  """Exact actual wire length without copying frozen old CP."""
  if not self.programs:return len(self.old)
  A=4+len(uv(len(self.old)))+len(self.old)+1;P=self.programs
  def b(x):return len(uv(len(x)))+len(x)
  def r(p):return len(uv(p.rate.numerator))+len(uv(p.rate.denominator))
  H=tuple(sorted({p.shape.wire()for p in P}));J=tuple(sorted({p.renderer.wire()for p in P}));h={x:i for i,x in enumerate(H)};j={x:i for i,x in enumerate(J)}
  u=A+len(uv(len(P)))+sum(b(p.shape.wire())+b(p.renderer.wire())+r(p)for p in P)
  v=A+len(uv(len(H)))+sum(map(b,H))+len(uv(len(J)))+sum(map(b,J))+len(uv(len(P)))+sum(len(uv(h[p.shape.wire()]))+len(uv(j[p.renderer.wire()]))+r(p)for p in P)
  return min(u,v)
 def wire(self):
  if not self.programs:return self.old
  A=b'KRL1'+blob(self.old);P=self.programs
  def r(p):return uv(p.rate.numerator)+uv(p.rate.denominator)
  s=A+b'\0'+uv(len(P))+b''.join(blob(p.shape.wire())+blob(p.renderer.wire())+r(p)for p in P)
  H=tuple(sorted({p.shape.wire()for p in P}));J=tuple(sorted({p.renderer.wire()for p in P}));h={x:i for i,x in enumerate(H)};j={x:i for i,x in enumerate(J)}
  t=A+b'\1'+uv(len(H))+b''.join(map(blob,H))+uv(len(J))+b''.join(map(blob,J))+uv(len(P))+b''.join(uv(h[p.shape.wire()])+uv(j[p.renderer.wire()])+r(p)for p in P)
  return min((s,t),key=lambda z:(len(z),z))
 @classmethod
 def read(cls,z):
  if not z.startswith(b'KRL1'):return cls(z)
  R=Reader(z);R.raw(4);old=R.word();m=R.raw(1)[0]
  if m not in (0,1):raise ValueError('codec mode')
  H=tuple(Shape.read(R.word())for _ in range(R.uint()))if m else ()
  J=tuple(read_renderer(R.word())for _ in range(R.uint()))if m else ()
  P=[]
  for _ in range(R.uint()):
   h=H[R.uint()]if m else Shape.read(R.word());j=J[R.uint()]if m else read_renderer(R.word());P.append(Program(h,j,F(R.uint(),R.uint())))
  x=cls(old,P)
  if R.i!=len(R.b)or x.wire()!=z:raise ValueError('canonical relational checkpoint')
  return x

class Online(KOnline):
 """Proper shared raw observer, same old model + added relational
 arms. No learned output target boundary in prediction. All
 public writes commit from observed/generated raw LF, native
 body has no TAB or LF before its final LF."""
 def __init__(self,M):
  self.rel_model=M;super().__init__(KModel.read(M.old))
 def reset(self):
  super().reset();self.st={W:State(W)for W in {p.shape.writers for p in self.rel_model.programs}if W}
 def observe(self,y):
  line=self.line;q=super().observe(y)
  if y==10:
   X=lex(line)
   for S in self.st.values():S.line(X)
  elif y==9:
   X=lex(line)
   for p in self.rel_model.programs:
    a=p.shape.args(X)
    if a is None:continue
    w=p.renderer.word(p.shape.query(self.st.get(p.shape.writers),a))
    if w is not None:self.LA.append((w,p.rate))
  return q

class Ledger:
 """Actual KWR source metadata/occurrence interface. Query result
 for all actual reader uses, including empty/mismatch; absence only
 if reader not available. No target used until renderer hypothesis.
 """
 def __init__(self,S):
  self.S=S;self.C=S.C;self.Q=S.Q;self.named=0;self.group_events=0;self.calls=0;self._uses={};self._events={};self._event_records=0;self._use_records=0;self._Qby=defaultdict(list);self._given={r:i for i,r in enumerate(getattr(S,'R',()))}
  for qid,q in enumerate(S.Q):self.C.charge();self._Qby[q.pattern].append(qid)
 def read_uses(self,r):
  if r in self._uses:return self._uses[r]
  S=self.S
  if r in self._given:
   A=tuple(S.Rocc[self._given[r]]);self._uses[r]=A;return A
  G={}
  for i,X in enumerate(S.query_types):
   self.C.charge();z=r.match(X)
   if z is not None:G[i]=z[0]
  A=[]
  for j,a in G.items():
   self.C.charge(len(self._Qby[j]));A.extend((qid,a)for qid in self._Qby[j])
  A.sort(key=lambda z:z[0])
  self._use_records+=len(A);self.C.charge(0,S.named+self._event_records+self._use_records);self._uses[r]=tuple(A);return self._uses[r]
 def events(self,W):
  if W in self._events:return self._events[W]
  S=self.S;E=[]
  # Use actual existing source type matches when available? Decode
  # typed tuple from original token records, not answer strings.
  G={}
  for w in W:
   for j,X in enumerate(S.line_types):
    self.C.charge();z=w.match(X)
    if z is not None and emit(z[1]) is not None:G.setdefault(j,[]).append(z)
  gsize=sum(map(len,G.values()))
  for d,t,j in S.L:
   self.C.charge()
   for k,v in G.get(j,()):
    self.C.charge();E.append((d,t,k,v))
    self.C.charge(0,S.named+len(E)+gsize)
  self.group_events+=len(E);self._event_records+=len(E);self.C.charge(0,S.named+self._event_records+self._use_records);self._events[W]=tuple(E);return self._events[W]
 def compile(self,shapes,*,max_results=None):
  """Batch same public memory group. Reuse actual per-site
  (bind,args,projection) queries. Bounded retained result records,
  refusal not omitted invocations. Caller can batch/reuse known
  reader uses via shapes chosen from actual prospectively defined
  grammar family.
  """
  S=self.S;G=defaultdict(list);out={};U={};n=0
  for h in shapes:
   if h in out:continue
   out[h]=[];G[h.writers].append(h)
   if h.reader not in U:U[h.reader]=self.read_uses(h.reader)
  for W,H in G.items():
   if not W:
    for h in H:
     A=U[h.reader];n+=len(A)
     if max_results is not None and n>max_results:raise Refused('relational result record cap')
     self.C.charge(len(A),S.named+self._event_records+self._use_records+n);out[h]=[(q,())for q,a in A]
    continue
   E=self.events(W);schedule=defaultdict(list)
   for h in H:
    for q,a in U[h.reader]:
     self.C.charge();schedule[q].append((h,a))
   i=0;doc=-1;state=None
   for qid,A in sorted(schedule.items()):
    q=S.Q[qid];self.C.charge()
    if doc!=q.doc:
     doc=q.doc;state=State(W)
     # Index only actual requested binding projections; no need to
     # guess benefit of prep. Direct baseline always exact.
     while i<len(E)and E[i][0]<doc:i+=1
    while i<len(E)and E[i][:2]<=(doc,q.at):
     d,t,k,v=E[i];i+=1
     if d==doc:state.write(k,v)
    R={};B={}
    for h,a in A:
     query=h.bind,a;key=query,h.project
     if query not in B:
      before=state.R.visits;B[query]=state.bound(dict(zip(h.bind,a)));self.C.charge(1+state.R.visits-before);self.calls+=1
     if key not in R:
      self.C.charge(len(B[query])+1);R[key]=state.project_rows(B[query],h.project)
     n+=1
     if max_results is not None and n>max_results:raise Refused('relational result record cap')
     self.C.charge(1,S.named+self._event_records+self._use_records+n+len(R[key]));out[h].append((qid,R[key]))
  self.named+=n
  return {h:tuple(A)for h,A in out.items()}
def effects(S,results,renderer):
 E=[]
 for q,U in results:
  w=renderer.word(U)
  if w is not None:E.append((q,match(w,S.Q[q].residual)))
 return tuple(E)
def old_scores(S,M,L=None,with_signatures=False):
 """Exact old availability/match N,Z reconstruction from actual
 old KWR+relational portable checkpoint (not gold labels)."""
 K=KModel.read(M.old);P=list(M.programs)
 for m in K.modules:
  a=len(m.writers[0].key);b=len(m.writers[0].value)
  P.append(Program(Shape(m.reader,m.writers,tuple(range(a)),tuple(range(a,a+b))),One(),m.rate))
 L=Ledger(S)if L is None else L;R=L.compile(p.shape for p in P)
 N=[F(1)]*len(S.Q);Z=N.copy();E=[]
 for p in P:
  A=effects(S,R[p.shape],p.renderer);E.append(A)
  for q,b in A:
   Z[q]+=p.rate
   if b:N[q]+=p.rate*S.Q[q].inverse
 return (N,Z,tuple(E))if with_signatures else(N,Z)

def reader_schemas(types,arity,charge=lambda:None):
 """All ordered distinct capture positions canonical sorted; bind
 permutation carries arbitrary pairing. Literal guards at all
 other actual input positions. Lazy finite source proposal, not
 all natural parsing."""
 for X in types:
  I=tuple(i for i,x in enumerate(X)if x not in(b'\t',b'\n'))
  for K in combinations(I,arity):
   charge();S=set(K);yield Schema(tuple(None if i in S else x for i,x in enumerate(X)),K)
def writer_schemas(types,arity,value_arity,charge=lambda:None):
 """All disjoint typed key/value field projections of actual
 completed records, arbitrary arity (ordered values; key field
 order canonical within a standalone equality relation)."""
 for X in types:
  I=tuple(i for i,x in enumerate(X)if emit((x,)) is not None)
  for K in combinations(I,arity):
   for V in permutations(tuple(i for i in I if i not in K),value_arity):
    charge();S=set(K+V);yield Schema(tuple(None if i in S else x for i,x in enumerate(X)),K,V)

def shape_menu(W,readers,charge=lambda:None):
 """Lazy all distinct-field binding and projection layouts for
 a supplied actual typed reusable writer group. Reader arity may
 vary; canonical ordered capture tuple absorbed into bind order.
 Empty projection gives existence (set cardinality 0/1)."""
 if not W:
  for r in readers:charge();yield Shape(r,(),(),())
  return
 n=len(W[0].key)+len(W[0].value)
 for r in readers:
  if not 1<=len(r.key)<=n:continue
  for B in permutations(range(n),len(r.key)):
   for k in range(n+1):
    for P in permutations(range(n),k):
     charge();yield Shape(r,W,B,P)

def count_words(S,results):
 """Finite complete/censor word menu for arbitrary finite per-count
 raw renderer. A shortest completion of longest matched strict
 prefix dominates any longer word with no complete match; extra
 accidental matches only help. Unknown count -> unavailable."""
 G=defaultdict(list)
 for q,U in results:G[len(U)].append(q)
 D={}
 for n,Q in G.items():
  W=set()
  for q in Q:
   a=S.Q[q].residual;w=a if a.endswith(b'\n')else a+b'\n'
   if legal(w):W.add(w)
  if W:D[n]=(tuple(Q),tuple(sorted(W)))
 return D

def occurrences(word,atom,start,charge):
 i=word.find(atom,start)
 while i>=0:
  charge();yield i;i=word.find(atom,i+1)
def list_constraints(U,mode,word,charge=lambda:None):
 """Every exact complete raw affix/separator assignment consistent
 with atom positions; unobserved gap kinds marked None. All splits
 of empty-atom output body into prefix/suffix included."""
 if not legal(word):return
 w=word[:-1];A=[];G=[]
 for row in order(U,mode):
  for j,x in enumerate(row):
   if A:G.append(1 if j else 2)
   A.append(x)
 if not A:
  for i in range(len(w)+1):charge();yield w[:i],None,None,w[i:]
  return
 for i in occurrences(w,A[0],0,charge):
  end=i+len(A[0]);stack=[(1,end,None,None)]
  while stack:
   j,k,f,g=stack.pop();charge()
   if j==len(A):yield w[:i],f,g,w[k:];continue
   typ=G[j-1];old=f if typ==1 else g;a=A[j]
   if old is not None:
    p=k+len(old)
    if w[k:p]==old and w[p:p+len(a)]==a:stack.append((j+1,p+len(a),f,g))
   else:
    for p in occurrences(w,a,k,charge):
     gap=w[k:p];stack.append((j+1,p+len(a),gap if typ==1 else f,gap if typ==2 else g))
def list_candidates(S,results,modes=(0,1,2,3)):
 """Exact finite completion-derived menus (not global censor-only
 renderer search): preserve each matched complete observation,
 unknown separator types from other matches or empty default.
 All strict censor scored on replay. No hardcoded output literal."""
 C=S.C
 for mode in modes:
  D={};seen=set();named=0
  for q,U in results:
   w=S.Q[q].residual
   if not legal(w):continue
   k=order(U,mode),w
   if k in seen:continue
   seen.add(k)
   for p,f,g,s in list_constraints(U,mode,w,C.charge):
    if (p,s)not in D:D[p,s]=({b''},{b''});named+=3
    F0,G0=D[p,s]
    if f is not None and f not in F0:F0.add(f);named+=1
    if g is not None and g not in G0:G0.add(g);named+=1
    C.charge(0,S.named+named+len(seen))
  for (p,s),(A,B)in D.items():
   for f in sorted(A):
    for g in sorted(B):C.charge();yield List(mode,p,f,g,s)

class Fit(KFit):
 """Same actual KWR directed log law and rate proposal optimizer,
 but actual KRL1 physical wire, exact all-use relation results."""
 def __init__(self,S,M,L=None):
  self.S=S;self.M=M;self.N,self.Z,E=old_scores(S,M,L,True);self.effects=set(E);self.lo=F(0);self.hi=F(0);self.bits=S.bits;self.accepted=[];self._upper_cache={}
 def fee(self,h,R,q):
  k=h.wire(),R.wire()
  if any(p.key()==k for p in self.M.programs):return None
  return 8*(Model(self.M.old,self.M.programs+(Program(h,R,q),)).size()-self.M.size())
 def proposal(self,h,R,E):
  if self.fee(h,R,F(1))is None:return None
  return self.offer(h,R,E)
 def upper_tick(self,q):
  if q not in self._upper_cache:
   v=self.S.Q[q].inverse*self.Z[q]/self.N[q];self._upper_cache[q]=log_ticks(v,self.bits)[1]if v>1 else 0
  return self._upper_cache[q]
 def upper(self,Q):return F(sum(self.upper_tick(q)for q in Q),1<<self.bits)
 def accept(self,h,R,results,rate):
  E=effects(self.S,results,R);f=self.fee(h,R,rate)
  if f is None:return None
  lo,hi=self.raw(E,rate)
  if lo<=f:return None
  M=Model.read(Model(self.M.old,self.M.programs+(Program(h,R,rate),)).wire())
  if 8*(len(M.wire())-len(self.M.wire()))!=f:raise AssertionError('actual physical fee')
  self.M=M;self.lo+=lo;self.hi+=hi;equivalent=E in self.effects;self.effects.add(E)
  for q,m in E:
   self.Z[q]+=rate
   if m:self.N[q]+=rate*self.S.Q[q].inverse
   self._upper_cache.pop(q,None)
  A=dict(available=len(E),matched=sum(m for q,m in E),rate=str(rate),fee=f,raw_gain_lo=float(lo),paid_gain_lo=float(lo-f),renderer=type(R).__name__,writer_count=len(h.writers),reader_arity=len(h.reader.key),bind=h.bind,project=h.project,source_equivalent_to_existing_arm=equivalent);self.accepted.append(A);return A

def count_menu(F0,h,results,rate=F(1),max_states=None):
 """Actual all-use directed lower gain per finite word row and
 fixed common rate. DP over (entry count,payload bytes) keeps
 best lower-gain representative; full physical model wire priced
 at end (shared renderer dictionary may miss equal-size reps,
 no global optimality claim). Finite cap unresolved, not exclusion."""
 S=F0.S;C=S.C;B=1<<F0.bits;G=count_words(S,results);rows={};derivative=[];major=[];single=[]
 for n,(Q,W)in G.items():
  d=0;debit=F(0);M=defaultdict(lambda:[0,F(0),0])
  for q in Q:
   C.charge();d+=log_ticks(1+rate/F0.Z[q],F0.bits)[1];debit+=1/F0.Z[q];a=M[S.Q[q].residual];b=S.Q[q].inverse/F0.N[q];a[0]+=log_ticks(1+rate*b,F0.bits)[0];a[1]+=b;a[2]+=1
  A=[]
  for w in W:
   v=0;u=F(0);k=0
   # Complete word plus strict prefix groups. A legal emitted word
   # has no interior LF, so no strict prefix is complete.
   for j in range(len(w)+1):
    C.charge();b=M.get(w[:j])
    if b is not None:v+=b[0];u+=b[1];k+=b[2]
   if not k:continue
   v-=d;u-=debit;fee=len(uv(n)+blob(w));A.append((fee,v,w,u,k))
  if not A:continue
  # Separate proposal seeds derived from exact q->0 derivative and
  # q->infinity matched-frequency term; not exclusions.
  x=max(A,key=lambda z:(z[3],-z[0],z[2]))
  if x[3]>0:derivative.append((n,x[2]))
  x=max(A,key=lambda z:(z[4],z[3],-z[0],z[2]));major.append((n,x[2]))
  # Retain best lower row per actual row payload byte count.
  D={}
  for fee,v,w,u,k in A:
   if fee not in D or (v,w)>D[fee][:2]:D[fee]=(v,w)
   single.append((v-8*B*fee,n,w))
  rows[n]=tuple((fee,v,w)for fee,(v,w)in D.items())
 out=set()
 for R in (derivative,major):
  if R:out.add(Count(tuple(R)))
 if single:
  _,n,w=max(single);out.add(Count(((n,w),)))
 DP={(0,0):(0,())};status='complete lower-score bins'
 for n,A in sorted(rows.items()):
  D=dict(DP)
  refused=False
  for (k,p),(v,R)in DP.items():
   for fee,u,w in A:
    C.charge();z=k+1,p+fee;V=v+u
    if z not in D or V>D[z][0]:
     if max_states is not None and z not in D and len(D)>=max_states:refused=True;break
     D[z]=(V,R+((n,w),))
   if refused:break
  if refused:status='count bins partial; full dictionary alternatives unresolved';break
  C.charge(0,S.named+len(D)+sum(k for k,p in D));DP=D
 best=None
 for (k,p),(v,R)in DP.items():
  if not k:continue
  T=Count(R);f=F0.fee(h,T,rate)
  if f is None:continue
  z=F(v,B)-f
  if best is None or z>best[0]:best=z,T
 if best:out.add(best[1])
 return tuple(sorted(out,key=lambda R:R.wire())),status

def propose(F0,h,results,max_count_states=None,include_lists=True):
 """One actual finite shape decision. Count seeds and q=1 fixed
 dictionary bins, existing raw rate optimizer, one fixed-selected
 rate dictionary refinement; arbitrary complete-derived list
 affixes; strict whole-source lower acceptance only.
 All remaining shape/rate/list censor-only hypotheses unresolved."""
 S=F0.S;C=S.C;U,m=shape_upper(F0,h,results,include_lists)
 if U<=m:return None,dict(tested=0,status='excluded by actual-code lower and all-rate upper',upper=float(U),fee_lower=m)
 Rmenu,status=count_menu(F0,h,results,max_states=max_count_states)
 seen=set();best=None;tested=0
 def test(T):
  nonlocal best,tested
  w=T.wire()
  if w in seen:return
  seen.add(w);tested+=1;E=effects(S,results,T)
  P=F0.proposal(h,T,E)
  if P:
   q=P[1];lo,hi=F0.raw(E,q);v=lo-P[2]
   if v>0 and(best is None or v>best[0]):best=v,T,q
 for T in Rmenu:test(T)
 if best and isinstance(best[1],Count):
  A,s=count_menu(F0,h,results,best[2],max_count_states)
  for T in A:test(T)
  if s!=status:status=status+'; '+s
 # Legacy singleton serializer is a real primitive/comparator.
 test(One())
 if include_lists and h.project:
  for T in list_candidates(S,results):test(T)
 return best,dict(tested=tested,count_status=status)


def fee_lower(F0,h):
 """Universal actual-code lower over a legal new renderer/rate.
 Inline minimal renderer blob; shared dictionary optimistic reuse
 of existing renderer and one-byte new renderer index, existing
 sorted indices cannot decrease on insertion. Actual shape known."""
 M=F0.M;P=M.programs;A=4+len(uv(len(M.old)))+len(M.old)+1
 def r(p):return len(uv(p.rate.numerator))+len(uv(p.rate.denominator))
 sh=h.wire();inline=A+len(uv(len(P)+1))+sum(len(blob(p.shape.wire()))+len(blob(p.renderer.wire()))+r(p)for p in P)+len(blob(sh))+len(blob(b'\2'))+2
 H=tuple(sorted({p.shape.wire()for p in P}|{sh}));J=tuple(sorted({p.renderer.wire()for p in P}));hi={x:i for i,x in enumerate(H)};ji={x:i for i,x in enumerate(J)}
 dictlen=A+len(uv(len(H)))+sum(len(blob(x))for x in H)+len(uv(max(1,len(J))))+(sum(len(blob(x))for x in J)if J else len(blob(b'\2')))+len(uv(len(P)+1))
 dictlen+=sum(len(uv(hi[p.shape.wire()]))+len(uv(ji[p.renderer.wire()]))+r(p)for p in P)+len(uv(hi[sh]))+1+2
 return 8*(min(inline,dictlen)-M.size())
def shape_upper(F0,h,results,include_lists=True):
 """Family-independent safe upper over the finite count/one/list
 primitive menu, before actual costly renderer enumeration.
 Count: one raw output per cardinality, longest strict-prefix
 representative menu sufficient for match-only upper. List:
 necessary atom nonoverlap subsequence in at least one admitted
 order, tied delimiter constraints relaxed. All debits ignored."""
 S=F0.S;C=S.C;B=1<<F0.bits;U=0
 for n,(Q,W)in count_words(S,results).items():
  G=defaultdict(int)
  for q in Q:C.charge();G[S.Q[q].residual]+=F0.upper_tick(q)
  best=0
  for w in W:
   C.charge(len(w)+1);best=max(best,sum(G.get(w[:j],0)for j in range(len(w)+1)))
  U+=best
 V=sum(F0.upper_tick(q)for q,m in effects(S,results,One())if m);W=0
 if include_lists and h.project:
  for q,R in results:
   C.charge();a=S.Q[q].residual
   if b'\t'in a:continue
   if not a.endswith(b'\n'):
    W+=F0.upper_tick(q);continue
   a=a[:-1]
   for mode in range(4):
    t=0;ok=True
    for row in order(R,mode):
     for x in row:
      C.charge();j=a.find(x,t)
      if j<0:ok=False;break
      t=j+len(x)
     if not ok:break
    if ok:W+=F0.upper_tick(q);break
 return F(max(U,V,W),B),fee_lower(F0,h)

def reusable_readers(S,max_arity,include=()):
 """Same declared reuse criterion as KWR: guard/key capture
 pattern must occur with >=2 distinct actual key tuples, except
 explicitly supplied accepted prior readers. No output use.
 Enumerate all arities admitted by actual writer field widths.
 Other singleton guards remain deferred (not impossible)."""
 D={};C=S.C
 for X in S.query_types:
  I=tuple(i for i,x in enumerate(X)if x not in(b'\t',b'\n'))
  for a in range(1,min(max_arity,len(I))+1):
   for K in combinations(I,a):
    C.charge();G=tuple(None if i in K else x for i,x in enumerate(X));h=Schema(G,K);x=tuple(X[i]for i in K)
    if h not in D:D[h]=x
    elif D[h]!=x:D[h]=None
   C.charge(0,S.named+len(D))
 R={h for h,x in D.items()if x is None};R.update(include)
 return tuple(sorted(R,key=lambda h:h.wire())),len(D)

def reader_batches(F0,L,groups,readers,*,batch_records=None):
 """Finite source-only order by actual optimistic output bound.
 Full per-reader shape menu, skip only if every legal shape's
 physical lower exceeds universal output upper. Batch rows by
 exact known number of invocation records; unknown result sizes
 external Meter/AS/wall. All refused/deferred remain unresolved."""
 S=F0.S;C=S.C;P=[];named=0
 for r in readers:
  Q=L.read_uses(r);u=F0.upper(q for q,a in Q)
  H=tuple(h for W in groups for h in shape_menu(W,(r,),C.charge))
  if not H:continue
  f=min(fee_lower(F0,h)for h in H)
  if u<=f:continue
  P.append((u-f,r.wire(),H,len(Q)));named+=len(H)
  C.charge(0,S.named+L._event_records+L._use_records+named)
 # Priority only; incumbent can subsequently change. Structural
 # exclusions against this initial F0 correct for one module now,
 # not global exclusion after other source model edits. Rebuild in
 # other explicit passes, never claim whole architecture optimum.
 A=[];n=0
 for u,w,H,k in sorted(P,key=lambda z:(-z[0],z[1])):
  for h in H:
   if batch_records is not None and A and n+k>batch_records:yield tuple(A);A=[];n=0
   if batch_records is not None and k>batch_records:raise Refused('single shape exceeds result-record cap')
   A.append(h);n+=k
 if A:yield tuple(A)

