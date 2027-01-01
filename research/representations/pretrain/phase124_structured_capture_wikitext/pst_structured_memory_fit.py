"""Minimum actual source acquisition for MOP1, no data included.
Finite offered grammar: arbitrary conjunctions of actual native PST event
fields; variable capture between firings; two consecutive captured values,
any typed context projection (+ optional exact content), last-write pair;
strict CUR/PREV/single and composed GET/CAT word expression trees, code bounded.
Actual old causal target law and whole physical CP. No heldout or target framing.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from array import array
from bisect import bisect_right,bisect_left
from heapq import heappush,heappop
from fractions import Fraction as F
from time import perf_counter
import os,resource
from causal_native_package import blob
from predictive_state_operations import ticks,Work,Refused
from pst_memory_bridge import Guard,Gate,FIELDS,PHASE_FIELDS
from pst_structured_memory_model import (Expr,CUR,PREV,GET,CAT,KeySpec,Body,Model,event,guard_wire)

# Native PST no RPF port in this minimum source model: both phase fields
# are always absent (actual all-history constant; redundant guard/key).
FIELDS0=tuple(i for i in range(len(FIELDS))if i not in PHASE_FIELDS)
class PhysicalRefused(Refused):pass
class Physical:
 """Actual process memory contract; external hard cap remains
 authoritative for allocator/dict/limb growth."""
 def __init__(self,cap,scope='as'):
  if scope not in ('as','rss'):raise ValueError('memory scope')
  if cap is None and scope=='as':
   n=resource.getrlimit(resource.RLIMIT_AS)[0];cap=None if n in (-1,resource.RLIM_INFINITY)else n
  if type(cap)is not int or cap<=0:raise ValueError('actual physical memory cap required')
  if array('Q').itemsize!=8:raise ValueError('actual uint64 packet ABI')
  self.cap=cap;self.scope=scope;self.page=os.sysconf('SC_PAGE_SIZE')
 def extent(self):
  try:
   with open('/proc/self/statm','r')as f:A=f.read().split()
   return int(A[0 if self.scope=='as'else 1])*self.page
  except (OSError,ValueError,IndexError)as e:raise PhysicalRefused('actual process extent unavailable')from e
 def admit(self,extra=0):
  if extra<0:raise ValueError('known pending packet bytes')
  if self.extent()+extra>self.cap:raise PhysicalRefused('actual memory preadmission')
class Source:
 """Immutable old PST causal ledger from actual compact Tape.
 No per-example semantic labels; only raw causal events and p targets.
 """
 def __init__(self,tape,M,W,bits,physical):
  if tape.base!=M.base:raise ValueError('same actual frozen public base')
  self.tape=tape;self.M=M;self.W=W;self.bits=bits;self.scale=1<<bits;self.phys=physical
  physical.admit(array('Q').itemsize*sum(map(len,tape.docs)));self.trace=tape.trace(M,W);self.O=[0];self.raw=[];self.A={};self.P={};self.T={};self.U=[]
  N=sum(map(len,tape.docs));self.fixed=3*N+len(tape.P)+len(tape.docs)*4
  W.charge(0,self.fixed,'structured_source_preflight')
  for d,D in enumerate(tape.docs):
   physical.admit(2*len(D)+array('Q').itemsize*(len(D)+1));b=bytearray();z=array('Q',(0,));q=0
   for i,(l,c)in enumerate(D):
    W.charge(1,self.fixed+len(self.P)+len(self.A)+len(self.T),'structured_old_targets')
    b.append(c);p=self._p(d,i,l,c);t=self.T.get(p)
    if t is None:t=ticks(1/p,bits)[1];self.T[p]=t
    q+=t
    if isinstance(z,array)and q>=1<<64:z=list(z)
    z.append(q)
   self.raw.append(bytes(b));self.O.append(self.O[-1]+len(b))
   self.U.append(z if isinstance(z,array)else tuple(z))
  self.raw=tuple(self.raw);self.O=tuple(self.O);self.U=tuple(self.U);self.N=self.O[-1]
  self.fixed+=len(self.P)+len(self.A)+len(self.T)
  self.raw_upper=sum(U[-1]for U in self.U)
 def _p(self,d,i,l,c):
  s=self.trace[d][i];k=(s,l,c);p=self.P.get(k)
  if p is None:p=self.M.rows[s].prob(self.tape.P[l,c],c);self.P[k]=p
  return p
 def p(self,d,i):
  l,c=self.tape.docs[d][i];return self._p(d,i,l,c)
 def upper(self,d,a,b):return int(self.U[d][b])-int(self.U[d][a])
 def locate(self,t):
  if not 0<=t<self.N:raise ValueError('actual source position')
  d=bisect_right(self.O,t)-1;return d,t-self.O[d]
 def event(self,t):
  d,i=self.locate(t);l,c=self.tape.docs[d][i];s=self.trace[d][i];k=(l,c)
  R=self.A.get(k)
  if R is None:
   g=self.M.owner(self.M.key(l,c));a=self.M.dispatch.get(g,self.M.default);R=(g,a);self.A[k]=R
  g,a=R
  from pst_memory_bridge import Event
  return Event(l,s,None,c,g,a,self.M.ops[a][s],None)
 def guard_upper(self,positions):
  # All byte positions after first actual boundary, until reset.
  if isinstance(positions,range)and positions==range(self.N):
   return sum(self.upper(d,1,len(x))for d,x in enumerate(self.raw)if x)
  U=0;last=-1
  if len(positions)<=len(self.raw)*max(1,len(positions).bit_length()):
   for t in positions:
    d,i=self.locate(t)
    if d!=last:U+=self.upper(d,i+1,len(self.raw[d]));last=d
  else:
   for d,(a,b)in enumerate(zip(self.O,self.O[1:])):
    j=bisect_left(positions,a)
    if j<len(positions)and positions[j]<b:U+=self.upper(d,positions[j]-a+1,b-a)
  return U

@dataclass(frozen=True)
class Boundary:
 doc:int
 pos:int # exclusive after observed boundary byte
 end:int # next boundary pos or actual document end
 word:bytes
 previous:object
 event:object
 tariff:int # optimistic whole possible cursor NLL gain ticks

class Schedule:
 """Lazy exact random-access boundary view. No retained per-byte
 Python Boundary/Event/word records. Every retains range(N)."""
 def __init__(self,S,P,W,tariffs=None):
  self.S=S;self.P=P;self.W=W;self.tariffs=tariffs
  if tariffs is not None and len(tariffs)!=len(P):raise ValueError('actual guard tariff packet')
 def __len__(self):return len(self.P)
 def __getitem__(self,j):
  if not 0<=j<len(self.P):raise IndexError(j)
  S=self.S;P=self.P;t=P[j];d,i=S.locate(t);pos=i+1;start=0;prev=None
  if j and P[j-1]>=S.O[d]:
   start=P[j-1]-S.O[d]+1
   a=P[j-2]-S.O[d]+1 if j>=2 and P[j-2]>=S.O[d]else 0
   prev=S.raw[d][a:start]
  end=P[j+1]-S.O[d]+1 if j+1<len(P)and P[j+1]<S.O[d+1]else len(S.raw[d])
  self.W.charge(1,S.fixed+len(S.A),'structured_lazy_boundary')
  return Boundary(d,pos,end,S.raw[d][start:pos],prev,S.event(t),S.upper(d,pos,end)if self.tariffs is None else int(self.tariffs[j]))
 def __iter__(self):
  for j in range(len(self)):yield self[j]
def schedule(S,positions,W,tariffs=None):return Schedule(S,positions,W,tariffs)

def structure(old_cp,g,e,key=None,writer=None):
 return b'MOP1'+blob(old_cp)+Body(g,e,key if e.uses_get else None,writer if e.uses_get else None,Gate(1,1)).structural()
def minimum_fee(old_cp,g,e,key=None,writer=None):
 # Does not concatenate huge old base CP merely to price candidate.
 z=Body(g,e,key if e.uses_get else None,writer if e.uses_get else None,Gate(1,1)).structural()
 from causal_native_package import u
 return 4+len(u(len(old_cp)))+len(z)+2 # delta actual full CP vs old, min active two tickets
def guard_menu(S,old_cp,W,best,cp_cap,stats,max_fields):
 """Actual full equality-conjunction offer tree over observed values.
 Only no-split extension discarded by source equivalence. Child
 possible support subset and guard code nondecreasing; upper-based
 prune covers every descendant of this offered grammar.
 """
 A=Expr(CUR);scale=1<<S.bits;N=S.N
 def visit(P,pairs,remaining,depth_records):
  g=Guard(pairs)if pairs else None;U=S.guard_upper(P);W.charge(len(P),S.fixed+depth_records+len(S.A),'structured_guard_upper')
  fee=minimum_fee(old_cp,g,A)
  if len(old_cp)+fee>cp_cap or U-8*scale*fee<=best():
   stats['guard_subtrees_excluded']+=1;return
  yield g,P,U
  if len(pairs)>=max_fields:return
  for j,i in enumerate(remaining):
   D=None;Q=None;L=None
   try:
    S.phys.admit(8*len(P));D=defaultdict(lambda:array('Q'))
    for t in P:
     W.charge(1,S.fixed+depth_records+len(P)+len(S.A)+len(D),'structured_guard_partition')
     D[getattr(S.event(t),FIELDS[i])].append(t)
   except (PhysicalRefused,MemoryError):
    D=None;stats['physical_guard_subtrees_deferred']+=1;continue
   if len(D)<=1:continue # same source support, strictly longer guard
   # Prioritize by actual first-event optimistic gain, not guessed
   # frequency. Child code fees known on source support.
   Q=[]
   for x,L in D.items():
    u0=S.guard_upper(L);W.charge(len(L),S.fixed+depth_records+len(P)+len(S.A)+len(D),'structured_guard_priority')
    g0=Guard(pairs+((i,x),));Q.append((u0,g0.wire(),x,L))
   for u0,wire,x,L in sorted(Q,key=lambda q:(-q[0],q[1])):
    yield from visit(L,pairs+((i,x),),remaining[j+1:],depth_records+len(P))
 if N:yield from visit(range(N),(),FIELDS0,0)

def key_contexts(B,S,W,extra=0,fields=None):
 """Lazy exact subset refinement; one compact label vector per
 ancestor, release class dict before recursion. Skip no-split
 fields; cross-path duplicates retained, no hash-only exclusion."""
 n=len(B);S.phys.admit(8*n);L=array('Q',(b.doc for b in B))
 initial=len(set(L))
 def visit(L,k,f,remaining):
  yield f,L
  for j,i in enumerate(remaining):
   Q=None;S.phys.admit(8*n);D={};Q=array('Q')
   for a,b in zip(L,B):
    W.charge(1,S.fixed+extra+8*n*(len(f)+2)+len(D),'structured_key_context_refinement')
    key=(a,getattr(b.event,FIELDS[i]));Q.append(D.setdefault(key,len(D)))
   k0=len(D);del D
   if k0==k:continue
   yield from visit(Q,k0,f+(i,),remaining[j+1:])
 yield from visit(L,initial,(),FIELDS0 if fields is None else tuple(fields))

class Pool:
 """Exact source word identity. Intern actual bytes; no hash-only
 equality and no truncated value. Named caps before materializing
 large CAT; external allocation/time remains separately admitted.
 """
 def __init__(self,S,W,extra=0):
  self.S=S;self.W=W;self.extra=extra;self.words=[None];self.ids={};self.bytes=0;self.vector_bytes=0
 def charge(self,n=1,add=0):
  self.W.charge(n,self.S.fixed+self.extra+self.bytes+len(self.words)+self.vector_bytes+add,'structured_word_vectors')
 def put(self,w):
  if w is None:return 0
  if type(w)is not bytes or not w:raise ValueError('actual nonempty word')
  k=self.ids.get(w)
  if k is None:
   self.charge(len(w),len(w)+1);k=len(self.words)
   if k>=1<<64:raise Refused('source word-id packet width')
   self.words.append(w);self.ids[w]=k;self.bytes+=len(w)
  return k
 def cat(self,a,b):
  if not a or not b:return 0
  x,y=self.words[a],self.words[b]
  self.charge(len(x)+len(y),len(x)+len(y));return self.put(x+y)
 def packet(self,A,n):
  self.S.phys.admit(16*n);return array('Q',A).tobytes()
 def values(self,V):return memoryview(V).cast('Q')
 def vector(self,V):return (self.words[i]for i in self.values(V))

class Writes:
 """Exact last-write temporal index from candidate fixed writer
 transaction. Same source equality partition for all source contexts.
 Each boundary read sees writes at that boundary (after byte).
 """
 def __init__(self,B,L,spec,writer,P,S,W):
  S.phys.admit(16*len(B));self.B=B;self.L=L;self.spec=spec;self.K={};self.refs=0;d0=-1;old=None
  for i,b in enumerate(B):
   if d0!=b.doc:old=None
   w=P.put(b.word);v=P.put(b.previous)
   k=self.key(i,w);x=(k,old)[writer>>1];y=(w,v)[writer&1]
   if x is not None and y:
    A=self.K.get(x)
    if A is None:A=(array('Q'),array('Q'));self.K[x]=A
    A[0].append(i);A[1].append(y);self.refs+=1
   old=k;d0=b.doc;W.charge(1,S.fixed+P.extra+P.bytes+P.vector_bytes+len(B)*10+2*self.refs+len(self.K),'structured_writer_posting')
 def key(self,i,w):
  if not w:return None
  return self.L[i],w if self.spec.content else 0
 def get(self,i,w):
  if not w:return 0
  A=self.K.get(self.key(i,w))
  if not A:return 0
  # At most one actual writer completion at each boundary i.
  j=bisect_right(A[0],i)-1
  return A[1][j]if j>=0 else 0

@dataclass(frozen=True)
class Term:
 expr:Expr
 packet:bytes
 upper:int
@dataclass(frozen=True)
class Offer:
 expr:Expr
 operands:tuple

def term_menu(S,B,g,old_cp,key,writer,W,threshold,cp_cap,stats,max_nodes,extra=0):
 """Code-bounded strict expression closure, source-only quotient by
 exact value vector + usesGET flag. Tree bytes monotone. Availability
 of a context containing a term is subset of that term's actual
 support; upper uses disjoint boundary tariffs. No standalone
 likelihood/derivative based exclusion of joint child terms.
 """
 S.phys.admit(16*len(B)+2*S.N);P=Pool(S,W,extra);A0=P.packet((P.put(b.word)for b in B),len(B));B0=P.packet((P.put(b.previous)for b in B),len(B))
 D=Writes(B,key[1],key[0],writer,P,S,W)if key is not None else None;K=key[0]if key is not None else None
 if D is not None and not D.K:
  stats['empty_writer_routes_excluded']+=1;return # every GET term absent by strictness
 P.extra+=0 if D is None else 2*D.refs+len(D.K)
 seen=set();queued=set();kept=[];Q=[];serial=0;queued_bytes=0;scale=1<<S.bits
 def fee(e):return minimum_fee(old_cp,g,e,K,writer)
 def affordable(e,U):
  t=threshold(e,K if e.uses_get else None)
  # A pure atom in a memory route can be a child of the OTHER
  # simple-control class; retain if either class could still pay.
  if D is not None and e.tag in(CUR,PREV):t=min(t,threshold(Expr(GET,(e,)),K))
  f=fee(e);return len(old_cp)+f<=cp_cap and U-8*scale*f>t
 def push(e,args,U):
  nonlocal serial,queued_bytes
  w=e.wire()
  if len(w)>max_nodes:stats['term_beyond_offer_depth']+=1;return
  if w in queued:return
  if not affordable(e,U):stats['term_contexts_excluded']+=1;return
  serial+=1;P.charge(1,queued_bytes+len(queued)+len(Q)*4+len(kept)*3+len(w));queued_bytes+=len(w)
  queued.add(w);heappush(Q,(len(w),w,serial,Offer(e,args),U))
 U=sum(b.tariff for b in B)
 push(Expr(CUR),(),U);push(Expr(PREV),(),U)
 while Q:
  _,w,_,O,U=heappop(Q);e=O.expr
  if not affordable(e,U):stats['term_contexts_excluded']+=1;continue
  a=O.operands
  if e.tag==CUR:V=A0
  elif e.tag==PREV:V=B0
  elif e.tag==GET:
   P.charge(len(B),8*len(B));V=P.packet((D.get(i,v)for i,v in enumerate(P.values(a[0].packet))),len(B))
  else:
   # Exact conservative materialization bytes for this entire CAT
   # offer, before allocating words; no per-byte procfs polling.
   X=P.values(a[0].packet);Y=P.values(a[1].packet);P.charge(len(B))
   n=sum(len(P.words[x])+len(P.words[y])for x,y in zip(X,Y)if x and y)
   S.phys.admit(n+16*len(B))
   P.charge(len(B),8*len(B));V=P.packet((P.cat(x,y)for x,y in zip(X,Y)),len(B))
  u0=sum(b.tariff for b,x in zip(B,P.values(V))if x);P.charge(len(B))
  if not affordable(e,u0):stats['term_contexts_excluded']+=1;continue
  k=e.uses_get,V
  if k in seen:
   stats['term_value_quotient']+=1;continue
  P.charge(0,len(V));seen.add(k);P.vector_bytes+=len(V)
  T=Term(e,V,u0);kept.append(T)
  # Actual whole root candidate; no unused memory metadata in pure
  # route. Pure terms in memory route remain child reuse, not scored twice.
  if D is None or e.uses_get:yield T,P,K,writer
  if D is not None:push(Expr(GET,(e,)),(T,),u0)
  # Strict concatenation. Before materialization, intersection
  # support bound <= min tariffs; exact intersection later optional.
  for R in kept:
   P.charge()
   U=min(T.upper,R.upper)
   push(Expr(CAT,(e,R.expr)),(T,R),U)
   if R is not T:push(Expr(CAT,(R.expr,e)),(R,T),U)


def replay(M,S,W,bits):
 """Independent decoded native full raw chronological replay before
 publication of any strict source/comparator incumbent."""
 lo=hi=0;R=M.reader();C={}
 for d,raw in enumerate(S.raw):
  R.reset()
  for i,y in enumerate(raw):
   # Named live state/index count; external physical memory separate.
   W.charge(1,S.fixed+len(C)+len(R.D)*3+len(R.cap)+(len(R.cursor[0])if R.cursor else 0),'structured_decoded_full_replay')
   p=R.observe(y);a=S.p(d,i);k=(p,a);v=C.get(k)
   if v is None:v=ticks(p/a,bits);C[k]=v
   lo+=v[0];hi+=v[1]
 return lo,hi

def fit(tape,old,W,competitor_paid=0,cp_cap=None,progress=None,control_progress=None,scorer=None,max_guard_fields=1,max_term_nodes=3,physical_bytes=None,memory_scope='as',postings=None,offer_hook=None,admission_progress=None,guard_work_cap=None,guard_seconds=None,verification_seconds=None):
 """Actual first structured birth. Default finite offer: every/one
 actual equality guard and all expression trees through the first
 non-simple composition code size (3 nodes). Not a semantic cap:
 supply larger finite offers if actual cost/evidence warrants.
 All unoffered deeper guards/trees and operation libraries unresolved.
 Exact rate solver over actual gate widths; decoded all-source replay.
 """
 if scorer is None:import event_cursor_gate as scorer
 from mop_guard_admission import adaptive_guards
 if guard_work_cap is not None and(type(guard_work_cap)is not int or guard_work_cap<1)or any(x is not None and x<=0 for x in (guard_seconds,verification_seconds)):raise ValueError('actual route resource contract')
 if type(competitor_paid)is not int or competitor_paid<0:raise ValueError('same-old-source directed incumbent')
 if type(max_guard_fields)is not int or not 0<=max_guard_fields<=len(FIELDS0)or type(max_term_nodes)is not int or max_term_nodes<1:raise ValueError('explicit finite offered grammar extent')
 bits=(8*max(1,tape.N)).bit_length()+8;scale=1<<bits;oldcp=old.wire(W)
 if cp_cap is not None and cp_cap<len(oldcp):raise Refused('incumbent outside CP cap')
 phys=Physical(physical_bytes,memory_scope)
 try:S=Source(tape,old,W,bits,phys)
 except (Refused,MemoryError)as e:return None,dict(status='resource partial: source ledger '+(str(e)or type(e).__name__),paid_lower=competitor_paid,bits=bits,work=W.n,peak_named=W.peak)
 # Preserve independently strongest simple copy controls even if
 # a stronger fixed row/structured candidate is already incumbent.
 cap=len(oldcp)+max(0,(S.raw_upper-1)//(8*scale))
 if cp_cap is not None:cap=min(cp_cap,cap)
 best=competitor_paid;winner=None;stats=Counter();controls={'identity_copy':0,'copy_same_state':0};control_upper=dict(controls);control_meta={};global_upper=competitor_paid
 status='complete finite offered grammar (other operations/deeper offers unresolved)'
 def classify(e,k):
  if e.simple:return 'copy_same_state'if k is not None and not k.content else'identity_copy'
  return 'structured_memory'if e.uses_get else'composed_capture'
 def threshold(e,k):
  cls=classify(e,k)
  return controls[cls]if cls in controls else best
 def guard_bound():return min(controls.values())
 def score(g,B,T,P,k,w):
  nonlocal best,winner,global_upper,status
  e=T.expr;cls=classify(e,k);stats['root_offers_'+cls]+=1
  # Whole actual old CP need not be copied for every losing term.
  fixed=len(oldcp)+minimum_fee(oldcp,g,e,k,w)-2;prefix=None
  # Budget one actual decoded N-byte verification before spending
  # on a proposed gate. Wall reserve only from explicit actual
  # caller resource contract, no inferred rate from named ops.
  if W.cap-W.n<S.N+len(B):raise Refused('named verified-candidate admission')
  fullcap,fullend=W.cap,W.end
  if fullcap!=float('inf'):W.cap=fullcap-S.N
  if verification_seconds is not None:W.end=fullend-verification_seconds
  def encode_gate(b,a):
   nonlocal prefix
   if prefix is None:prefix=structure(oldcp,g,e,k,w)
   if len(prefix)!=fixed:raise AssertionError('actual fixed physical fee')
   return prefix+Gate(b,a).wire()
  try:
   P.charge(len(B),len(B))
   Z=offer_hook(S,B,g,T,P,k,w)if offer_hook else None # ONLY visited standalone terms
   if Z is None:Z=scorer.profile(S,B,P.vector(T.packet),bits,W)
   elif not isinstance(Z,scorer.Profile):raise ValueError('actual same scorer profile contract for hook reuse')
   R=scorer.fit_gate(Z,oldcp,fixed,encode_gate,bits,W,incumbent=threshold(e,k),cp_cap=cap)
  finally:W.cap=fullcap;W.end=fullend
  if R.upper is not None:
   global_upper=max(global_upper,R.upper)
   if cls in controls:control_upper[cls]=max(control_upper[cls],R.upper)
  else:status='resource partial: gate upper unresolved'
  if not R.complete:stats['gate_partial']+=1;status='resource/precision partial: gate search'
  if R.cp is None:return
  cp=R.cp;M=Model.read(cp)
  if M.wire()!=cp:raise AssertionError('actual portable accepted CP')
  a,b=replay(M,S,W,bits);rl,rh=R.raw
  if b<rl or rh<a:raise AssertionError('cursor profile vs decoded full replay disjoint')
  lo=max(a,rl)-R.fee;hi=min(b,rh)-R.fee
  meta=dict(classification=cls,paid_lower=lo,paid_upper=hi,bits=bits,cp_bytes=len(cp),_wire=cp,gate_status=R.status,gate_tickets=R.tickets)
  if cls in controls and lo>controls[cls]:
   controls[cls]=lo;control_meta[cls]=dict(paid_lower=lo,paid_upper=hi,cp_bytes=len(cp),gate_tickets=R.tickets)
   stats['strict_copy_control_incumbents']+=1
   if control_progress:control_progress(M,meta)
  if lo>best:
   best=lo;winner=M;stats['strict_incumbents']+=1
   if progress:progress(M,meta)
 try:
  for g,positions,E,plan in adaptive_guards(S,W,postings,oldcp,minimum_fee,cap,guard_bound,threshold,max_guard_fields,max_term_nodes,stats):
   stats['guards']+=1
   B=schedule(S,positions,W,E.tariffs);at=perf_counter();wn=W.n
   meta=dict(origin=plan.origin,count=E.count,docs=E.docs,repeated=E.repeated,varying_fields=E.fields,
             upper_copy=E.upper_copy,upper_all=E.upper_all,planned_named=E.work.named,
             initial_named=plan.initial_work.named,gate_offers_upper=E.work.gate_offers,
             profile_bytes_upper=E.work.profile_bytes,replay_bytes_upper=E.work.replay_bytes,
             guard=None if g is None else g.wire().hex(),actual_work_before=wn)
   if admission_progress:admission_progress('admit',meta)
   fullcap,fullend=W.cap,W.end
   # Explicit caller actual guard/time admission, not invented wall
   # rates. Smaller sparse offers scheduled before dense fallback.
   if guard_work_cap is not None:W.cap=min(fullcap,W.n+guard_work_cap)
   if guard_seconds is not None:W.end=min(fullend,at+guard_seconds)
   def route(key=None,writer=None,extra=0):
    nonlocal status
    try:
     for T,P,k,w in term_menu(S,B,g,oldcp,key,writer,W,threshold,cap,stats,max_term_nodes,extra):score(g,B,T,P,k,w)
    except (PhysicalRefused,MemoryError):
     stats['physical_routes_deferred']+=1;status='resource partial: physical route'
   try:
    route()
    if not E.repeated:
     # At most one boundary per reset doc: only current->current
     # can write; every strict output absent or a fixed repetition
     # of current capture. Any memory-root expression dominated
     # on this source by <=size pure Expr; preserve independently
     # best same-state one-GET comparator via exact minimal rep.
     stats['one_boundary_memory_routes_dominated']+=1
     if max_term_nodes>=2:
      e=Expr(GET,(Expr(CUR),));k=KeySpec(False,());ff=minimum_fee(oldcp,g,e,k,0)
      if len(oldcp)+ff<=cap and E.upper_copy-8*scale*ff>controls['copy_same_state']:
       P=Pool(S,W);S.phys.admit(16*len(B)+S.N)
       V=P.packet((P.put(b.word)for b in B),len(B))
       score(g,B,Term(e,V,E.upper_copy),P,k,0)
    else:
     try:
      for f,L in key_contexts(B,S,W,fields=E.fields):
       stats['key_profiles']+=1
       for content in(False,True):
        spec=KeySpec(content,f)
        for writer in range(4):
         stats['writer_routes']+=1;route((spec,L),writer,8*len(B)*(len(f)+1))
     except (PhysicalRefused,MemoryError):
      stats['physical_key_profiles_deferred']+=1;status='resource partial: physical key profiles'
   except (PhysicalRefused,MemoryError):
    stats['guard_materialization_deferred']+=1;status='resource partial: physical guard route'
   except Refused:
    # Actual guard-local cap (or a large next named allocation)
    # can defer this route while smaller later guards still fit.
    if W.n>=fullcap or perf_counter()>=fullend:raise
    stats['guard_work_deferred']+=1;status='resource partial: guard work/time admission'
   finally:
    W.cap=fullcap;W.end=fullend
    if admission_progress:admission_progress('finish',dict(meta,actual_work=W.n-wn,actual_seconds=perf_counter()-at))

 except (Refused,MemoryError,RecursionError)as e:status='resource partial: '+(str(e)or type(e).__name__)
 if any(stats[k]for k in ('physical_guard_subtrees_deferred','private_guard_catalog_deferred','guard_admission_deferred','guard_child_partition_deferred','guard_materialization_deferred','guard_work_deferred')):status='resource partial: deferred guard plans'
 # Gate upper may overlap accepted lower; no certified complete
 # global optimum claim. Source total old NLL remains safe all-menu
 # upper for all actual positive-extra-code architecture offers.
 return winner,dict(status=status,scope='fixed-old raw source; finite offered observed guards/capture/two-slot writers/strict GET-CAT trees; wider structures unresolved',
  paid_lower=best,bits=bits,cp_cap=cap,old_cp_bytes=len(oldcp),optimistic_global_paid_upper=S.raw_upper,visited_gate_upper=global_upper,
  copy_control_lower=controls,visited_copy_control_upper=control_upper,copy_control_meta=control_meta,max_guard_fields=max_guard_fields,max_term_nodes=max_term_nodes,
  stats=dict(stats),work=W.n,peak_named=W.peak,physical_cap=phys.cap,memory_scope=phys.scope)

