"""MOP1 adaptive source guard admission, no source data included.
Actual compact postings/counts, safe finite reader-class prefix upper,
structural full-route work geometry and exact named resource deferrals.
Ordering is optimistic payoff per named work, not probabilistic success.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from array import array
from bisect import bisect_left
from heapq import merge
from fractions import Fraction as F
from time import perf_counter
from pst_memory_bridge import Guard,FIELDS,PHASE_FIELDS
from pst_structured_memory_model import Expr,CUR,PREV,GET,CAT,KeySpec
from predictive_state_operations import Refused
FIELDS0=tuple(i for i in range(len(FIELDS))if i not in PHASE_FIELDS)
PUBLIC=(0,3,4,5)
@dataclass(frozen=True,slots=True)
class Syntax:
 nodes:int
 pure:int
 all:int
 cat_pure:int
 cat_all:int
 get_root:int
 max_words:int
 @classmethod
 def count(cls,L):
  # Exact offered prefix-tree syntax counts. All positive nodes
  # integer, no preset grammar depth beyond declared finite menu.
  p=[0,2];t=[0,2];c=0;g=0
  for n in range(2,L+1):
   a=sum(p[i]*p[n-1-i]for i in range(1,n-1))
   b=sum(t[i]*t[n-1-i]for i in range(1,n-1))
   p.append(a);t.append(b+t[n-1]);c+=b;g+=t[n-1]
  return cls(L,sum(p),sum(t),sum(p)-2,c,g,(L+1)//2)
@dataclass(frozen=True,slots=True)
class WorkPlan:
 boundary_vector:int
 context:int
 term_pairs:int
 profile_bytes:int
 replay_bytes:int
 word_bytes:int
 gate_offers:int
 gate_group_one_pass:int
 preparation:int
 @property
 def named(self):
  return (self.boundary_vector+self.context+self.term_pairs+self.profile_bytes+
          self.replay_bytes+self.word_bytes+self.gate_group_one_pass+self.preparation)
def full_plan(n,v,N,A,Lsum,syntax,repeat=True,prep=0,unique_p=None):
 """Conservative major-work geometry (not hard total W bound).
 Actual number of field profiles <=2^v; enumerate all 4 writers
 ×2 key modes and every syntax tree. Include full possible decoded
 replays, profile bytes, capture/concat bytes; gate exact loops/
 limbs, Python allocator/wall unknown, report separately."""
 key_profiles=1<<v
 R=8*key_profiles if repeat and syntax.all>syntax.pure else 0
 rm=syntax.all-syntax.pure
 # Reference driver visits: initial current/previous packets and
 # tariffs, support pass each expression, vector eval GET/CAT,
 # CAT length pass, final root export/profile passes. Writer pass.
 p=n*(3+3*syntax.pure+2*syntax.cat_pure)
 q=n*(4+syntax.all+2*rm+syntax.get_root+2*syntax.cat_all)
 if not repeat and syntax.nodes>=2:
  # One exact cheapest same-state representative GET(CUR).
  p+=3*n
  singleton=1
 else:singleton=0
 roots=syntax.pure+R*rm+singleton
 context=n*(1+v*key_profiles)if R else 0
 pairs=2*(syntax.pure**2+R*syntax.all**2)
 word=(syntax.cat_pure+R*syntax.cat_all)*syntax.max_words*Lsum
 return WorkPlan(p+R*q,context,pairs,roots*A,roots*N,word,roots,
                 roots*min(A,unique_p if unique_p is not None else A),prep)

class Support:
 """Actual immutable source support descriptors. Public atom arrays
 are shared by reference, private state scans only if needed."""
 def __init__(self,S,kind,value,count):
  self.S=S;self.kind=kind;self.value=value;self.count=count
 def prep(self):
  if self.kind in('all','array'):return 0
  if self.kind=='parts':
   P,I=self.value;k=len(I);return 0 if k==1 else min(self.S.N,self.count*max(1,k.bit_length())+k)
  return self.S.N
 def iterate(self,W):
  S=self.S
  if self.kind=='all':return range(S.N)
  if self.kind=='array':return self.value
  if self.kind=='parts':
   P,I=self.value
   if len(I)==1:return P.post[I[0]]
   A=tuple(P.post[i]for i in I);cost=self.count*max(1,len(I).bit_length())+len(I)
   # Same exact named selector as existing packed postings; use
   # actual current Work (old shared posting Work may be exhausted).
   if cost<=S.N:
    W.charge(cost,kind='mop_guard_posting_merge');return merge(*A)
   ids=set(I)
   def dense():
    t=0
    for D in S.tape.docs:
     for atom in D:
      W.charge(1,kind='mop_guard_dense_membership')
      if P.ids[atom]in ids:yield t
      t+=1
   return dense()
  field,state=self.value
  def private():
   for d,T in enumerate(S.trace):
    o=S.O[d];n=len(T)
    for i in range(n):
     W.charge(1,kind='mop_private_guard_scan')
     s=T[i]if field==1 else T[i+1]if i+1<n else S.event(o+i).next_state
     if s==state:yield o+i
  return private()
 def random(self,W):
  if self.kind=='all':return range(self.S.N)
  if self.kind=='array':return self.value
  if self.kind=='parts'and len(self.value[1])==1:return self.value[0].post[self.value[1][0]]
  self.S.phys.admit(8*self.count)
  A=array('Q',self.iterate(W))
  if len(A)!=self.count:raise ArithmeticError('actual guard support count')
  return A

@dataclass(slots=True)
class GuardPlan:
 guard:object
 support:Support
 vary_upper:int
 origin:str
 next_fields:tuple
 count_upper:int
 initial_work:WorkPlan
 priority:object
@dataclass(frozen=True,slots=True)
class Evidence:
 count:int
 docs:int
 repeated:bool
 varying:int
 fields:tuple
 upper_copy:int
 upper_all:int
 subtree_upper:int
 active_bytes:int
 maxlen_sum:int
 tariffs:object
 work:WorkPlan

def guard_evidence(S,D,syntax,W,packet=True):
 """One streaming pass over actual sorted boundary positions.
 Any nonempty output term starts with a byte of an actual already
 completed capture; output concatenates <=max_words such captures
 (GET always returns one actual stored capture). Relax unknown
 keys/writer to ANY prior/current completed capture, no mismatch
 penalty, any gate. Safe entire current schedule/reader grammar
 upper, but NOT a descendant guard upper (capture partition changes).
 """
 n=D.count;T=None
 if packet:
  try:S.phys.admit(8*n);T=array('Q')
  except (Refused,MemoryError):T=None
 it=iter(D.iterate(W));t=next(it,None);nxt=next(it,None)
 d0=-1;start=0;count=0;docs=0;repeat=False;v=set();H=None;maxword=0;firstE=None
 U1=U=coarse=active=Ls=0
 while t is not None:
  d,i=S.locate(t);p=i+1
  same_next=nxt is not None and nxt<S.O[d+1]
  end=nxt-S.O[d]+1 if same_next else len(S.raw[d])
  W.charge(1,S.fixed+len(S.A)+(len(T)if T is not None else 0),'mop_actual_guard_evidence')
  if d!=d0:
   docs+=1;start=0;H=[0]*256;maxword=0;firstE=None
   coarse+=S.upper(d,p,len(S.raw[d]))
   if same_next:firstE=S.event(t)
  else:
   repeat=True
   if len(v)<len(FIELDS0):
    e=S.event(t)
    if firstE is None:raise ArithmeticError('actual same-doc event context')
    for f in FIELDS0:
     if getattr(firstE,FIELDS[f])!=getattr(e,FIELDS[f]):v.add(f)
  wlen=p-start;y=S.raw[d][start]
  H[y]=max(H[y],wlen);maxword=max(maxword,wlen);Ls+=maxword
  z=0
  if p<end:
   # Max possible physical cursor work, incl an initial mismatch.
   active+=min(end-p,syntax.max_words*maxword)
   a=H[S.raw[d][p]]
   if a:
    U1+=S.upper(d,p,min(end,p+a))
    z=S.upper(d,p,min(end,p+a+(syntax.max_words-1)*maxword));U+=z
  if T is not None:
   if z>=1<<64:T=None
   else:
    try:T.append(z)
    except MemoryError:T=None
  count+=1;start=p;d0=d;t=nxt;nxt=next(it,None)
 if count!=n:raise ArithmeticError('actual guard cardinality')
 # Lsum accounts for all earlier possible output words; same
 # state comparator single representative if no doc repeats.
 work=full_plan(n,len(v),S.N,active,Ls,syntax,repeat,D.prep(),len(S.P))
 return Evidence(count,docs,repeat,len(v),tuple(sorted(v)),U1,U,coarse,active,Ls,T,work)

def class_offers(L):
 A=Expr(CUR);G=Expr(GET,(A,));K=KeySpec(False,())
 yield 'identity_copy',A,None,None
 if L>=2:yield 'copy_same_state',G,K,0
 if L>=3:
  yield 'composed_capture',Expr(CAT,(A,A)),None,None
  yield 'structured_memory',Expr(GET,(G,)),KeySpec(True,()),0

def current_viable(S,g,E,oldcp,fee,cp_cap,threshold,syntax):
 """Current schedule class ceilings. No-repeat structured memory
 source-dominated by pure repetitions, but comparator one GET
 separate. Only actual fee lower and safe prefix bounds used."""
 U=0;viable=False;B=1<<S.bits
 for cls,e,k,w in class_offers(syntax.nodes):
  if cls=='structured_memory'and not E.repeated:continue
  u0=E.upper_copy if e.simple else E.upper_all
  f=fee(oldcp,g,e,k,w)
  if len(oldcp)+f>cp_cap:continue
  x=u0-8*B*f-threshold(e,k);U=max(U,x)
  viable|=x>0
 return viable,U

def catalog(S,W,postings,oldcp,fee,cp_cap,guard_threshold,syntax,stats,max_fields):
 """Public field guard counts from existing immutable compact atom
 postings, no N per-event Python records or R*256 materialization.
 Private state/next counts from actual compact pre-byte trace
 (next trace shift, last event native map); positions lazy scans.
 """
 if max_fields and postings is None:
  S.phys.admit(8*S.N)
  from pst_compact_acquire_v2 import Postings
  postings=Postings(S.tape,W,S.fixed);stats['postings_built']+=1
 elif max_fields:
  if postings.T is not S.tape or tuple(postings.O)!=S.O:raise ValueError('actual same immutable source postings')
  stats['postings_reused']+=1
 if max_fields:
  S.fixed+=postings.records;W.charge(0,S.fixed,'mop_shared_postings_extent')
 D=[0];Q=[0]
 for x in sorted((a[-1]for a in S.U),reverse=True):D.append(D[-1]+int(x))
 for x in sorted(map(len,S.raw),reverse=True):Q.append(Q[-1]+x)
 maxdoc=max(map(len,S.raw),default=0);scale=1<<S.bits
 A=Expr(CUR);plans=[]
 def add(g,sup,origin,v,remain):
  m=sup.count
  if not m:return
  if g is not None and m==S.N:
   stats['guard_source_no_split']+=1;return
  u0=D[min(m,len(D)-1)];f=fee(oldcp,g,A)
  if len(oldcp)+f>cp_cap or u0-8*scale*f<=guard_threshold():
   stats['guard_count_subtrees_excluded']+=1;return
  rep=m>=2
  work=full_plan(m,v,S.N,Q[min(m,len(Q)-1)],m*(1 if m==S.N else maxdoc),syntax,rep,2*sup.prep()+m,len(S.P))
  # Optimistic payoff per conservative structural work envelope:
  # not Bayes probability or physical predicted time. Every dealt
  # separately after all positive proper source support plans.
  rank=F(u0-8*scale*f-guard_threshold(),max(1,work.named))
  plans.append(GuardPlan(g,sup,v,origin,remain,u0,work,(not rep,-rank,m, b''if g is None else g.wire())))
 if max_fields:
  groups={i:defaultdict(list)for i in PUBLIC};atom_values=[]
  for j,(l,c)in enumerate(postings.atoms):
   if not len(postings.post[j]):atom_values.append(None);continue
   R=S.A.get((l,c))
   if R is None:
    g=S.M.owner(S.M.key(l,c));a=S.M.dispatch.get(g,S.M.default);R=(g,a);S.A[l,c]=R
   g,a=R;V={0:l,3:c,4:g,5:a};atom_values.append(V)
   W.charge(1,S.fixed+len(atom_values)+len(S.A),'mop_public_guard_catalog')
   for k,v in V.items():groups[k][v].append(j)
  for f in PUBLIC:
   for val,I in groups[f].items():
    P=tuple(postings.post[j]for j in I);m=sum(map(len,P));v=sum(len({atom_values[j][k]for j in I})>1 for k in PUBLIC if k!=f)+2*int(S.M.K>1)
    g=Guard(((f,val),));remaining=tuple(i for i in FIELDS0 if i>f)
    W.charge(len(I),S.fixed+len(plans)+len(S.A),'mop_public_guard_count')
    add(g,Support(S,'parts',(postings,tuple(I)),m),'public postings',v,remaining)
  del groups,atom_values
  if S.M.K>1:
   # All-history event next state = actual next pre-byte state in
   # same doc except last observed byte, where explicitly compute.
   C=Counter()
   try:
    W.charge(S.N,S.fixed+len(plans),'mop_private_guard_counts')
    for T in S.trace:C.update(T)
    Z=Counter(C)
    for d,T in enumerate(S.trace):
     if len(T):Z[T[0]]-=1;Z[S.event(S.O[d+1]-1).next_state]+=1
    for f,A0 in ((1,C),(6,Z)):
     for s,m in sorted(A0.items()):
      if m<=0:continue
      g=Guard(((f,s),));remain=tuple(i for i in FIELDS0 if i>f)
      add(g,Support(S,'private',(f,s),m),'private actual trace',len(FIELDS0)-1,remain)
   except (Refused,MemoryError):
    stats['private_guard_catalog_deferred']+=1
    # No private unseen count inference.
 allsup=Support(S,'all',None,S.N)
 # Keep Every as full-schedule fallback, not ahead of sparse
 # promising alternatives without any evidence of wall superiority.
 plans.sort(key=lambda x:x.priority)
 n0=len(plans);stats['proper_guard_plans']=n0
 add(None,allsup,'every fallback',len(FIELDS0),())
 return plans,D,Q

def adaptive_guards(S,W,postings,oldcp,fee,cp_cap,guard_threshold,threshold,max_fields,max_nodes,stats):
 from pst_structured_memory_fit import PhysicalRefused
 syntax=Syntax.count(max_nodes);scale=1<<S.bits;A=Expr(CUR)
 plans,D,Q=catalog(S,W,postings,oldcp,fee,cp_cap,guard_threshold,syntax,stats,max_fields)
 # Actual declared finite named budget; no assumed wall rate.
 def remaining():
  return max(0,W.cap-W.n)
 def process(P,depth_records=0):
  g=P.guard;n=P.support.count;f=fee(oldcp,g,A);coarse=P.count_upper
  if len(oldcp)+f>cp_cap or coarse-8*scale*f<=guard_threshold():
   stats['guard_count_subtrees_excluded']+=1;return
  # Current driver cannot certify any strict candidate with less
  # than one evidence pass plus full decoded replay.
  if remaining()<S.N+n+P.support.prep():
   stats['guard_admission_deferred']+=1;return
  E=guard_evidence(S,P.support,syntax,W)
  if E.subtree_upper-8*scale*f<=guard_threshold():
   stats['guard_coarse_subtrees_excluded']+=1;return
  can,U=current_viable(S,g,E,oldcp,fee,cp_cap,threshold,syntax)
  pos=None
  if can:
   if remaining()<S.N+n+P.support.prep():stats['guard_admission_deferred']+=1
   else:
    pos=P.support.random(W)
    stats['guard_refined_admitted']+=1
    yield g,pos,E,P
  else:stats['guard_current_prefix_excluded']+=1
  # First-symbol evidence DOES NOT exclude descendants. Only
  # generic count/first-boundary suffix and code lower do.
  pairs=()if g is None else g.pairs
  if g is None or len(pairs)>=max_fields or not P.next_fields:return
  if pos is None:pos=P.support.random(W)
  for j,k in enumerate(P.next_fields):
   M=None;A1=None
   try:
    S.phys.admit(8*n);M=defaultdict(lambda:array('Q'))
    for t in pos:
     W.charge(1,S.fixed+depth_records+n+len(M),'mop_guard_child_partition')
     M[getattr(S.event(t),FIELDS[k])].append(t)
   except (PhysicalRefused,MemoryError):
    M=None;stats['guard_child_partition_deferred']+=1;continue
   if len(M)<=1:continue
   kids=[]
   for x,L in M.items():
    h=Guard(pairs+((k,x),));m=len(L);u0=D[min(m,len(D)-1)];v=max(0,len(FIELDS0)-len(h.pairs))
    cp=full_plan(m,v,S.N,Q[min(m,len(Q)-1)],m*max(map(len,S.raw),default=0),syntax,m>=2,0,len(S.P))
    ff=fee(oldcp,h,A);rank=F(max(0,u0-8*scale*ff-guard_threshold()),max(1,cp.named))
    kids.append(GuardPlan(h,Support(S,'array',L,m),v,'child actual partition',P.next_fields[j+1:],u0,cp,(m<2,-rank,m,h.wire())))
   for child in sorted(kids,key=lambda x:x.priority):yield from process(child,depth_records+n)
 try:
  for P in plans:
   try:yield from process(P)
   except (PhysicalRefused,MemoryError):stats['guard_materialization_deferred']+=1
 except Refused:raise

