"""Proper typed raw renewal with persistent causal object labels.
Offline exact unknown segmentation + lifetime factor frontier.
Type-conditioned lexical arm replaces raw segment probability.
No target boundaries/labels, no cross-record identity parameter."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import prod
from time import perf_counter
from phase72_common import Meter,Refused,put,get,field,readfield
from phase72_common import norm,row_wire,row_read,ticket_fit,row_terms,ExactCompare

@dataclass(frozen=True)
class Birth:
 id:int
 at:int
 release:int  # exclusive causal availability before launch
 prior:tuple
 key:bytes|None=None # actual source context row, not raw object identity
 def __post_init__(self):
  if not isinstance(self.id,int)or self.id<0 or not 0<=self.at<self.release or not self.prior or min(self.prior)<0 or sum(self.prior)!=1:raise ValueError('proper birth/lifetime')

class Factor:
 """Finite exact nonnegative function of persistent type labels."""
 def __init__(self,scope,table):
  self.scope=tuple(scope);self.table={tuple(a):F(x)for a,x in table.items()if x}
  if len(set(self.scope))!=len(self.scope)or any(x<0 or len(a)!=len(self.scope)for a,x in self.table.items()):raise ValueError('factor')
 def val(self,a):return self.table.get(tuple(a),F(0))
 def scale(self,c):
  c=F(c);assert c>=0;return Factor(self.scope,{a:c*x for a,x in self.table.items()})
 @classmethod
 def scalar(cls,x):return cls((),{():F(x)})
 @classmethod
 def unary(cls,v,row):return cls((v,),{(h,):F(x)for h,x in enumerate(row)})
 def check(self,D):
  assert all(v in D for v in self.scope)
  assert all(all(0<=h<D[v]for v,h in zip(self.scope,a))for a in self.table)
 def __bool__(self):return bool(self.table)

def multiply(A,B,D,meter=None,deadline=float('inf')):
 """Exact local product over union of actual scopes (not global world).
 Sparse zero support retained."""
 if not A or not B:return Factor(tuple(sorted(set(A.scope)|set(B.scope))),{})
 if not A.scope:return B.scale(A.val(()))
 if not B.scope:return A.scale(B.val(()))
 U=tuple(sorted(set(A.scope)|set(B.scope)));p={v:i for i,v in enumerate(U)};ia=tuple(p[v]for v in A.scope);ib=tuple(p[v]for v in B.scope);T={}
 for a in product(*(range(D[v])for v in U)):
  if perf_counter()>=deadline:raise Refused('deadline')
  if meter:meter.add('arc_local_factor_cells')
  x=A.val(tuple(a[i]for i in ia))*B.val(tuple(a[i]for i in ib))
  if x:T[a]=x
 return Factor(U,T)

class LexicalBank:
 """Actual low-bit type-conditioned proper NONEMPTY raw word source.
 Shared raw dictionary/trie, one proper ticket row per type. Unknown
 raw text handled by ordinary literal/other reserve at outer renewal."""
 def __init__(self,atoms,rows):
  self.atoms=tuple(atoms);self.rows=tuple(tuple(r)for r in rows);H=len(self.rows);K=len(self.atoms)
  if H<1 or not K or self.atoms!=tuple(sorted(set(self.atoms)))or any(not isinstance(w,bytes)or not w for w in self.atoms)or any(len(r)!=K or min(r)<0 or not any(r)or any(not isinstance(x,int)for x in r)for r in self.rows):raise ValueError('proper lexical types')
  self.P=tuple(norm(r)for r in self.rows);self.trie=[{}];self.term={};self.below=[[]]
  for k,w in enumerate(self.atoms):
   s=0
   for c in w:
    self.below[s].append(k)
    if c not in self.trie[s]:self.trie[s][c]=len(self.trie);self.trie.append({});self.below.append([])
    s=self.trie[s][c]
   self.term[s]=k
  # below[s] strictly longer dictionaries, not terminal exactly s.
 def pack(self):return b'TLC1'+put(len(self.rows))+put(len(self.atoms))+b''.join(field(w)for w in self.atoms)+b''.join(row_wire(r)for r in self.rows)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'TLC1';H,p=get(z,4);K,p=get(z,p);A=[];R=[]
  for _ in range(K):w,p=readfield(z,p);A.append(w)
  for _ in range(H):r,p=row_read(z,p,K);R.append(r)
  M=cls(A,R);assert p==len(z)and M.pack()==z;return M
 def state(self,w):
  s=0
  for c in w:
   s=self.trie[s].get(c,-1)
   if s<0:return -1
  return s
 def mass(self,h,w,kind):
  s=self.state(w)
  if s<0:return F(0)
  k=self.term.get(s);z=self.P[h][k]if k is not None else F(0)
  if kind=='stop':return z
  if kind=='prefix':return z+sum((self.P[h][j]for j in self.below[s]),F(0))
  raise ValueError('event')
 def matches(self,w,i,var,meter=None,deadline=float('inf')):
  """Only observed raw suffix matching trie, scorer-only. Each terminal
  returns full factor vector over type; strict censor at tape end once."""
  m=meter if meter is not None else Meter();s=0;N=len(w)
  for t in range(i,N):
   if perf_counter()>=deadline:raise Refused('deadline')
   m.add('typed_trie_steps');s=self.trie[s].get(w[t],-1)
   if s<0:return
   if s in self.term:
    k=self.term[s];m.add('lexical_factor_cells',len(self.rows));F0=Factor.unary(var,tuple(r[k]for r in self.P))
    if F0:yield t+1,'complete',F0,k
  if i<N and self.below[s]:
   K=tuple(self.below[s]);m.add('lexical_factor_cells',len(K)*len(self.rows));F0=Factor.unary(var,tuple(sum((r[k]for k in K),F(0))for r in self.P))
   if F0:yield N,'censor',F0,K
 def fit(self,C,cmp=None,meter=None,deadline=float('inf')):
  """Exact fixed-shape ticket M step from posterior lexical atom
  draws, including strict-censor continuation credits."""
  cmp=cmp if cmp is not None else ExactCompare();R=[]
  for h,t in enumerate(self.rows):
   N=tuple(C.get((h,k),F(0))for k in range(len(self.atoms)));v=ticket_fit(N,sum(t),cmp,False,None,meter,deadline);R.append(v if v is not None and cmp(row_terms(v,N),0,row_terms(t,N),0)>0 else t)
  return LexicalBank(self.atoms,R)
 def split(self,h):return LexicalBank(self.atoms,self.rows+(self.rows[h],))

@dataclass(frozen=True)
class LexicalProvider:
 """Immutable lexical context arm bound to live object type var."""
 bank:LexicalBank
 var:int
 @property
 def scope(self):return (self.var,)
 def matches(self,w,i,D,meter,deadline):
  assert D[self.var]==len(self.bank.rows)
  yield from self.bank.matches(w,i,self.var,meter,deadline)

class WorldProvider:
 """Generic per-world proper nonempty prefix/STOP provider, frozen at
 observed causal launch. Only actual used scope materialized, not
 all object worlds. law(types) returns immutable .mass(w,kind).
 Finite declared domain; slow arbitrary source exact fallback."""
 def __init__(self,scope,law):
  self.scope=tuple(scope);self.law=law
  if len(set(self.scope))!=len(self.scope):raise ValueError('scope')
 def matches(self,w,i,D,meter,deadline):
  N=len(w);A=[]
  for h in product(*(range(D[v])for v in self.scope)):
   if perf_counter()>=deadline:raise Refused('deadline')
   meter.add('provider_worlds');P=self.law(h)
   # Correct STOP/prefix coherence and proper nonempty law is provider
   # contract; check root mass only, not infinite proof.
   assert P.mass(b'','prefix')==1 and P.mass(b'','stop')==0
   A.append((h,P))
  for t in range(i+1,N+1):
   S={};R={};q=w[i:t]
   for h,P in A:
    if perf_counter()>=deadline:raise Refused('deadline')
    meter.add('provider_event_calls',2);x=F(P.mass(q,'stop'));y=F(P.mass(q,'prefix'));assert 0<=x<=y<=1
    if x:S[h]=x
    if y-x:R[h]=y-x
   if S:yield t,'complete',Factor(self.scope,S),None
   if t==N and R:yield t,'censor',Factor(self.scope,R),None
   if not R:return

@dataclass(frozen=True)
class Arm:
 weight:Factor
 provider:object
 tag:object=None # optional fixed stat/source descriptor, not target index

@dataclass(frozen=True)
class Plan:
 """At raw boundary, stop and literal/typed arms sum1 per latent
 assignment. Base byte PMF conditional on literal, raw state updated
 externally once per emitted byte regardless selected branch."""
 stop:Factor
 literal:Factor
 arms:tuple
 base:tuple
 def __post_init__(self):
  if len(self.base)!=256 or min(self.base)<0 or sum(self.base)!=1:raise ValueError('proper literal byte law')
 def validate(self,D,available,meter=None,deadline=float('inf')):
  M=(self.stop,self.literal)+tuple(a.weight for a in self.arms)
  S=set().union(*(set(f.scope)for f in M),*(set(a.provider.scope)for a in self.arms))
  if not S<=set(available):raise ValueError('noncausal/released type reference')
  for f in M:f.check(D)
  U=tuple(sorted(set().union(*(set(f.scope)for f in M))));direct=len(M)*prod(D[v]for v in U)
  local=sum((len(f.scope)+1)*prod(D[v]for v in f.scope)for f in M)
  if direct<=local:
   p={v:i for i,v in enumerate(U)};ix=[tuple(p[v]for v in f.scope)for f in M]
   for x in product(*(range(D[v])for v in U)):
    if perf_counter()>=deadline:raise Refused('deadline')
    if meter:meter.add('plan_validation_cells',len(M))
    if sum((f.val(tuple(x[j]for j in k))for f,k in zip(M,ix)),F(0))!=1:raise ValueError('plan weights not proper')
  else:
   # Unique product of one-hot indicators h_j=x_j!=0 anchored at
   # all-zero assignment. Local tensor finite differences sum to
   # constant iff nonconstant coefficients cancel globally.
   C=defaultdict(F)
   for f in M:
    K=f.scope;A={a:f.val(a)for a in product(*(range(D[v])for v in K))}
    for j,v in enumerate(K):
     for a in A:
      if perf_counter()>=deadline:raise Refused('deadline')
      if meter:meter.add('plan_validation_cells')
      if a[j]:A[a]-=A[a[:j]+(0,)+a[j+1:]]
    for a,x in A.items():
     if meter:meter.add('plan_validation_cells')
     if x:C[tuple(sorted((v,h)for v,h in zip(K,a)if h))]+=x
   if C[()]!=1 or any(k and x for k,x in C.items()):raise ValueError('plan weights not proper')
  return True

class LiteralProvider:
 """Proper one-byte raw background arm. Separate latent ref-specific
 literal fallback avoids huge union scope for summed gate factors."""
 scope=()
 def __init__(self,base):
  self.base=tuple(map(F,base));assert len(self.base)==256 and min(self.base)>=0 and sum(self.base)==1
 def law(self,h):assert not h;return self
 def mass(self,w,kind):
  if kind not in('stop','prefix'):raise ValueError('event')
  if not w:return F(kind=='prefix')
  return self.base[w[0]]if len(w)==1 else F(0)
 def matches(self,w,i,D,meter,deadline):
  if self.base[w[i]]:yield i+1,'complete',Factor.scalar(self.base[w[i]]),None

class GateBank:
 """Portable lowbit typed literal/native categorical gate, optional
 actual observed-context keys (source selector external/paid)."""
 def __init__(self,base,rows):
  self.base=tuple(tuple(t)for t in base);self.H=len(self.base);self.rows={bytes(k):tuple(tuple(t)for t in R)for k,R in rows.items()}
  if self.H<1 or any(len(R)!=self.H or any(len(t)!=2 or min(t)<0 or not any(t)or any(not isinstance(x,int)for x in t)for t in R)for R in(self.base,)+tuple(self.rows.values())):raise ValueError('proper gate tickets')
 def key(self,k):return k if k in self.rows else None
 def prior(self,k):return tuple(norm(t)for t in self.rows.get(k,self.base))
 def pack(self):return b'TCG1'+put(self.H)+b''.join(row_wire(t)for t in self.base)+put(len(self.rows))+b''.join(field(k)+b''.join(row_wire(t)for t in R)for k,R in sorted(self.rows.items()))
 @classmethod
 def read(cls,z):
  assert z[:4]==b'TCG1';H,p=get(z,4)
  def rows(p):
   R=[]
   for _ in range(H):r,p=row_read(z,p,2);R.append(r)
   return tuple(R),p
  B,p=rows(p);n,p=get(z,p);A={}
  for _ in range(n):k,p=readfield(z,p);r,p=rows(p);assert k not in A;A[k]=r
  M=cls(B,A);assert p==len(z)and M.pack()==z;return M
 def fit(self,C,cmp=None,meter=None,deadline=float('inf')):
  cmp=cmp if cmp is not None else ExactCompare()
  def rows(k,R):
   A=[]
   for h,t in enumerate(R):
    N=tuple(C.get((k,h,j),F(0))for j in range(2));q=ticket_fit(N,sum(t),cmp,False,None,meter,deadline);A.append(q if q is not None and cmp(row_terms(q,N),0,row_terms(t,N),0)>0 else t)
   return tuple(A)
  return GateBank(rows(None,self.base),{k:rows(k,R)for k,R in self.rows.items()})
 def split(self,h):return GateBank(self.base+(self.base[h],),{k:R+(R[h],)for k,R in self.rows.items()})

@dataclass(frozen=True)
class GateTag:
 bank:GateBank
 context:bytes|None
 var:int
 action:int

def context_plan(base,stop,offers,lex,gate,context=None):
 """Causal ambiguous identity selection, then latent type-specific
 lexical vs literal gate. offers=(live var,q), q source-visible
 normalized prior (not gold picked ref). Missing identity -> literal.
 Each ref's two local unary weights sum (1-stop)q; no giant type scope.
 Nonempty proper lexical arm, type prior sampled once elsewhere."""
 stop=F(stop);assert 0<=stop<=1 and len(lex.rows)==gate.H
 W=defaultdict(F)
 for v,q in offers:q=F(q);assert q>=0;W[v]+=q
 if not W or not sum(W.values()):return Plan(Factor.scalar(stop),Factor.scalar(1-stop),(),tuple(base))
 assert sum(W.values())==1
 B=LiteralProvider(base);P=gate.prior(context);k=gate.key(context);A=[]
 for v,q in sorted(W.items()):
  if not q:continue
  for j,provider in enumerate((B,LexicalProvider(lex,v))):
   z=Factor.unary(v,tuple((1-stop)*q*r[j]for r in P))
   A.append(Arm(z,provider,GateTag(gate,k,v,j)))
 return Plan(Factor.scalar(stop),Factor.scalar(0),tuple(A),tuple(base))

@dataclass(frozen=True)
class Arc:
 start:int
 end:int
 kind:str
 factor:Factor
 tag:object=None

def build_arcs(w,births,plans,meter=None,deadline=float('inf')):
 """Offline scorer only: plans frozen from observed prefix before
 byte i, never chosen by future matching length. Birth availability
 source-only causal. Full matching all complete and strict-censor
 arcs; no oracle on target boundary. External literal raw reserve."""
 w=bytes(w);N=len(w);M=meter if meter is not None else Meter();births=tuple(births);B={v.id:v for v in births};D={v.id:len(v.prior)for v in births}
 if len(B)!=len(births):raise ValueError('unique lifetime IDs')
 if len(plans)!=N+1:raise ValueError('one causal boundary plan per prefix')
 A=[];start=defaultdict(list);end=defaultdict(list);live=set()
 for v in B.values():start[v.at].append(v.id);end[v.release].append(v.id)
 for i,P in enumerate(plans):
  if perf_counter()>=deadline:raise Refused('deadline')
  live.difference_update(end[i]);live.update(start[i])
  P.validate(D,live,M,deadline)
  if i==N:break
  q=P.literal.scale(P.base[w[i]])
  if q:M.add('arcs');A.append(Arc(i,i+1,'complete',q,('literal',i)))
  for a in P.arms:
   if not a.weight:continue
   for j,k,f,u in a.provider.matches(w,i,D,M,deadline):
    assert i<j<=N and k in('complete','censor')and (k!='censor'or j==N)and set(f.scope)<=set(a.provider.scope)
    f.check(D);q=multiply(a.weight,f,D,M,deadline)
    if q:
     M.add('arcs');tag=('lexical',a.provider.var,u,a.tag,a.provider.bank)if isinstance(a.provider,LexicalProvider)else('arm',a.tag,u)
     A.append(Arc(i,j,k,q,tag))
 return tuple(A),plans[-1].stop,dict(M.count)


def indexed_product(scope,values,meter=None,deadline=float('inf')):
 """Product of sparse proper independent birth priors."""
 if not scope:return {():F(1)}
 R={}
 for h in product(*(tuple(values[v])for v in scope)):
  if perf_counter()>=deadline:raise Refused('deadline')
  if meter:meter.add('prior_product_cells')
  R[h]=prod(values[v][x]for v,x in zip(scope,h))
 return R

@dataclass
class FrontierPlan:
 active:tuple
 sizes:tuple
 first:dict
 end:dict
 unused:tuple
 arcs:tuple
 peak_scope_cells:int
 forward_work_upper:int
 full_world_cells:int

def frontier_plan(N,births,arcs,stop=None,mode='prefix',meter=None,deadline=float('inf')):
 """Effective factor lifetime only first possible launch through last
 compatible endpoint; independent type prior can be deferred. Original
 source availability still enforced at each actual launch. Offline
 planning MAY depend on observed-tape arc support, not source law.
 For STOP mode strict censor arcs never contribute."""
 B={v.id:v for v in births};D={v.id:len(v.prior)for v in births};V={v.id:tuple(i for i,p in enumerate(v.prior)if p)for v in births}
 if len(B)!=len(births)or any(v.at>N for v in births):raise ValueError('lifetime IDs/time')
 E={};S={};A=[]
 if mode not in('prefix','stop'):raise ValueError('score mode')
 for a in arcs:
  if perf_counter()>=deadline:raise Refused('deadline')
  if not 0<=a.start<a.end<=N or a.kind not in('complete','censor')or(a.kind=='censor'and a.end!=N):raise ValueError('acyclic observed arc')
  if a.kind=='censor'and mode=='stop':continue
  a.factor.check(D)
  if not a.factor:continue
  A.append(a)
  for v in a.factor.scope:
   if not B[v].at<=a.start<B[v].release:raise ValueError('not live at launch')
   S[v]=min(S.get(v,a.start),a.start);E[v]=max(E.get(v,a.end),a.end)
 if mode=='stop':
  if stop is None:raise ValueError('STOP factor')
  stop.check(D)
  for v in stop.scope:
   if not B[v].at<=N<B[v].release:raise ValueError('not live at STOP')
   S[v]=min(S.get(v,N),N);E[v]=N+1
 starts=defaultdict(list);ends=defaultdict(list)
 for v in S:starts[S[v]].append(v);ends[E[v]].append(v)
 live=set();L=[];sizes=[]
 for i in range(N+1):
  if perf_counter()>=deadline:raise Refused('deadline')
  live.difference_update(ends[i]);live.update(starts[i]);l=tuple(sorted(live));L.append(l);sizes.append(prod(len(V[v])for v in l))
  if meter:meter.add('frontier_scope_slots',len(l))
 # Factor dependencies extended to endpoint exclusive. A type can
 # disappear at completion without losing its already evaluated arc.
 assert all(set(a.factor.scope)<=set(L[a.start])for a in A)
 return FrontierPlan(tuple(L),tuple(sizes),S,E,tuple(sorted(set(B)-set(S))),tuple(A),max(sizes),sum(sizes[a.start]+sizes[a.end]for a in A),prod(len(x)for x in V.values()))

@dataclass
class Join:
 old:tuple
 new:tuple
 common:tuple
 born:tuple
 src_common:tuple
 src_factor:tuple
 target:tuple # indices into common concatenated with born
 prior:dict

def make_join(a,L,B,prior_cache,meter,deadline):
 X=L[a.start];Y=L[a.end];C=tuple(v for v in X if v in Y);N=tuple(v for v in Y if v not in X)
 px={v:i for i,v in enumerate(X)};p={v:i for i,v in enumerate(C+N)}
 if N not in prior_cache:prior_cache[N]=indexed_product(N,B,meter,deadline)
 return Join(X,Y,C,N,tuple(px[v]for v in C),tuple(px[v]for v in a.factor.scope),tuple(p[v]for v in Y),prior_cache[N])

def project(a,I):return tuple(a[i]for i in I)
def join_key(c,b,J):return project(c+b,J.target)

@dataclass
class Credit:
 Z:F
 birth:dict # per lifetime exact posterior type distribution
 contexts:Counter # prior-row counts, one per birth
 arcs:tuple # expected arc activation mass
 factor_cells:tuple # per arc actual type-scope posterior count table
 lexical:dict # keyed immutable LexicalBank object -> expected atom counts
 gates:dict # keyed GateBank -> expected source ref/type/action counts
 stop_cells:dict

class Chart:
 """Exact observed raw prefix/STOP evidence by boundary lifetime
 frontier. Sparse assignments, shared common projection and independent
 birth tensor; cost per arc <= |L_i|_product+|L_j|_product, no union.
 retain=True keeps tables needed for exact all-use reverse credit."""
 def __init__(self,N,births,arcs,stop=None,mode='prefix',retain=True,meter=None,deadline=float('inf'),max_scope_cells=None,max_forward_work=None):
  self.N=N;self.births=tuple(births);self.B={v.id:v for v in self.births};self.stop=stop;self.mode=mode;self.retain=retain;self.m=meter if meter is not None else Meter();self.deadline=deadline
  P=frontier_plan(N,self.births,arcs,stop,mode,self.m,deadline);self.plan=P;self.L=P.active
  if max_scope_cells is not None and P.peak_scope_cells>max_scope_cells or max_forward_work is not None and P.forward_work_upper>max_forward_work:raise Refused('frontier plan')
  self.V={v.id:{i:F(p)for i,p in enumerate(v.prior)if p}for v in self.births}
  self.prior_cache={};self.joins=[];self.by=[[]for _ in range(N+1)]
  for k,a in enumerate(P.arcs):
   if perf_counter()>=deadline:raise Refused('deadline')
   J=make_join(a,self.L,self.V,self.prior_cache,self.m,deadline);self.joins.append(J);self.by[a.start].append(k)
  self.A=[{}for _ in range(N+1)];self.C={};self.A[0]=indexed_product(self.L[0],self.V,self.m,deadline)
  self.peak_cells=len(self.A[0]);resident=len(self.A[0])
  for i in range(N):
   if perf_counter()>=deadline:raise Refused('deadline')
   X=self.A[i]
   for k in self.by[i]:
    a=P.arcs[k];J=self.joins[k];Y=self.C if a.kind=='censor'else self.A[a.end]
    M=defaultdict(F)
    for x,w in X.items():
     self.m.add('forward_source_cells');v=w*a.factor.val(project(x,J.src_factor))
     if v:M[project(x,J.src_common)]+=v
    old=len(Y)
    for c,w in M.items():
     for b,p in J.prior.items():
      self.m.add('forward_target_cells');z=join_key(c,b,J);Y[z]=Y.get(z,F(0))+w*p
    resident+=len(Y)-old;self.peak_cells=max(self.peak_cells,resident)
   if not retain:resident-=len(X);self.A[i]=None
  self.stop_ix=tuple(self.L[N].index(v)for v in stop.scope)if mode=='stop'else()
  if mode=='prefix':self.Z=sum(self.A[N].values(),F(0))+sum(self.C.values(),F(0))
  else:self.Z=sum((w*stop.val(project(x,self.stop_ix))for x,w in self.A[N].items()),F(0))
  # Properness from actual frozen causal plans, not arbitrary supplied
  # arc collection. When direct caller passes factors, contract.
  assert 0<=self.Z<=1
 def wire_payload(self):
  """Actual sparse table literal bytes, not process peak or runtime
  snapshot. Scope IDs and rational numerator/denominator entries."""
  def table(A,L):
   return put(len(L))+b''.join(put(v)for v in L)+put(len(A))+b''.join(b''.join(put(h)for h in x)+put(w.numerator)+put(w.denominator)for x,w in sorted(A.items()))
  T=tuple((i,A,L)for i,(A,L)in enumerate(zip(self.A,self.L))if A is not None)
  return len(b'FRT1'+put(self.N)+put(len(T))+b''.join(put(i)+table(A,L)for i,A,L in T)+table(self.C,self.L[self.N]))
 def moments(self,deadline=None):
  if not self.retain:raise ValueError('forward tables discarded; no free historical credit')
  if not self.Z:return None
  deadline=self.deadline if deadline is None else deadline;N=self.N;P=self.plan;R=[{}for _ in range(N+1)];B=Counter();Q=[{}for _ in P.arcs];W=[F(0)]*len(P.arcs);S={}
  for x,w in self.A[N].items():
   z=F(1)if self.mode=='prefix'else self.stop.val(project(x,self.stop_ix));R[N][x]=z
   if self.mode=='stop'and w*z:S[project(x,self.stop_ix)]=S.get(project(x,self.stop_ix),F(0))+w*z
  RC={x:F(1)for x in self.C}if self.mode=='prefix'else{}
  for i in range(N-1,-1,-1):
   if perf_counter()>=deadline:raise Refused('deadline')
   X=self.A[i]
   for k in self.by[i]:
    a=P.arcs[k];J=self.joins[k];Y=RC if a.kind=='censor'else R[a.end]
    # Group forward common coordinates once; later use exact same
    # M(c) for new prior label credit. No |L_i union L_j| loop.
    M=defaultdict(F)
    for x,w in X.items():
     self.m.add('reverse_source_cells');v=w*a.factor.val(project(x,J.src_factor))
     if v:M[project(x,J.src_common)]+=v
    T={}
    for c,q in M.items():
     z=F(0)
     for b,p in J.prior.items():
      self.m.add('reverse_target_cells');g=p*Y.get(join_key(c,b,J),F(0));z+=g
      if g:
       for v,h in zip(J.born,b):B[v,h]+=q*g
     T[c]=z
    V=defaultdict(F);mass=F(0)
    for x,w in X.items():
     self.m.add('reverse_source_cells');h=project(x,J.src_factor);g=a.factor.val(h)*T.get(project(x,J.src_common),F(0))
     if g:R[i][x]=R[i].get(x,F(0))+g;v=w*g;V[h]+=v;mass+=v
    Q[k]=dict(V);W[k]=mass
  # Root priors whose first possible use is at0.
  for a,w in self.A[0].items():
   z=w*R[0].get(a,F(0))
   for v,h in zip(self.L[0],a):B[v,h]+=z
  assert sum((w*R[0].get(a,F(0))for a,w in self.A[0].items()),F(0))==self.Z
  # Each path introduces a type once OR skips its entire effective
  # lifetime. Missing introduction posterior mass stays prior; no
  # quadratic scan over births skipped by each arc.
  V={};C=Counter()
  for v in self.births:
   n=sum((B[v.id,h]for h in range(len(v.prior))),F(0));missing=self.Z-n;assert missing>=0
   row=tuple((B[v.id,h]+missing*F(p))/self.Z for h,p in enumerate(v.prior));assert sum(row)==1;V[v.id]=row
   for h,p in enumerate(row):C[v.key,h]+=p
  Lex={};Gate={}
  for k,a in enumerate(P.arcs):
   if not a.tag:continue
   g=a.tag[3]if a.tag[0]=='lexical'else a.tag[1]if a.tag[0]=='arm'else None
   if isinstance(g,GateTag):
    ix=a.factor.scope.index(g.var);G=Gate.setdefault(g.bank,Counter())
    for h,w in Q[k].items():G[g.context,h[ix],g.action]+=w/self.Z
   if a.tag[0]!='lexical':continue
   _,v,u,key,bank=a.tag;ix=a.factor.scope.index(v);Z=Lex.setdefault(bank,Counter())
   for h,w in Q[k].items():
    x=h[ix];w/=self.Z
    if a.kind=='complete':Z[x,u]+=w
    else:
     n=sum((bank.P[x][j]for j in u),F(0));assert n>0
     for j in u:Z[x,j]+=w*bank.P[x][j]/n

  return Credit(self.Z,V,C,tuple(x/self.Z for x in W),tuple({h:x/self.Z for h,x in v.items()}for v in Q),Lex,Gate,{h:x/self.Z for h,x in S.items()})


def lexical_terms(bank,C):
 return tuple((bank.P[h][k],n)for (h,k),n in C.items()if n)

def split_type_prior(bank,h,allocations):
 """Same-law latent type birth if every lexical/semantic provider
 duplicates the old type behavior and all causal references reindex.
 Actual per-row integer ticket allocations, entropy/prior drawn once."""
 def row(k,t):
  a=allocations.get(k,0);assert isinstance(a,int)and 0<=a<=t[h]
  R=list(t);R[h]-=a;R.append(a);return tuple(R)
 return TypeBank(row(None,bank.base),{k:row(k,r)for k,r in bank.rows.items()})

def fit_banks(prior,lexical,credits,cmp=None,meter=None,deadline=float('inf')):
 """Fixed installed priors and lexical dictionaries. All-use exact
 expected complete counts from actual raw posterior, not gold labels.
 Other gate/parser/semantic provider factors held fixed.
 Returns candidate, caller raw replay/actual full CP decides."""
 cmp=cmp if cmp is not None else ExactCompare();B=Counter();L={k:Counter()for k in lexical}
 for c in credits:
  B.update(c.contexts)
  for k,V in c.lexical.items():L[k].update(V)
 P=prior.fit(B,cmp,meter,deadline);R={k:k.fit(L[k],cmp,meter,deadline)for k in lexical}
 old=prior_terms(prior,B)+tuple(x for k in lexical for x in lexical_terms(k,L[k]));new=prior_terms(P,B)+tuple(x for k in lexical for x in lexical_terms(R[k],L[k]))
 fee=len(P.pack())+sum(len(x.pack())for x in R.values());oldfee=len(prior.pack())+sum(len(k.pack())for k in lexical)
 assert cmp(new,fee,old,oldfee)>=0
 return P,R


