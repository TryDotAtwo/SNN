"""Actual observable-event Boolean atom quotient. Stronger than
coordinate projection: refine only encountered *indicator* predicates,
not all possible complete coordinate assignments. Signed exact region
algebra and CRP/count switching preserve all past distinctions."""
from shared_dp_core import *
from time import perf_counter

ONE=(((),1),)
EMPTY=()
def hard(S):return ((S,1),)
def region(D):return tuple(sorted((s,c)for s,c in D.items()if c))
class Regions:
 def __init__(self,H,term_cap=None):
  self.H=H;self.term_cap=term_cap;self.log=Counter();self._mass={};self._count={}
 def check(self,R):
  if self.term_cap is not None and len(R)>self.term_cap:raise Refuse("region terms")
  self.log["peak_region_terms"]=max(self.log["peak_region_terms"],len(R));return R
 def minus(self,A,B):
  D=Counter(dict(A))
  for S,c in B:D[S]-=c
  return self.check(region(D))
 def mul(self,A,B):
  D=Counter()
  for S,c in A:
   for T,d in B:
    self.log["region_term_pairs"]+=1;U=join(S,T)
    if U is not None:D[U]+=c*d
  return self.check(region(D))
 def mass(self,R):
  if R not in self._mass:
   z=sum((c*self.H.mass(S)for S,c in R),Z);self.log["region_mass_terms"]+=len(R)
   if not 0<=z<=1:raise AssertionError("indicator region")
   self._mass[R]=z
  return self._mass[R]
 def count(self,R):
  if R not in self._count:
   z=sum(c*self.H.count(S)for S,c in R);self.log["region_count_terms"]+=len(R)
   if z<0:raise AssertionError("indicator region")
   self._count[R]=z
  return self._count[R]

@dataclass(frozen=True)
class Cell:
 R:tuple
 bits:int
 p:F

class Partition:
 def __init__(self,A,events=(),cells=None):
  self.A=A;self.events=tuple(events);self.cells=(Cell(ONE,0,O),)if cells is None else tuple(cells);self.ids={S:i for i,S in enumerate(events)}
  if sum((c.p for c in self.cells),Z)!=1:raise ValueError("partition")
 def extend(self,events,class_cap=None,terms_cap=None):
  C=[(c,j)for j,c in enumerate(self.cells)];E=list(self.events);L=Counter()
  for S in events:
   if S in E or S==():continue
   # Exact support zero/full mass retains original region rather than
   # redundant algebraic representation.
   m=len(E);E.append(S);D=[]
   for c,j in C:
    R=self.A.mul(c.R,hard(S));p=self.A.mass(R);L["splits_tested"]+=1
    if p==0:D.append((c,j))
    elif p==c.p:D.append((Cell(c.R,c.bits|(1<<m),c.p),j))
    elif 0<p<c.p:
     T=self.A.minus(c.R,R);D.append((Cell(T,c.bits,c.p-p),j));D.append((Cell(R,c.bits|(1<<m),p),j))
    else:raise AssertionError("nonnegative subset")
    if class_cap is not None and len(D)>class_cap:raise Refuse("event class cap")
   if terms_cap is not None and sum(len(c.R)for c,j in D)>terms_cap:raise Refuse("partition term cap")
   C=D
  G=[[]for _ in self.cells]
  for i,(c,j)in enumerate(C):G[j].append(i)
  L["classes"]=len(C);L["terms"]=sum(len(c.R)for c,j in C);L["events"]=len(E)
  return Partition(self.A,E,tuple(c for c,j in C)),tuple(tuple(x)for x in G),dict(L)
class EventCounts:
 def __init__(self,P,alpha):
  self.P=P;self.H=P.A;self.a=F(alpha);self.classes=tuple(c.R for c in P.cells);self.mass=tuple(self.a*c.p for c in P.cells);self.zero=(0,)*len(P.cells);self.log=Counter()
  self.hits={S:tuple(j for j,c in enumerate(P.cells)if c.bits>>i&1)for S,i in P.ids.items()}
  self.log["membership_entries"]=sum(map(len,self.hits.values()))
 def step(self,state,C):
  if not C:return ((state,O),)
  den=self.a+sum(state);R=[]
  for j in self.hits[C]:
   q=list(state);q[j]+=1;R.append((tuple(q),(self.mass[j]+state[j])/den));self.log["count_terms"]+=1
  return tuple(R)
class EventCluster(Cluster):
 def __init__(self,A,alpha):super().__init__(A,alpha)
 def step(self,state,C):
  if not C:return ((state,O),)
  H=self.H;C=hard(C)
  if not H.mass(C):return ()
  key=state,C
  if key in self.cache:self.log["cache_hits"]+=1;return self.cache[key]
  den=self.a+self.n(state);R=defaultdict(F)
  def insert(c,k,u,s):
   M=list(state)
   if k is not None:
    S,n,m=M.pop(k)
    if m>1:M.append((S,n,m-1))
   M.append((u,s,1));add(R,self.canonical(M),c)
  insert(self.a*H.mass(C)/den,None,C,1);self.log["new_terms"]+=1
  for j,(S,n,m)in enumerate(state):
   U=H.mul(S,C);p=H.mass(U);self.log["join_tests"]+=1
   if p:
    if p==H.mass(S):U=S # same prior-support region
    insert(F(n*m,1)*p/(den*H.mass(S)),j,U,n+1);self.log["join_terms"]+=1
  F0=tuple(R.items());self.cache[key]=F0;return F0

def split_counts(old,prior,P,G,state_cap=None):
 new=EventCounts(P,old.a);total=sum(prod(comb(n+len(R)-1,len(R)-1)for n,R in zip(C,G))for C in prior)
 if state_cap is not None and total>state_cap:raise Refuse("event refinement expansion cap")
 R=defaultdict(F);D={}
 for C,w in prior.items():
  A=[(new.zero,w)]
  for n,ix in zip(C,G):
   if not n:continue
   k=n,tuple(new.mass[j]for j in ix)
   if k not in D:D[k]=tuple(dm(*k))
   T=[]
   for row,p in A:
    for q,v in D[k]:
     x=list(row)
     for j,z in zip(ix,q):x[j]=z
     T.append((tuple(x),p*v))
   A=T
  for row,p in A:add(R,row,p)
 assert sum(R.values(),Z)==sum(prior.values(),Z)
 return new,dict(R),dict(expansion_records=total,states=len(R),dm_laws=len(D))
def event_to_clusters(old,prior,state_cap=None):
 work=count_cluster_plan(old,prior,state_cap)
 if work is None:raise Refuse("conditional partition expansion cap")
 B=EventCluster(old.H,old.a);R=defaultdict(F);D={}
 for C,w in prior.items():
  A=[((),w)]
  for S,n,a in zip(old.classes,C,old.mass):
   if not n:continue
   k=n,a
   if old.H.count(S)==1:Q=((((n,1),),O),)
   else:
    if k not in D:D[k]=tuple(ewens(n,a))
    Q=D[k]
   A=[(s+tuple((S,z,m)for z,m in v),p*r)for s,p in A for v,r in Q]
  for s,p in A:add(R,B.canonical(s),p)
 assert sum(R.values(),Z)==sum(prior.values(),Z)
 return B,dict(R),dict(expansion_records=work,states=len(R),conditional_partition_laws=len(D))
def clusters_to_events(old,prior,P,state_cap=None):
 # Each historical cluster region must be measurable in P: retain all
 # actual distinctions, including complements. Refuse lost history.
 new=EventCounts(P,old.a);H=old.H;M={}
 for state in prior:
  for S,n,m in state:
   if S not in M:
    D=[]
    for j,C in enumerate(new.classes):
     U=H.mul(S,C);p=H.mass(U)
     if p:
      if p!=H.mass(C):raise Refuse("partition drops cluster distinction")
      D.append((j,p/H.mass(S)))
    M[S]=tuple(D)
    assert sum((p for j,p in D),Z)==1
 total=sum(prod(comb(m+len(M[S])-1,len(M[S])-1)for S,n,m in state)for state in prior)
 if state_cap is not None and total>state_cap:raise Refuse("cluster projection expansion cap")
 R=defaultdict(F)
 for state,w in prior.items():
  A=[(new.zero,w)]
  for S,n,m in state:
   Q=M[S];D=[]
   for C in comps(m,len(Q)):
    p=F(multinomial(m,C),1)*prod((q**c for (i,q),c in zip(Q,C)),start=O);D.append((C,p))
   T=defaultdict(F)
   for row,p in A:
    for C,q in D:
     r=list(row)
     for (i,v),z in zip(Q,C):r[i]+=n*z
     add(T,tuple(r),p*q)
   A=list(T.items())
  for row,p in A:add(R,row,p)
 assert sum(R.values(),Z)==sum(prior.values(),Z)
 return new,dict(R),dict(expansion_records=total,states=len(R),signature_classes=sum(map(len,M.values())))
def independence_lower(H,events,limit=None):
   # Any disjoint nontrivial coordinate events under an actual product
   # prior have all 2^r membership signatures with positive mass. A
   # greedy witness is a safe lower bound, not the maximum packing.
   if not isinstance(H,ProductBase):return 1,()
   S=set();W=[]
   for C in sorted(events,key=lambda c:(len(c),c)):
    J={i for i,v in C if len(H.rows[i])>1}
    if J and not S&J and 0<H.mass(C)<1:
     S.update(J);W.append(C)
     if limit is not None and (1<<len(W))>limit:break
   return 1<<len(W),tuple(W)

class EventAdaptive:
 """Ordinary exact consumer: least observable partition, fallback to
 CRP clusters when class/term/expansion/pending bounds refuse. Avoid
 building both representations unconditionally. Preserve current
 clusters unless explicit request or failed forward requests conversion."""
 def __init__(self,H,alpha,class_cap=None,term_cap=None,state_cap=None):
  self.H=Regions(H,term_cap);self.a=F(alpha);self.class_cap=class_cap;self.term_cap=term_cap;self.state_cap=state_cap;self.B=EventCounts(Partition(self.H),self.a);self.W={self.B.zero:O};self.events=();self.log=[]
 def update(self,X,*,force=None):
  old=self.B;W=self.W;E=tuple(sorted(set(self.events)|{S for R in X.rows for v,c,S in R if c and S}));new=tuple(S for S in E if S not in self.events)
  pref=force or ("counts"if isinstance(old,EventCounts)else"clusters");options=(pref,)+(tuple(s for s in ("counts","clusters")if s!=pref)if force is None else ())
  caps=tuple(c for c in (self.class_cap,self.term_cap)if c is not None);lim=min(caps)if caps else None
  lower,W0=independence_lower(self.H.H,E,lim)if lim is not None and pref=="counts"else(1,())
  if force is None and pref=="counts" and lim is not None and lower>lim:options=("clusters",)
  meta={"preferred":pref,"tries":[],"independence_cell_lower":lower,"independence_witness":len(W0)}
  if force=="counts" and lim is not None and lower>lim:self.log.append(meta);raise Refuse("certified event partition cap")
  for k in options:
   t=perf_counter();L={}
   try:
    if k=="counts":
     if isinstance(old,EventCounts)and not new:B,Z0,C=old,W,{}
     else:
      P0=old.P if isinstance(old,EventCounts)else Partition(self.H)
      P,G,L0=P0.extend(E,self.class_cap,self.term_cap);L.update(L0)
      if isinstance(old,EventCounts):B,Z0,C=split_counts(old,W,P,G,self.state_cap)
      else:B,Z0,C=clusters_to_events(old,W,P,self.state_cap)
    else:
     if isinstance(old,EventCounts):B,Z0,C=event_to_clusters(old,W,self.state_cap)
     else:B,Z0,C=old,W,{}
    Q,iv,M=forward(X,Z0,B,self.state_cap);assert iv[0]==iv[1]
   except Refuse as e:
    meta["tries"].append(dict(backend=k,refused=str(e),seconds=perf_counter()-t,preparation=L));continue
   self.B=B;self.W=Q;self.events=E;meta["tries"].append(dict(backend=k,seconds=perf_counter()-t,preparation=L,conversion=C,forward=M,states=len(Q),backend_log=dict(B.log)));self.log.append(meta);return iv[0]
  self.log.append(meta);raise Refuse("no exact observable backend")
