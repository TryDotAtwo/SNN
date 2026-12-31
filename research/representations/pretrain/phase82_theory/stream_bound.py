"""Positive anytime likelihood certificates for arbitrary copyful
streaming register programs. No rational-marginal assumption.
Observer-specific dead-state trim and finite minimal demand antichains.
"""
from stream_reg import *
from heapq import heappush,heappop

def producer_alphabet(G):
 A=set(c for w in G.P.initial for c in w)
 for q,b in G.steps:
  for e in b.rw.regs:
   for t in e:
    if t>=0:A.add(b.byte if t==IN else t)
 for X in G.exits:
  for x in X:A.update(c for c in x.e if c>=0)
 return tuple(sorted(A))

class Trim:
 """Exact positive event-law trim over a certified producer alphabet.
 May retain sub-probability initial mass (removed starts unable to
 participate in any positive accepting output). Marks not retained."""
 def __init__(self,O,A,meter):
  self.me=meter;self.alphabet=tuple(A);self.source_size=O.K
  S=[set()for _ in range(O.K)];T=[set()for _ in range(O.K)];E={}
  for c in self.alphabet:
   U=O.sparse(c);E[c]=U
   for i,row in enumerate(U):
    for j,w in row:
     meter.charge("trim_edge_visits")
     if w:S[i].add(j);T[j].add(i)
  R=reachable((i for i,v in enumerate(O.a)if v),S);F0=reachable((i for i,v in enumerate(O.v)if v),T)
  L=tuple(sorted(R&F0));ix={j:i for i,j in enumerate(L)}
  self.live=L;self.K=len(L);self.a=tuple(O.a[j]for j in L);self.v=tuple(O.v[j]for j in L)
  self.mass=sum(self.a);self.vmax=max(self.v,default=ZERO)
  C={};self.E={};self.norm={}
  for c,U in E.items():
   V=tuple(tuple((ix[j],w)for j,w in U[i]if j in ix and w)for i in L)
   if V not in C:
    meter.charge("trim_sparse_rows",len(V));meter.charge("trim_sparse_edges",sum(map(len,V)));C[V]=V
   self.E[c]=C[V];self.norm[c]=max((sum(w for j,w in row)for row in V),default=ZERO)
  self._I=None;self._M={}
 def sparse(self,c):return self.E[c]
 @property
 def I(self):
  if self._I is None:self.me.charge("trim_dense_cells",self.K**2);self._I=ident(self.K)
  return self._I
 def M(self,c):
  T=self.E[c]
  if T not in self._M:
   self.me.charge("trim_dense_cells",self.K**2);A=[]
   for row in T:
    v=[ZERO]*self.K
    for j,w in row:v[j]=w
    A.append(tuple(v))
   self._M[T]=tuple(A)
  return self._M[T]
 def word(self,w,me=None):
  M=self.I
  for c in w:M=matmul(M,self.M(c),me)
  return M
 def score(self,M):
  return sum(a*w*self.v[j]for i,a in enumerate(self.a)if a for j,w in enumerate(M[i])if w)

def norm_matrix(M):return max((sum(row)for row in M),default=ZERO)

def dominates(a,b):
 return all(x<=y for x,y in zip(a,b))

class Demand:
 """Exact completed minimal vector sets for every reachable product
 controller. Keep register use multiplicities and literal norm class
 counts; norm-one literal classes can be forgotten. Partial sets
 are NEVER exposed as a valid upper bound.
 """
 def __init__(self,G,O):
  self.G=G;self.O=O;me=G.me;self.R=R=G.P.R
  V=tuple(sorted(set(v for v in O.norm.values()if v<1)))
  self.literal=V;ix={v:i for i,v in enumerate(V)};self.group={c:ix.get(v)for c,v in O.norm.items()}
  self.N=n=R+len(V);self.A=[set()for _ in G.S];Q=deque()
  me.charge("demand_min_coordinates",len(G.S)*n)
  cap=me.limits.get("demand_vector_integer_bits")
  def visit(e,c):
   v=[0]*n
   for t in e:
    me.charge("demand_expression_symbols")
    if t<0:v[-t-1]+=1
    else:
     j=self.group[c if t==IN else t]
     if j is not None:v[R+j]+=1
   return tuple(v)
  def add(q,v):
   if cap is not None and any(x.bit_length()>cap for x in v):raise Refused("demand_vector_integer_bits")
   A=self.A[q];drop=[]
   for a in A:
    me.charge("demand_min_comparisons",2*n)
    if dominates(a,v):return
    if dominates(v,a):drop.append(a)
   me.charge("demand_min_births");me.charge("demand_min_slots",n)
   for a in drop:A.remove(a)
   A.add(v);Q.append((q,v))
  for q,X in enumerate(G.exits):
   for x in X:add(q,visit(x.e,None))
  # Per actual transition, precompute reverse affine columns once.
  H=[]
  for q,b in G.steps:
   me.charge("demand_rewrite_vectors",R);H.append(tuple(visit(e,b.byte)for e in b.rw.regs))
  while Q:
   q,v=Q.popleft()
   if v not in self.A[q]:continue # removed dominated origin
   for k,p,b in G.rev[q]:
    z=[0]*R+list(v[R:]);me.charge("demand_min_transfer")
    for j,m in enumerate(v[:R]):
     if m:
      for i,x in enumerate(H[k][j]):
       if x:
        me.charge("demand_min_products")
        # Conservative optional bound before forming integer product.
        if cap is not None and m.bit_length()+x.bit_length()>cap+1:raise Refused("demand_vector_integer_bits")
        z[i]+=m*x
    add(p,tuple(z))
  if any(not A for A in self.A):raise AssertionError("every proper controller can exit")
  self.A=tuple(tuple(sorted(A))for A in self.A)
 @staticmethod
 def grid_bits(scale):
  v=exact(scale)
  if not 0<v<=1:raise ValueError("precision scale")
  # ceil(log2(1/v)) by exact bit lengths and correction.
  k=max(0,v.denominator.bit_length()-v.numerator.bit_length())
  if (v.numerator<<k)<v.denominator:k+=1
  while k and (v.numerator<<(k-1))>=v.denominator:k-=1
  return k
 def upper(self,q,norms,bits,meter=None):
  O=self.O;me=self.G.me if meter is None else meter
  if len(norms)!=self.R or not uint(bits):raise ValueError("norm bound")
  if any(not 0<=v<=1 for v in norms):raise ValueError("substochastic register norm")
  D=1<<bits
  vals=tuple(norms)+self.literal
  U=[ceildiv(v.numerator*D,v.denominator)if isinstance(v,F)else int(v)*D for v in vals]
  def mul(a,b):
   me.charge("bound_grid_products");return ceildiv(a*b,D)
  def power(a,k):
   if k==0:return D
   if a in (0,D):return a
   z=D
   while k:
    if k&1:z=mul(z,a)
    k>>=1
    if k:a=mul(a,a)
   return z
  z=0
  for v in self.A[q]:
   me.charge("bound_profile_queries");x=D
   for a,k in zip(U,v):
    if k:x=mul(x,power(a,k))
    if not x:break
   z=max(z,x)
   if z==D:break
  return O.mass*O.vmax*F(z,D)

def ceildiv(a,b):return (a+b-1)//b

class Bound:
 """Optional observed-law-dependent oracle. Failed antichain prep
 must revert to globally known proper score bound, never partial minima."""
 def __init__(self,G,O,bits,mode="auto",cache_limit=0):
  if mode not in ("auto","survival","norm")or not uint(bits)or not uint(cache_limit):raise ValueError("bound policy")
  self.G=G;self.O=O;self.bits=bits;self.me=G.me;self.cache_limit=cache_limit;self.cache={};self.oracle=None;self.reason=None
  if mode!="survival":
   try:self.oracle=Demand(G,O)
   except Refused as e:
    self.reason=str(e)
    # Explicit norm-only route also safely falls back, reported.
  self.constant=O.mass*O.vmax
 def upper(self,q,A):
  if self.oracle is None:return self.constant
  R=tuple(norm_matrix(M)for M in A)
  return self.norm_upper(q,R)
 def norm_upper(self,q,R):
  if self.oracle is None:return self.constant
  k=q,tuple(R)
  if k in self.cache:self.me.charge("bound_cache_hits");return self.cache[k]
  z=self.oracle.upper(q,R,self.bits)
  if self.cache_limit and len(self.cache)<self.cache_limit:
   self.me.charge("bound_cache_records");self.cache[k]=z
  return z
 def child_upper(self,q,b,A):
  if self.oracle is None:return self.constant
  D=1<<self.bits;R=tuple(norm_matrix(M)for M in A);N=self.O.norm
  def tick(v):return ceildiv(F(v).numerator*D,F(v).denominator)
  V=[]
  for e in b.rw.regs:
   z=D
   for t in e:
    v=R[-t-1]if t<0 else N[b.byte if t==IN else t]
    self.me.charge("bound_rewrite_products");z=ceildiv(z*tick(v),D)
    if not z:break
   V.append(F(z,D))
  return self.norm_upper(q,tuple(V))
 def work(self,q):
  # Named structural worst number of scalar matrix products plus
  # one visit per actual option. No empirical wall/bit claim.
  K=self.O.K**3
  return 1+sum(1+K*sum(max(0,len(e)-1)for e in b.rw.regs)for k,b in self.G.edges[q])+sum(1+K*max(0,len(x.e)-1)for x in self.G.exits[q])

def expr_matrix(e,c,A,O,me):
 """Consumer-native direct alias/literal/empty cases; concatenate
 only remaining genuine matrix factors (never multiply identity first)."""
 if not e:return O.I
 def value(t):return A[-t-1]if t<0 else O.M(c if t==IN else t)
 V=value(e[0])
 for t in e[1:]:V=matmul(V,value(t),me)
 return V

@dataclass(frozen=True)
class Deferred:
 """Frozen actual parent matrices plus one still-unmaterialized
 simultaneous rewrite. Its observer norm upper is computed eagerly."""
 A:tuple
 regs:tuple
 byte:int
 def materialize(self,O,me):
  return tuple(expr_matrix(e,self.byte,self.A,O,me)for e in self.regs)

def refine(W,P,O,abs_tol=None,rel_tol=None,threshold=None,meter=None,
           mode="auto",grid_bits=None,max_grid_bits=None,cache_limit=0,
           priority="work",max_expansions=None,defer=True,_prepared=None):
 """Certified scalar complete/prefix event probability interval. Exact
 comparison to threshold uses strict lower>threshold, upper<=threshold.
 Actual positive frontier mass; no approximate renormalization.
 Must supply a tolerance, threshold or explicit finite expansion cap.
 """
 me=Meter()if meter is None else meter
 at=None if abs_tol is None else exact(abs_tol);rt=None if rel_tol is None else exact(rel_tol);th=None if threshold is None else exact(threshold)
 if at is not None and not 0<at<=1 or rt is not None and not 0<rt<=1 or th is not None and not 0<=th<=1:raise ValueError("decision tolerance")
 if at is None and rt is None and th is None and max_expansions is None:raise ValueError("no decision/resource stopping rule")
 if max_expansions is not None and not uint(max_expansions)or priority not in ("work","mass")or not isinstance(defer,bool):raise ValueError("frontier policy")
 if at is None and max_expansions is None and me.limits.get("frontier_expansions")is None:raise ValueError("relative/threshold decision requires finite expansion cap or absolute tolerance")
 if grid_bits is None:
  scale=min((x for x in (at,rt,th)if x is not None and x>0),default=ONE)
  grid_bits=Demand.grid_bits(scale)
 if not uint(grid_bits)or max_grid_bits is not None and not uint(max_grid_bits):raise ValueError("grid precision")
 if max_grid_bits is not None:grid_bits=min(grid_bits,max_grid_bits)
 try:
  if _prepared is None:
   G=Product(W,P,me);T=Trim(O,producer_alphabet(G),me)
  else:
   G,T=_prepared
   if G.W.cp!=W.cp or G.P.cp!=P.cp or G.me is not me or T.me is not me:raise ValueError("prepared refinement contract")
 except Refused as e:return {"status":"unresolved","reason":str(e),"lower":ZERO,"upper":ONE,"counts":dict(me.count)}
 if not T.mass or not T.vmax:return {"status":"exact","lower":ZERO,"upper":ZERO,"expanded":0,"trimmed_states":T.K,"counts":dict(me.count)}
 B=Bound(G,T,grid_bits,mode,cache_limit);L=ZERO;F0={};H=[];active={};serial=0;prunes=0;peak=0;expand=0;materialized=0;deferred=0
 pins={};pin_cells=0;pin_peak=0
 def bundle(k):
  V=k[2];return V.A if isinstance(V,Deferred)else V
 def pin(k):
  nonlocal pin_cells,pin_peak
  A=bundle(k);i=id(A)
  if i in pins:
   w,n,c=pins[i];pins[i]=(w,n+1,c)
  else:
   c=sum(len(row)for M in A for row in M);pins[i]=(A,1,c);pin_cells+=c;pin_peak=max(pin_peak,pin_cells)
 def unpin(k):
  nonlocal pin_cells
  A=bundle(k);i=id(A);w,n,c=pins[i]
  if n==1:del pins[i];pin_cells-=c
  else:pins[i]=(w,n-1,c)
 def push(k,m,u):
  nonlocal serial,peak
  if k in F0:
   p,v,i,original=F0[k];m+=p
   if v!=u:raise AssertionError("same frontier bound")
   del active[i];k=original
  else:pin(k)
  serial+=1;F0[k]=(m,u,serial,k);active[serial]=k
  q=k[1];A=k[2];cost=(1+T.K**3*sum(max(0,len(e)-1)for e in A.regs)if isinstance(A,Deferred)else B.work(q))if priority=="work"else 1
  # Stale heap records retain serial only, not pinned matrix objects.
  heappush(H,(-m*u/cost,serial));peak=max(peak,len(F0))
 def remove(k):
  p,u,i,original=F0.pop(k);del active[i];unpin(original)
 try:
  I=tuple(T.word(w,me)for w in P.initial)
  for q,p in G.init.items():
   v=B.upper(q,I)
   if v:me.charge("frontier_births");push((0,q,I),p,v)
   else:prunes+=1
 except Refused as e:return {"status":"unresolved","reason":str(e),"lower":ZERO,"upper":B.constant,"counts":dict(me.count)}
 U=sum(m*u for m,u,s,k in F0.values())
 # Maintain actual unrounded bound sum separately; global upper is
 # monotone via intersection with previous certified global bound.
 frontier_u=U
 def result(status,reason=None):
  z={"status":status,"lower":L,"upper":U,"expanded":expand,"materialized":materialized,"deferred_births":deferred,"live_frontier":len(F0),"peak_frontier":peak,"peak_pinned_matrix_cells":pin_peak,"zero_prunes":prunes,"grid_bits":grid_bits,"trimmed_states":T.K,"original_observer_states":T.source_size,"bound_route":"pareto"if B.oracle is not None else "survival","bound_refusal":B.reason,"counts":dict(me.count)}
  if reason is not None:z["reason"]=reason
  if th is not None:z["decision"]="above"if L>th else "not_above"if U<=th else "undecided"
  return z
 while True:
  if L>U:raise AssertionError("inconsistent upper")
  if L==U:return result("exact")
  if th is not None and (L>th or U<=th):return result("decision")
  if at is not None and U-L<=at or rt is not None and L>0 and U<=L*(1+rt):return result("tolerance")
  if max_expansions is not None and expand>=max_expansions:return result("partial","expansion cap")
  if not F0:raise AssertionError("zero frontier must be exact")
  while H:
   p,s=heappop(H)
   if s in active:k=active[s];break
  else:raise AssertionError("frontier heap")
  d,q,A=k;m,u,serial0,original=F0[k]
  if isinstance(A,Deferred):
   try:
    me.charge("frontier_materializations")
    V=A.materialize(T,me);v=B.upper(q,V)
    if v>u:raise AssertionError("directed norm rewrite monotonicity")
    if v:me.charge("frontier_births")
   except Refused as e:return result("partial",str(e))
   remove(k);frontier_u-=m*u;materialized+=1
   if v:push((d,q,V),m,v);frontier_u+=m*v
   else:prunes+=1
   U=min(U,L+frontier_u)
   continue
  C={};z=ZERO;nb=0
  try:
   me.charge("frontier_expansions")
   for x in G.exits[q]:
    me.charge("frontier_exit_visits");z+=m*x.weight*T.score(expr_matrix(x.e,None,A,T,me))
   for k0,b in G.edges[q]:
    me.charge("frontier_edge_visits")
    V=Deferred(A,b.rw.regs,b.byte if any(IN in e for e in b.rw.regs)else -1)if defer and any(len(e)>1 for e in b.rw.regs) else tuple(expr_matrix(e,b.byte,A,T,me)for e in b.rw.regs)
    k1=d+1,b.dst,V
    if k1 not in C:
     v=B.child_upper(b.dst,b,A)if isinstance(V,Deferred)else B.upper(b.dst,V)
     C[k1]=(m*b.weight,v)
    else:
     a,v=C[k1];C[k1]=(a+m*b.weight,v)
   for k1,(a,v)in C.items():
    if v:
     me.charge("frontier_births")
     if isinstance(k1[2],Deferred):nb+=1
   # All computation and declared admission complete. Commit atomically.
  except Refused as e:
   return result("partial",str(e))
  remove(k);L+=z;frontier_u-=m*u;deferred+=nb
  for k1,(a,v)in C.items():
   if not v:prunes+=1;continue
   push(k1,a,v);frontier_u+=a*v
  U=min(U,L+frontier_u);expand+=1

def check_paid(new,old,new_bytes,old_bytes,multiplicities=None):
 """Whole independent-invocation likelihood × actual checkpoint
 length order. Bounds are genuine intervals for the same observable
 events, not separately renormalized truncations. Strict code-paid
 candidate comparison; no point NLL claim. Exact reference products."""
 A=tuple(new);B=tuple(old)
 if len(A)!=len(B)or not uint(new_bytes)or not uint(old_bytes):raise ValueError("paid comparison")
 N=(1,)*len(A)if multiplicities is None else tuple(multiplicities)
 if len(N)!=len(A)or any(not uint(n)for n in N):raise ValueError("multiplicity")
 def muls(V):
  l=u0=ONE
  for (a,b),n in zip(V,N):
   a,b=exact(a),exact(b)
   if not 0<=a<=b<=1:raise ValueError("probability interval")
   l*=a**n;u0*=b**n
  return l,u0
 l,u0=muls(A);p,q=muls(B);d=8*(new_bytes-old_bytes)
 fee=F(1<<d)if d>=0 else F(1,1<<(-d))
 if q==0:raise ValueError("positive baseline likelihood required")
 if l>q*fee:return {"status":"improvement","candidate":(l,u0),"baseline":(p,q),"fee_bits":d}
 if p>0 and u0<=p*fee:return {"status":"no_strict_improvement","candidate":(l,u0),"baseline":(p,q),"fee_bits":d}
 return {"status":"unresolved","candidate":(l,u0),"baseline":(p,q),"fee_bits":d}

class TiltLayout:
 """Exact actual consumer mark tilt (one chosen local mark per true
 step/final action). The certified live observer support is unchanged
 for any positive z. Source/program law remains the same."""
 def __init__(self,G,O,T,keys=None,kind="steps"):
  if not isinstance(O,Pullback)or kind not in ("steps","final","all"):raise ValueError("actual one-local-mark Pullback consumer required")
  self.G=G;self.O=O;self.T=T;self.me=G.me
  K=None if keys is None else set(keys)
  def selected(k):
   return (k in K if K is not None else k[0] in ("consumer_step","consumer_final")if kind=="all"else k[0]==("consumer_step"if kind=="steps"else "consumer_final"))
  def mark(w):
   h=sum(v for k,v in w.counts if selected(k))
   if not 0<=h<=w.mass:raise ValueError("selected mark must occur at most once per actual local choice")
   return w.mass,h
  ix={j:i for i,j in enumerate(T.live)};self.E={};slack=None
  for c in T.alphabet:
   V=[];U=O.marked_sparse(c)
   for i in T.live:
    A=[]
    for j,w in U[i]:
     self.me.charge("tilt_edge_visits")
     if j in ix:
      p,h=mark(w);A.append((ix[j],p,h))
    p=sum(a for j,a,h in A);h=sum(b for j,a,b in A)
    if h:
     d=(1-p)/h
     if slack is None or d<slack:slack=d
    V.append(tuple(A))
   self.E[c]=tuple(V)
  self.final=tuple(mark(O.final_mark(i))for i in T.live)
  self.slack=slack # None => no selected transition mass (final only)
  self.has_any=slack is not None or any(h for p,h in self.final)
 def make(self,z):
  z=exact(z)
  if z<=0 or z>1 and self.slack is not None and z-1>self.slack:raise ValueError("uncertified upward tilt")
  return Tilt(self,z)

class Tilt(Trim):
 """Event probability under positive per-occurrence factor z,
 normalized terminal payoff by a known constant scale. Rows remain
 substochastic, not renormalized. True tilted scalar = scale*score."""
 def __init__(self,A,z):
  T=A.T;self.me=A.me;self.alphabet=T.alphabet;self.source_size=T.source_size;self.live=T.live;self.K=T.K;self.a=T.a;self.mass=T.mass
  v=tuple(p+(z-1)*h for p,h in A.final)
  self.scale=max(ONE,max(v,default=ZERO));self.v=tuple(p/self.scale for p in v);self.vmax=max(self.v,default=ZERO)
  self.E={};self.norm={};C={}
  for c,U in A.E.items():
   V=tuple(tuple((j,p+(z-1)*h)for j,p,h in row)for row in U)
   if any(any(w<0 for j,w in row)or sum(w for j,w in row)>1 for row in V):raise AssertionError("proper tilt envelope")
   if V not in C:
    self.me.charge("tilt_sparse_rows",len(V));self.me.charge("tilt_sparse_edges",sum(map(len,V)));C[V]=V
   self.E[c]=C[V];self.norm[c]=max((sum(w for j,w in row)for row in V),default=ZERO)
  self._I=None;self._M={}

def marked_interval(W,P,O,delta,prob_tol,meter=None,keys=None,kind="steps",max_expansions=None,**kw):
 """Rigorous numerator and conditional count interval using exact
 count PGF secants around z=1. Delta and likelihood tolerance are
 caller-declared accuracy/price constraints. A missing upward
 substochastic certificate is NOT an infinite-count proof.
 """
 me=Meter()if meter is None else meter;d=exact(delta);t=exact(prob_tol)
 if not 0<d<1 or not 0<t<=1:raise ValueError("secant precision")
 try:
  G=Product(W,P,me);T=Trim(O,producer_alphabet(G),me)
  if not T.mass or not T.vmax:return {"status":"impossible_event","probability":(ZERO,ZERO),"counts":dict(me.count)}
  A=TiltLayout(G,O,T,keys,kind)
 except Refused as e:return {"status":"unresolved","reason":str(e),"counts":dict(me.count)}
 def query(B,scale):
  # One shared source/control product, exact actual tilted sparse
  # rows. All work meters cumulative, no per-route resetting.
  h=refine(W,P,O,abs_tol=t/scale,meter=me,max_expansions=max_expansions,_prepared=(G,B),**kw)
  return scale*h["lower"],scale*h["upper"],h["status"]
 p0,q0,s0=query(T,ONE)
 if not q0:return {"status":"impossible_event","probability":(p0,q0),"counts":dict(me.count)}
 if not A.has_any:return {"status":"zero_mark","probability":(p0,q0),"numerator":(ZERO,ZERO),"posterior_count":(ZERO,ZERO)if p0 else (ZERO,None),"counts":dict(me.count)}
 try:M=A.make(1-d)
 except Refused as e:return {"status":"unresolved","reason":str(e),"probability":(p0,q0),"counts":dict(me.count)}
 pm,qm,sm=query(M,M.scale)
 lower=max(ZERO,(p0-qm)/d)
 up=d if A.slack is None else min(d,A.slack)
 upper=None;plus=None;sp=None
 if up>0:
  try:
   C=A.make(1+up);pp,qp,sp=query(C,C.scale);plus=(pp,qp);upper=(qp-p0)/up
   if upper<lower:raise AssertionError("invalid secant bounds")
  except Refused as e:
   # Row-substochastic admissibility is already proved; normalized
   # terminal scale can be bounded directly even if graph refused.
   scale=max(ONE,max((p+up*h for p,h in A.final),default=ZERO))
   upper=(scale*T.mass-p0)/up;sp="unresolved"
 Z=(lower/q0,None if upper is None or not p0 else upper/p0)
 return {"status":"finite_numerator_certificate"if upper is not None else "lower_only","probability":(p0,q0),"minus_probability":(pm,qm),"plus_probability":plus,"delta_minus":d,"delta_plus":up if up>0 else None,"admissible_slack":A.slack,"numerator":(lower,upper),"posterior_count":Z,"query_statuses":(s0,sm,sp),"counts":dict(me.count)}
