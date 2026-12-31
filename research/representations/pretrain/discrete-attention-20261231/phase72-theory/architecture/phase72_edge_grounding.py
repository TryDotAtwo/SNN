"""Conditional generative lexical grounding of shared opaque edge
relations under weak raw answer/path evidence. Uses existing LCE
path DAG independent-use model; persistent edge posterior ABI separate.
No raw descriptor double charging unless caller has actual proper
disjoint source emission factorization."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import lcm,gcd
from numbers import Rational
from functools import reduce
from time import perf_counter
from phase72_grounding_source import GapEngine,GapCount
from phase72_grounding_transport import Grounding,Transport,Counts,MixtureLaw,neutral_split,fit
from phase72_grounding_cpt_search import codec_lower
from phase72_circuit import Circuit,BoxState,search as circuit_search,aggregate,compare_cancel
from phase72_common import ExactCompare,Cap
from phase72_common import Meter,Refused,field,readfield,put
from phase72_path_core import Model as LCEModel,Bank as LCEBank

@dataclass(frozen=True)
class Descriptor:
 """Observable names-free raw cue, optional source-context key.
 Same key means same immutable descriptor/base law. Do not use entity
 spelling identity across records; source parser contract."""
 key:bytes
 word:bytes
 base:object # proper descriptor law, not separate raw tape likelihood
 def __post_init__(self):
  if not isinstance(self.key,bytes)or not self.key or not isinstance(self.word,bytes):raise ValueError('descriptor key/bytes')

@dataclass(frozen=True)
class PathRecord:
 """Input-only path alternatives with ABSOLUTE proper source weights.
 Missing path mass explicit raw reserve. Each class emitter proper
 conditional raw answer law from observed input only."""
 paths:tuple # ((ordered descriptor keys), probability)
 answer:bytes
 emitters:tuple
 reserve:object
 def __post_init__(self):
  if any(not isinstance(w,Rational)or isinstance(w,bool)for p,w in self.paths):raise ValueError('exact rational path weights required')
  P=tuple((tuple(p),F(w))for p,w in self.paths);object.__setattr__(self,'paths',P)
  if not isinstance(self.answer,bytes)or not self.emitters or any(not p or not all(isinstance(k,bytes)and k for k in p)or w<0 for p,w in P)or sum(w for p,w in P)>1:raise ValueError('causal path menu')
 @property
 def weight(self):return sum((F(w)for p,w in self.paths),F(0))

def integer_paths(paths):
 R=Counter()
 for p,w in paths:
  if w:R[tuple(p)]+=F(w)
 if not R:return ()
 D=lcm(*(q.denominator for q in R.values()));T={p:int(w*D)for p,w in R.items()};g=reduce(gcd,T.values())
 return tuple((tuple(((key,1),)for key in p),n//g)for p,n in sorted(T.items()))

class Model:
 """ELG1 actual persistent lexical source+CPT plus opaque semantic
 operation core. Derived per-descriptor law bank is runtime cache,
 NOT learned lookup weights, actual prep/memory charged separately."""
 def __init__(self,ground,core):
  H=core.H
  if ground.T.V!=H:raise ValueError('semantic dimension')
  self.ground=ground
  # Only core base/readout/composition shipped, not old feature lookup.
  self.core=LCEModel(H,core.B,tuple(F(1,H)for _ in range(H)),{},core.K,core.R)
  self.core.validate()
 def wire(self):return b'ELG1'+field(self.core.wire())+field(self.ground.wire())
 @classmethod
 def read(cls,z):
  assert z[:4]==b'ELG1';a,p=readfield(z,4);b,p=readfield(z,p)
  if b[:4]==b'OFR1':
   from phase72_edge_refinement import RefinedGrounding
   G=RefinedGrounding.read(b)
  else:G=Grounding.read(b)
  M=cls(G,LCEModel.read(a));assert p==len(z)and M.wire()==z;return M

@dataclass
class DE:
 desc:Descriptor
 z:F
 alpha:tuple # P(U|raw descriptor)
 p:tuple # P(V|descriptor)
 typed:tuple # P(U,M=typed|descriptor)
 chart:object

def descriptor_evidence(M,d,engine=None,retain=False,meter=None,deadline=float('inf')):
 """Proper conditional type posterior from descriptor source.
 A positive common descriptor base is required on observed support;
 unsupported all-zero source explicit unavailable, not guessed."""
 b,L,Q,z,C=M.q_evidence(d.word,d.base,engine,'stop',retain,meter,deadline)
 if not z:raise ValueError('descriptor not in declared common/typed support')
 a=tuple(x/z for x in Q);p=M.semantic(a,d.word)if hasattr(M,'semantic')else M.T.marginal(a);t=tuple(M.pi[u]*M.g*L[u]/z for u in range(M.T.U))
 assert sum(a)==sum(p)==1 and all(0<=x<=y for x,y in zip(t,a))
 return DE(d,z,a,p,t,C)

@dataclass
class Eval:
 model:Model
 mass:tuple
 laws:tuple # native class law before actual raw spelling/readout reserve
 gradients:dict|None # nonnegative per-descriptor edge law adjoints
 descriptors:dict
 work:dict
 derived_bytes:int

class PathBank:
 """Actual LCE independent-per-use path DAG ABI. A repeated physical
 edge in one path is a fresh semantic draw HERE; for persistent edge
 semantics use external exact world/factor posterior adapter below."""
 def __init__(self,descriptors,records,deadline=float('inf'),record_cap=None):
  descriptors=tuple(descriptors);D={d.key:d for d in descriptors};self.D=D;self.records=tuple(records)
  if len(D)!=len(descriptors):raise ValueError('unique descriptor keys')
  R=[]
  for r in self.records:
   if any(k not in D for p,w in r.paths for k in p):raise ValueError('unknown descriptor')
   R.append(integer_paths(r.paths))
  self.bank=LCEBank(R,deadline,record_cap);self.deadline=deadline
 def evaluate(self,M,credit=False,commit=False,engine=None,meter=None,bits_cap=None):
  m=meter if meter is not None else Meter();E=engine if engine is not None else GapEngine(m,self.deadline);G=M.ground;H=G.T.V;C=len(M.core.B)
  assert all(len(r.emitters)==C for r in self.records)
  D={}
  for p in self.bank.edges:
   assert len(p)==1 and p[0][1]==1;k=p[0][0];m.add('edge_descriptor_evals');D[k]=descriptor_evidence(G,self.D[k],E,credit,m,self.deadline)
  p0=G.T.marginal(G.pi);T=LCEModel(H,M.core.B,p0,{k:v.p for k,v in D.items()if v.p!=p0},M.core.K,M.core.R)
  # LCE cache uses actual temporary derived code, charge this payload
  # and preparation, never claim it is the persistent model CP.
  fee=len(T.wire());Q,stats=self.bank.evaluate(T,self.deadline,bits_cap);A=[];W=[]
  for r,q in zip(self.records,Q):
   w=r.weight;b=F(r.reserve.mass(r.answer,'stop'));x=tuple(F(p.mass(r.answer,'stop'))for p in r.emitters)
   assert 0<=b<=1 and all(0<=v<=1 for v in x)
   z=(1-w)*b+w*sum((p*v for p,v in zip(q,x)),F(0));assert 0<=z<=1;A.append(z)
   if credit:
    if not z:raise ValueError('impossible raw path answer')
    W.append(tuple(w*v/z for v in x))
  R=None
  if credit:
   V=self.bank.credit(W,candidate=True,deadline=self.deadline);R={p[0][0]:tuple(v)for p,v in zip(self.bank.edges,V['edge_adj'])}
  if commit:self.bank.commit()
  return Eval(M,tuple(A),tuple(Q),R,D,dict(stats)|dict(m.count),fee)
 def law(self,E,i):
  r=self.records[i];q=E.laws[i];w=r.weight
  return MixtureLaw((1-w,)+tuple(w*p for p in q),(r.reserve,)+r.emitters)

def persistent_unused(prior,used,occupancy=None,birth_mass=1):
 """Complete semantic birth posterior from posterior VISITED indicator
 and labels. Valid only source path prior independent of labels and
 unused label absent from all likelihood/normalization. Repeated
 traversal expected counts are NOT visited indicators."""
 p=tuple(map(F,prior));u=tuple(map(F,used))
 if len(p)!=len(u)or min(p)<0 or sum(p)!=1 or min(u)<0:raise ValueError('posterior rows')
 s=sum(u,F(0))if occupancy is None else F(occupancy);b=F(birth_mass)
 if not 0<=s<=b<=1 or sum(u)!=s:raise ValueError('visited occupancy, not traversal multiplicity')
 return tuple(x+(b-s)*q for x,q in zip(u,p))

def persistent_gradient(evidence,posteriors,complete_birth=True):
 """External proper persistent edge solver supplies full normalized
 per-physical-edge marginals (key,row), or actual subnormalized
 latent birth posterior when complete_birth=False; same parameters
 tied across distinct births. Aggregate adjoints r/p, never divide
 zero support (positive posterior on zero invalid)."""
 D=defaultdict(list)
 for k,r in posteriors:
  p=evidence[k].p;r=tuple(map(F,r))
  if len(p)!=len(r)or min(r)<0 or (sum(r)!=1 if complete_birth else sum(r)>1)or any(x and not y for x,y in zip(r,p)):raise ValueError('actual full edge posterior')
  D[k].append(r)
 return {k:tuple(sum((r[v]/p for r in R),F(0))if p else F(0)for v,p in enumerate(evidence[k].p))for k,R in D.items()}

@dataclass
class EdgeCounts:
 source:Counts
 normalizers:dict # key -> (old actual descriptor mass z, expected draws n)
 descriptors:dict

def collect(G,evidence,gradients,engine=None,meter=None,deadline=float('inf'),marked=True):
 """Lift actual semantic edge adjoints into full lexical U,V,mode
 posterior counts. Per-use expected multiplicity OR complete birth
 marginals depending supplied provider ABI, never mix the two."""
 if hasattr(G,'refinements'):raise ValueError('use refined source credit')
 m=meter if meter is not None else Meter();E=engine if engine is not None else GapEngine(m,deadline);B=Counter();C=Counter();Mode=Counter();Op=Counter();N=defaultdict(Counter);A=Counter();J=Counter();Z={}
 for k,D in gradients.items():
  if perf_counter()>=deadline:raise Refused('deadline')
  v=evidence[k];D=tuple(map(F,D));assert len(D)==G.T.V and min(D)>=0
  R=tuple(tuple(v.alpha[u]*G.T.P[u][j]*D[j]for j in range(G.T.V))for u in range(G.T.U))
  T=tuple(tuple(v.typed[u]*G.T.P[u][j]*D[j]for j in range(G.T.V))for u in range(G.T.U))
  n=sum(sum(r)for r in R);t=tuple(sum(r,F(0))for r in T);Z[k]=(v.z,n)
  if not n:continue
  for h,row in enumerate(R):
   for j,x in enumerate(row):C[h,j]+=x;B[h]+=x;Op[j]+=x
  Mode[1]+=sum(t);Mode[0]+=n-sum(t)
  if any(t):
   X=v.chart
   if X is None:
    # Source-only descriptor chart recompute, charged. No path replay.
    X=descriptor_evidence(G,v.desc,E,True,m,deadline).chart
   a,b=X.credit(tuple(F(x>0)for x in t),True)
   for (bank,w,h),x in a.items():
    A[bank,w,h]+=x*t[h]
    if marked:
     for j,y in enumerate(T[h]):
      if y:J[bank,w,h,j]+=x*y
   for (bank,h),c in b.items():
    for i,x in c.items():N[bank][i]+=x*t[h]
 L={}
 for (bank,w,h),n in A.items():
  if n:L.setdefault(bank,GapCount.empty()).add(E.record(bank,w).credit(h),n)
 K=None
 if marked:
  K={}
  for (bank,w,h,j),n in J.items():
   if n:m.add('edge_marked_lexical_invocations');K.setdefault((bank,h,j),GapCount.empty()).add(E.record(bank,w).credit(h),n)
 return EdgeCounts(Counts(B,C,Mode,L,N,Op,K),Z,{k:v.desc for k,v in evidence.items()})

def normalizer_terms(G,C,engine=None,meter=None,deadline=float('inf')):
 E=engine if engine is not None else GapEngine(meter,deadline);old=[];new=[]
 for k,(z,n)in C.normalizers.items():
  if not n:continue
  d=C.descriptors[k];p=descriptor_evidence(G,d,E,False,meter,deadline)
  old.append((z,n));new.append((p.z,n))
 return tuple(old),tuple(new)

@dataclass
class Proposal:
 ground:Grounding
 numerator:tuple # certified conditional log-improvement ratio bound
 denominator:tuple
 key:object

def conditional_proposals(G,C,cmp=None,meter=None,deadline=float('inf')):
 """Generative complete-data row proposals with EXACT conditional
 denominator penalty, avoiding false semantic credit from descriptor
 compression. No path replay needed for these lower bounds.
 Not globally optimized conditional M-step."""
 cmp=cmp if cmp is not None else ExactCompare();X,q,p=fit(G,C.source,cmp,meter,deadline,True)
 old,new=normalizer_terms(X,C,None,meter,deadline)
 yield Proposal(X,q+old,p+new,'source/transport M-step')
 # C only leaves all descriptor normalizers identical; exact complete
 # latent conditional Q proposal. Retain even if source update rejected.
 T=G.T.fit(C.source.cpt,cmp,meter,deadline);Y=Grounding(G.prior,T,G.modes,G.source).compact()
 yield Proposal(Y,T.qterms(C.source.cpt),G.T.qterms(C.source.cpt),'transport only')

def conditional_fit(M,C,cmp=None,meter=None,deadline=float('inf'),wire_cap=None):
 cmp=cmp if cmp is not None else ExactCompare();best=Proposal(M.ground,(),(),'OFF edit');fee=len(M.wire())
 if wire_cap is not None and fee>wire_cap:raise ValueError('feasible incumbent required')
 for q in conditional_proposals(M.ground,C,cmp,meter,deadline):
  X=Model(q.ground,M.core);f=len(X.wire())
  if wire_cap is not None and f>wire_cap:continue
  if compare_cancel(cmp,q.numerator+best.denominator,f,best.numerator+q.denominator,fee)>0:best=q;fee=f
 return Model(best.ground,M.core),best

@dataclass
class BirthResult:
 status:str
 best:Model
 proposal:Proposal
 checked:int
 work:dict

def split_search(M,C,types=None,soft=False,allocations=None,wire_cap=None,deadline=float('inf'),limits=None,cmp=None):
 """Neutral semantic-conditioned lexical type birth. All descriptor
 semantic priors unchanged pointwise before fit, ANY proper path
 solver unchanged. Reuse marked old edge credits, exact conditional
 normalizer penalty, compare paid Jensen delta vs original raw law."""
 cmp=cmp if cmp is not None else ExactCompare();m=Meter(limits);best=Proposal(M.ground,(),(),'OFF birth');fee=len(M.wire());checked=0;status='complete offered Jensen proposals'
 if wire_cap is not None and fee>wire_cap:raise ValueError('feasible incumbent required')
 try:
  for u in (range(M.ground.T.U)if types is None else types):
   c=M.ground.T.rows[u];R=allocations[u]if allocations is not None else product(*(range(x+1)if soft else tuple(sorted({0,x}))for x in c))
   for d in R:
    if perf_counter()>=deadline:raise Refused('deadline')
    d=tuple(d)
    if not 0<sum(d)<sum(c):continue
    m.add('edge_neutral_splits');X,A=neutral_split(M.ground,u,d,C.source);V=EdgeCounts(A,C.normalizers,C.descriptors)
    # New latent complete-data entropy is that of this SAME-LAW lift;
    # compare delta, not absolute Q across births.
    for q in conditional_proposals(X,V,cmp,m,deadline):
     checked+=1;Y=Model(q.ground,M.core);f=len(Y.wire())
     if wire_cap is not None and f>wire_cap:continue
     if compare_cancel(cmp,q.numerator+best.denominator,f,best.numerator+q.denominator,fee)>0:
      best=Proposal(q.ground,q.numerator,q.denominator,(u,d,q.key));fee=f
 except (Refused,Cap):status='unresolved resource/deadline'
 return BirthResult(status,Model(best.ground,M.core),best,checked,dict(m.count))

def terms(E):return tuple((z,F(1))for z in E.mass)
def direct_menu(bank,incumbent,offers,wire_cap,cmp=None,deadline=float('inf'),meter=None):
 """Exact actual conditional raw answer replay of finite source or
 semantic core candidate menu. No descriptor pseudo joint likelihood.
 Unvisited cap unresolved, strict physical paid selection."""
 cmp=cmp if cmp is not None else ExactCompare();best=incumbent;b=bank.evaluate(incumbent);fee=len(best.wire());n=0;status='complete'
 if fee>wire_cap:raise ValueError('feasible incumbent required')
 try:
  for M in offers:
   if perf_counter()>=deadline:raise Refused('deadline')
   f=len(M.wire())
   if f>wire_cap:continue
   E=bank.evaluate(M,meter=meter);n+=1
   if compare_cancel(cmp,terms(E),f,terms(b),fee)>0:best=M;b=E;fee=f
 except (Refused,Cap,TimeoutError,MemoryError):status='unresolved resource/deadline'
 return best,b,n,status

class CPTFee:
 """Actual full ELG1 fee from fixed source/core and candidate CPT.
 All field varint overheads account monotonically."""
 def __init__(self,M,menus):
  self.M=M;self.menus=menus;G=M.ground;self.fixed_g=len(G.wire())-len(field(G.T.wire()))
  self.fixed_m=len(M.wire())-len(field(G.wire()))
 def lower(self,a):
  R=tuple((self.menus[i][x],)if x is not None else self.menus[i]for i,x in enumerate(a));l=codec_lower(R);g=self.fixed_g+len(put(l))+l
  return self.fixed_m+len(put(g))+g
 def actual(self,a):
  G=self.M.ground;T=Transport(tuple(self.menus[i][x]for i,x in enumerate(a)));M=Model(Grounding(G.prior,T,G.modes,G.source),self.M.core);return len(M.wire())

def symbolic_cpt(bank,M,E,menus,wire_cap,deadline=float('inf'),limits=None,cmp=None):
 """Direct full conditional path likelihood for CPT row menu, fixed
 actual LCE core. Reuse existing edges/nodes/roots (no graph/parser
 duplication); positive circuit over shared row choices, exact
 all-use bounds and actual code. Independent draws ONLY; persistent
 repeats require actual factor/VE union."""
 from phase72_grounding_transport import primitive
 if hasattr(M.ground,'refinements'):raise ValueError('base CPT path menu only')
 menus=tuple(tuple(sorted(set(primitive(r)for r in R)))for R in menus);G=M.ground;V=G.T.V;U=G.T.U
 assert len(menus)==U and all(R and all(len(r)==V for r in R)for R in menus)
 if len(M.wire())>wire_cap:raise ValueError('feasible incumbent required')
 m=Meter(limits);C=Circuit(tuple(len(R)for R in menus));T=[];A=[]
 def gate():
  if perf_counter()>=deadline:raise Refused('deadline')
  m.add('path_symbolic_gates')
 def mul(x):gate();return C.mul(x)
 def add(x):gate();return C.add(x)
 for u,R in enumerate(menus):T.append(tuple(C.choice((u,),tuple(F(r[v],sum(r))for r in R))for v in range(V)))
 for p in bank.bank.edges:
  a=E.descriptors[p[0][0]].alpha;A.append(tuple(add(tuple(mul((C.const(x),T[u][v]))for u,x in enumerate(a)if x))for v in range(V)))
 N=[]
 for parent,e in bank.bank.nodes:
  gate();q=A[e]
  if parent<0:N.append(q);continue
  p=N[parent];R=[]
  for c in range(V):
   R.append(add(tuple(mul((p[i],q[j],C.const(M.core.K[i*V+j][c])))for i in range(V)for j in range(V)if M.core.K[i*V+j][c])))
  N.append(tuple(R))
 for r,roots in zip(bank.records,bank.bank.roots):
  w=r.weight;b=F(r.reserve.mass(r.answer,'stop'));Q=tuple(F(p.mass(r.answer,'stop'))for p in r.emitters);z=[C.const((1-w)*b)]
  if roots:
   n=sum(k for j,k in roots);R=tuple(sum((p*q for p,q in zip(row,Q)),F(0))for row in M.core.R)
   for j,k in roots:
    for h,p in enumerate(R):
     if p:z.append(mul((N[j][h],C.const(w*F(k,n)*p))))
  C.raw_score(add(z))
 Fee=CPTFee(M,menus);old=tuple(R.index(G.T.rows[u])if G.T.rows[u]in R else None for u,R in enumerate(menus))
 remain=None if limits is None else{k:max(0,v-m.count[k])for k,v in limits.items()}
 S=circuit_search(C,Fee,terms(E),len(M.wire()),wire_cap,deadline,remain,cmp,old)
 if S.assignment is None:X=M
 else:X=Model(Grounding(G.prior,Transport(tuple(menus[u][x]for u,x in enumerate(S.assignment))),G.modes,G.source),M.core)
 return X,S,C,dict(m.count)
