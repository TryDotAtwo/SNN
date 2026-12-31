"""Data-derived stochastic shared-row proposals and paid selection.

Finite offered acquisition, not global stochastic architecture search.
No handpicked mixing rates: probabilities come from observed-source
oracle/posterior counts and actual ULEB ticket precision plateaus.
"""
from dataclasses import dataclass,replace
from fractions import Fraction as F
from itertools import product
from stochastic_pst import Model,primitive,int_rows,uv,fmt_sparse,ticks,score as exact_score,controlled_score,Refused
from reciprocal_scaled import Lane,ONE,Refused as ScaledRefused
from spx_return_graph import Source,Domain,Graph,stream_oracle,precision

def stoch_size_floor(D):
 """Safe full physical CP size lower for any candidate having at
 least one mixed EDITED row. Unedited old overrides mandatory.
 """
 M=D.S.old
 if not any(len(A)>=2 for A in D.dst):return None
 fixed=tuple((a,s,A)for (a,s),A in M.over.items()if (a,s)not in D.ids)
 # Actual SPX1 wire fields; no materialization of the common large
 # incumbent CP for every support lower. Mixed models cannot collapse.
 W=D.S.inc_wire;T=M.layout.sizes
 base=4+len(uv(len(W)))+len(W)+len(uv(len(T)))+sum(len(uv(n))for n in T)
 row=lambda a,s,A:len(uv(a))+len(uv(s))+len(fmt_sparse(A))
 mandatory=sum(row(a,s,A)for a,s,A in fixed);k=len(fixed)
 if any(len(A)>1 for a,s,A in fixed):return base+len(uv(k))+mandatory
 b=min(row(a,s,((A[0],1),(A[1],1)))for (a,s),A in zip(D.keys,D.dst)if len(A)>=2)
 return base+len(uv(k+1))+mandatory+b

def fee(size,old,bits):return 8*(size-old)*(1<<bits)
def mixed(rows):return any(len(A)>1 for A in rows)
def exact_proxy(A,K,maxbits):
 """Actual lower directed count endpoints are scaled dyadics.
 Convert their common gauge only if named ticket limb admits it.
 """
 if not A:return None
 if any(v.d!=1 for j,v in A):raise ValueError("dyadic count proxy")
 e=min(v.e for j,v in A)
 if any(v.n.bit_length()+v.e-e>maxbits for j,v in A):return None
 return int_rows(((j,v.n<<(v.e-e))for j,v in A),K)

def ceil_lane(x,limb):
 if x.cmp(ONE)<=0:return 1
 q=x.q(limb);return -(-q.numerator//q.denominator)
def rounded_proxy(A,K,M,limb):
 H=A[0][1]
 for j,v in A[1:]:
  if v.cmp(H)>0:H=v
 return int_rows(((j,ceil_lane(v.div(H).mul(Lane(M)),limb))for j,v in A),K)

def proxy_rows(D,counts):
 if len(counts)!=len(D.keys):raise ValueError("all posterior groups")
 A=[]
 for old,C in zip(D.old,counts):
  # Positive directed scaled arithmetic preserves every positive
  # reachable count. Zero count means no occurrence under this actual
  # proposal policy, not a proof that all future models never use it.
  V=tuple((j,x.lo)for j,x in sorted(C.items())if x.lo.n)
  A.append(V)
 return tuple(A)

def count_menu(D,counts,max_wire,max_ticket_bits,limb,work):
 """Offers one exact lower-count proxy and all common ULEB-width
 plateaus up to sufficient proxy resolution/declared ticket resource.
 Does not claim all integer tickets or all support subsets.
 """
 A=proxy_rows(D,counts);K=D.S.old.K;seen=set();B=[]
 for old,V in zip(D.old,A):
  if not V:B.append(old);continue
  R=exact_proxy(V,K,max_ticket_bits);B.append(R)
 if all(r is not None for r in B):
  Q=tuple(B);seen.add(Q);work.charge(sum(map(len,Q)),len(seen),"spx_count_exact_proxy");yield Q,"exact-count-proxy"
 # For n_j=ceil(M c_j/c_max), induced p'_j >= M/(M+k) p_j.
 # Proxy complete-path objective loss <= N log2(1+k/M)
 # <= 2 N k/M, so a lattice-tick target gives sufficient resolution.
 # This is a proposed precision menu, not full-likelihood exclusion.
 N=D.S.tape.N;k=max((len(V)for V in A),default=0)
 target=max(1,2*N*max(1,k)*(1<<D.S.bits))
 cap=min(max_ticket_bits,7*max_wire,target.bit_length())
 for w in range(1,(cap+6)//7+1):
  b=min(cap,7*w);M=(1<<b)-1
  try:Q=tuple(rounded_proxy(V,K,M,limb)if V else old for V,old in zip(A,D.old))
  except ScaledRefused:continue
  work.charge(sum(map(len,Q)),len(seen),"spx_count_plateau")
  if Q in seen:continue
  seen.add(Q);yield Q,"uleb-count-proxy:"+str(w)

def floorceil_lane(x,up,limb):
 if not x.n:return 0
 if x.cmp(ONE)<0:return int(up)
 q=x.q(limb);a,b=divmod(q.numerator,q.denominator)
 return a+int(up and b!=0)

def jensen(D,counts,new,bits,limb,old=None):
 """Directed lower ticks for complete-path expected log transition
 ratio under ACTUAL chosen witness policy (old=None, used edge prob1)
 or actual seed row. Positive count interval, no support division zero.
 """
 total=0
 try:
  for g,C in enumerate(counts):
   P=dict(primitive(new[g]));Q=None if old is None else dict(primitive(old[g]))
   for j,x in C.items():
    if not x.hi.n:continue
    z=P.get(j,F(0))
    if not z:return None # -infinity/no lower from this reference path set
    v=F(1)if Q is None else Q.get(j,F(0))
    if not v:raise ValueError("posterior outside actual reference support")
    l=ticks(z/v,bits)[0]
    if l>=0:total+=floorceil_lane(x.lo.mul(Lane(l)),False,limb)
    else:total-=floorceil_lane(x.hi.mul(Lane(-l)),True,limb)
  return total
 except ScaledRefused:return None

@dataclass(frozen=True)
class DeterministicBound:
 """Trusted external certificate, explicitly bound to the actual Tape,
 incumbent physical wire and paid tick units. The source proof of
 upper and its architecture domain remains the caller's evidence.
 """
 tape:object
 old_wire:bytes
 bits:int
 upper:int
 scope:str
 def bind(self,S):
  if self.tape is not S.tape or self.old_wire!=S.old_wire or self.bits!=S.bits or type(self.upper)is not int or not self.scope:raise ValueError("external deterministic certificate identity")
  return self.upper

@dataclass(frozen=True)
class Receipt:
 rows:tuple
 size:int
 raw_lo:int
 raw_hi:int
 paid_lo:int
 paid_hi:int
 origin:str
 exact:bool=False
 @property
 def mixed(self):return mixed(self.rows)

@dataclass(frozen=True)
class Result:
 eligible:Receipt|None
 best_mixed:Receipt|None
 best_point:Receipt|None
 stochastic_upper:int
 point_upper:int
 point_complete:bool
 reason:str
 route:str
 actual_offers:int
 oracle_upper:int
 count_refinements:int
 model_wire:bytes|None

def better(A,B):
 return A is not None and (B is None or (A.paid_lo,-A.size,-A.paid_hi,tuple(A.rows))>(B.paid_lo,-B.size,-B.paid_hi,tuple(B.rows)))

class Search:
 """One offered group domain. Point comparator means all edited
 rows one-hot; outside rows frozen (initial PST is deterministic).
 """
 def __init__(self,D,p,work,max_wire,max_ticket_bits,limb,deterministic_upper=None,controlled=None,engine_factory=None,exact_scorer=None):
  self.D=D;self.S=D.S;self.W=work;self.p=p;self.bits=self.S.bits;self.oldsize=len(self.S.old_wire)
  self.max_wire=min(max_wire,self.S.wire_cap());self.ticket_bits=min(max_ticket_bits,7*self.max_wire);self.limb=limb
  if min(self.max_wire,self.ticket_bits,limb)<1:raise ValueError("positive actual resources")
  self.external=None if deterministic_upper is None else deterministic_upper.bind(self.S);self.controlled=controlled;self.engine_factory=engine_factory;self.exact_scorer=exact_score if exact_scorer is None else exact_scorer
  self.floor=stoch_size_floor(D)
  self.U=D.upper;self.sU=0 if self.floor is None else D.upper-fee(self.floor,self.oldsize,self.bits)
  self.dU=D.upper-fee(len(self.S.old.base),self.oldsize,self.bits)
  self.G=None;self.route="off";self.seen={};self.seen_records=0;self.physical_receipts=0;self.best=None;self.point=None;self.rounds=0
 def model(self,rows):return self.D.model(rows)
 def prepare(self,rows):
  M=self.model(rows);w=M.representation_menu()[0]
  self.W.charge(1,max(self.S.records,self.G.forecast.retained_records if self.G is not None else 0)+self.seen_records,"spx_actual_cp_offer")
  return M,len(w)
 def evaluate(self,rows,origin,*,exact=False,lower=None,prepared=None):
  rows=self.D.check(rows);r=self.seen.get(rows)
  if r is not None and (not exact or r.exact):return r
  M,sz=self.prepare(rows)if prepared is None else prepared
  if sz>self.max_wire:return None
  if exact or self.G is None and self.controlled is None:
   l,h,peak=self.exact_scorer(self.S.tape,self.S.old,M,self.bits,self.W);done=True
  elif self.G is not None:
   E=self.G.evaluate(rows=rows);l,h=E.lo,E.hi;done=False
  else:
   p,q,err=self.controlled
   E=controlled_score(self.S.tape,self.S.old,M,self.bits,self.W,p,q,max_error=err);l,h=E.raw_lo,E.raw_hi;done=False
  h=min(h,self.U)
  if lower is not None:l=max(l,lower)
  if r is not None:l=max(l,r.raw_lo);h=min(h,r.raw_hi)
  if l>h:raise ArithmeticError("raw score enclosure disagreement")
  f=fee(sz,self.oldsize,self.bits);R=Receipt(rows,sz,l,h,l-f,h-f,origin,done)
  if r is None:self.seen_records+=1+sum(map(len,rows))
  self.W.charge(0,max(self.S.records,self.G.forecast.retained_records if self.G is not None else 0)+self.seen_records,"spx_receipt_records")
  self.seen[rows]=R
  if hasattr(self.S,"receipt_bytes"):
   self.physical_receipts+=self.S.receipt_bytes(R)-(0 if r is None else self.S.receipt_bytes(r))
   self.S.M.replace("candidate_receipts",__import__("sys").getsizeof(self.seen)+self.physical_receipts)
  if R.mixed:
   if better(R,self.best)or self.best is not None and self.best.rows==rows:self.best=R
  elif better(R,self.point)or self.point is not None and self.point.rows==rows:self.point=R
  return R
 def proposals(self,counts,reference_lo,old=None):
  local=None
  for rows,origin in count_menu(self.D,counts,self.max_wire,self.ticket_bits,self.limb,self.W):
   # Actual data-derived candidate. Nonmixed offers belong to the point
   # comparator, still valid even if no stochastic birth is required.
   q=jensen(self.D,counts,rows,self.bits,self.limb,old)
   l=None if q is None else reference_lo+q
   R=self.evaluate(rows,origin,lower=l)
   if R is not None and R.mixed and better(R,local):local=R
  return local
 def result(self,reason,complete,det_upper=None,eligible=False):
  d=self.dU if det_upper is None else det_upper
  if self.external is not None:d=max(d,self.external)
  c=self.best if eligible else None;w=self.D.code(c.rows)if c is not None else None
  if c is not None:
   self.W.charge(1,self.S.records+self.seen_records,"spx_selected_cp")
   if len(w)!=c.size:raise ArithmeticError("actual candidate code changed")
  return Result(c,self.best,self.point,max(0,self.sU),max(0,d),complete,reason,self.route,len(self.seen),self.U,self.rounds,w)
 def resolve_positive(self):
  # Only ambiguous actual evaluated offers whose upper can flip an
  # incumbent strict-positive decision get direct exact replay.
  while self.best is None or self.best.paid_lo<=0:
   A=[r for r in self.seen.values()if r.mixed and not r.exact and r.paid_hi>0]
   if not A:return
   R=max(A,key=lambda r:(r.paid_hi,r.paid_lo,-r.size))
   self.evaluate(R.rows,R.origin,exact=True)
 def run(self):
  try:return self._run()
  finally:
   if self.G is not None and hasattr(self.G,"close"):self.G.close()
   if hasattr(self.S,"receipt_bytes"):
    self.seen.clear();self.S.M.replace("candidate_receipts",0)
 def _run(self):
  if not self.D.effects:return self.result("no observed positive first effect",False)
  if self.floor is None or self.floor>self.max_wire or self.sU<=0:
   self.sU=0
   return self.result("whole stochastic row branch excluded by actual code/upper",False)
  try:
   if self.engine_factory is not None:
    self.G=self.engine_factory(self.D,self.p,self.W);self.route=self.G.route;self.U=self.G.upper();self.sU=self.U-fee(self.floor,self.oldsize,self.bits)
    if self.sU<=0:return self.result("oracle excludes every stochastic row",False)
    lo,C=self.G.witness()
   else:
    f=self.D.forecast(self.W)
    if f.retained_records<=self.W.rc:
     self.route="return-dag";self.G=Graph(self.D,self.p,self.W,f)
     U=self.G.evaluate(oracle=True);self.U=U.hi;self.sU=self.U-fee(self.floor,self.oldsize,self.bits)
     if self.sU<=0:return self.result("oracle excludes every stochastic row",False)
     choice=U.choices;del U
     V=self.G.evaluate(choices=choice);C=self.G.posterior(V,choices=choice);lo=V.lo;del V,choice
    else:
     self.route="streaming-oracle";O=stream_oracle(self.D,self.p,self.W);self.U=O.upper;self.sU=self.U-fee(self.floor,self.oldsize,self.bits)
     if self.sU<=0:return self.result("oracle excludes every stochastic row",False)
     C=O.counts;lo=O.witness_lo
   # Point witness may attain the relaxed upper; no reason to grow a
   # stochastic state then if its full physical code cannot do better.
   seed=self.proposals(C,lo)
   if self.point is not None and self.point.paid_lo>=self.sU:return self.result("certified point-row dominance",False)
   # Actual seed posterior, not pseudocounts. Repeat only on a
   # certified strict paid improvement in the finite declared code
   # menu; no arbitrary epoch count. Initial probe when positive
   # whole branch potential remains, even if seed itself is weak.
   while self.G is not None and seed is not None and seed.paid_hi<self.sU:
    E=self.G.evaluate(rows=seed.rows);C=self.G.posterior(E,rows=seed.rows);l0=E.lo;del E;self.rounds+=1
    new=self.proposals(C,l0,seed.rows)
    if new is None or new.paid_lo<=seed.paid_hi:break
    seed=new
   self.resolve_positive()
   if self.best is None or self.best.paid_lo<=0:return self.result("no certified positive generated stochastic offer; branch may remain",False)
   # Strong matched finite all-point comparator; exact physical fee
   # can exclude a point tuple before its score is evaluated.
   dU=0;amb=[];complete=True
   for J in product(*self.D.dst):
    P=tuple(((j,1),)for j in J);pr=self.prepare(P);sz=pr[1]
    if sz>self.max_wire:continue
    u=self.U-fee(sz,self.oldsize,self.bits)
    if u<self.best.paid_lo:
     dU=max(dU,u);continue
    R=self.evaluate(P,"all-point-comparator",prepared=pr)
    if R is None:continue
    dU=max(dU,R.paid_hi)
    if R.paid_hi>=self.best.paid_lo:amb.append(R.rows)
    if R.paid_lo>=self.best.paid_hi and R.paid_lo>=self.sU:
     return self.result("point row provably dominates whole mixed domain",False)
   # Exact direct fallback only when a strict mixed-vs-point decision
   # can change. Recompute point upper after tightening, preserve
   # already bounded (unscored) point tuples by their upper.
   if amb and self.best.paid_lo<=dU and (self.point is None or self.point.paid_lo<self.best.paid_hi):
    self.evaluate(self.best.rows,self.best.origin,exact=True)
    for P in amb:
     R=self.seen[P]
     if not R.exact and R.paid_hi>=self.best.paid_lo and (self.point is None or self.point.paid_lo<self.best.paid_hi):self.evaluate(P,R.origin,exact=True)
    # Conservative retained upper for pre-pruned point tuples <= old
    # strict mixed lower, which cannot decrease under intersection.
    dU=max([0]+[r.paid_hi for r in self.seen.values()if not r.mixed]+[min(dU,self.best.paid_lo-1)])
   benchmark=max(dU,0 if self.external is None else self.external)
   if self.best.paid_lo<=benchmark:
    for R in sorted(tuple(self.seen.values()),key=lambda r:-r.paid_hi):
     if not R.mixed or R.exact or R.paid_hi<=benchmark:continue
     self.evaluate(R.rows,R.origin,exact=True)
     if self.best.paid_lo>benchmark:break
   if self.best.paid_lo>max(0,benchmark):return self.result("strict actual paid mixed improvement over complete point domain"+(" and supplied deterministic class"if self.external is not None else ""),True,dU,True)
   return self.result("point/declared deterministic comparison not beaten",True,dU,False)
  except (Refused,ScaledRefused) as e:
   # Some finite offers may already have useful lower witnesses, but
   # unresolved comparator/row branches are not silently excluded.
   return self.result("resource refusal: "+str(e),False)

def acquire(tape,old,bits,work,*,max_wire,max_ticket_bits,limb,scaled_error,deterministic_upper=None,domains=None,controlled=None,source=None,engine_factory=None,exact_scorer=None,compact_results=False):
 """Finite row-domain scheduler. Default all actual reached action/state
 keys, each with ALL destination states; optional jointly offered
 domains are caller-declared architecture proposals. Only one observed
 source tape, no parsing/target labels. No global optimum claim.
 """
 if any(type(x)is not int or x<1 for x in (max_wire,max_ticket_bits,limb)):raise ValueError("actual finite resources")
 S=Source(tape,old,bits,work)if source is None else source
 if S.tape is not tape or S.bits!=bits or S.old_wire!=Model.wrap(old).wire():raise ValueError("actual source adapter identity")
 M=S.old;p=precision(S.tape.N,len(S.tape.docs),M.K,scaled_error)
 if p>limb:raise Refused("scaled arithmetic precision outside named limb")
 if deterministic_upper is not None:deterministic_upper.bind(S)
 A=[];W=min(max_wire,S.wire_cap());oldsize=len(S.old_wire);omitted=0;menu_complete=True;nr=0
 if domains is None:domains=({k:range(M.K)}for k in S.index)
 try:
  for D0 in domains:
   D=Domain(S,D0);desc=tuple(zip(D.keys,D.dst));k=len(desc)+sum(len(v)for key,v in desc)
   work.charge(k,S.records+nr+len(D.effects)+k,"spx_domain_offer")
   b=stoch_size_floor(D)
   if b is None or b>W:continue
   u=D.upper-fee(b,oldsize,bits)
   if u>0:A.append((u,desc));nr+=k
 except (Refused,ScaledRefused):
  menu_complete=False;omitted=S.nll-fee(len(M.base),oldsize,bits)
 A.sort(key=lambda z:(-z[0],z[1]))
 T=[];best=None;wire=None;residual=max(0,omitted)
 for i,(u,desc) in enumerate(A):
  if best is not None and u<=best.paid_lo:
   residual=max(residual,u);continue
  try:
   D=Domain(S,dict(desc));work.charge(len(D.keys)+len(D.effects),S.records+nr+len(D.effects),"spx_domain_materialize")
   Q=Search(D,p,work,W,max_ticket_bits,limb,deterministic_upper,controlled,engine_factory,exact_scorer).run()
  except (Refused,ScaledRefused):
   residual=max([residual]+[v for v,x in A[i:]]);break
  if compact_results:
   T.append((D.keys,dict(reason=Q.reason,route=Q.route,point_complete=Q.point_complete,stochastic_upper=Q.stochastic_upper,point_upper=Q.point_upper,oracle_upper=Q.oracle_upper,actual_offers=Q.actual_offers,count_refinements=Q.count_refinements,best_mixed=None if Q.best_mixed is None else (Q.best_mixed.paid_lo,Q.best_mixed.paid_hi,Q.best_mixed.size))))
  else:T.append((D.keys,replace(Q,model_wire=None)))
  residual=max(residual,Q.stochastic_upper)
  if Q.eligible is not None and better(Q.eligible,best):best=Q.eligible;wire=Q.model_wire
  try:work.charge(0,0,"spx_next_domain")
  except Refused:
   residual=max([residual]+[v for v,x in A[i+1:]]);break
 return best,wire,dict(mantissa=p,source_nll_upper=S.nll,actual_wire_cap=W,scope="offered row domains; point comparison per domain unless external bound supplied",offered_domains=len(A),offer_menu_complete=menu_complete,evaluated_domains=len(T),remaining_stochastic_upper=residual,results=T)

