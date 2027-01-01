"""Observed causal base innovations -> low-bit non-copy operations.
Data caller only. Exact source decision gates, sparse directed moments,
finite lag realization and maxent all-weight dual certificates.
"""
from dataclasses import dataclass,replace
from collections import defaultdict,deque
from fractions import Fraction as F
from math import gcd,lcm
from stochastic_pst import uv,blob,Code,ticks,Refused
from dgr_innovation_readout import (Query,Filter,Readout,Model,endpoint,directed,
 floor,ceil,limited,gain_seed,powers,norm_interval,linear_interval,asrat,check_docs)

def box_extremum(values,lo,hi,total=1):
 """Sharp linear expectation over the EXACT box+simplex of all
 proper baseline rows consistent with known directed marginals.
 Missing labels have [0,1]. No guessed probability.
 """
 if not(len(values)==len(lo)==len(hi))or any(not 0<=a<=b<=total for a,b in zip(lo,hi))or not sum(lo)<=total<=sum(hi):raise ValueError("actual probability box")
 def one(reverse):
  z=total-sum(lo);a=sum(v*l for v,l in zip(values,lo))
  for j in sorted(range(len(values)),key=lambda j:values[j],reverse=reverse):
   t=min(z,hi[j]-lo[j]);a+=t*values[j];z-=t
   if not z:break
  if z:raise ArithmeticError("proper simplex fill")
  return a
 return one(False),one(True)

def selected_only(pair,target_logits,rate,prob_bits,bits,*,limb=None):
 """Exact sharp single-event score outer interval using only old
 selected-target probability and known actual pre-byte logits.
 All unqueried outcome mass may occupy extremal known odds factors.
 """
 S=1<<prob_bits;y,L=target_logits;w=powers(rate,L,limb);g=w.get(y,F(1))
 other=[w.get(j,F(1))for j in range(256)if j!=y];a=min(other);b=max(other)
 l,h=directed(pair,S)
 p0,p1=F(l,S),F(h,S);z0=min(p*g+(1-p)*a for p in (p0,p1));z1=max(p*g+(1-p)*b for p in (p0,p1))
 return ticks(g/z1,bits)[0],ticks(g/z0,bits)[1]

def coarse_target_upper(targets,Rrate,prob_bits,bits,*,W=None):
 """Actual uniform max/min odds ratio Rrate>=1 over EVERY allowed
 state/output on the offered class. Selected-only old ledger
 suffices: target gain <= -log2(p+(1-p)/Rrate).
 Unbounded R: use old full raw NLL upper receipt instead.
 """
 Rrate=asrat(Rrate)
 if Rrate<1:raise ValueError("actual odds ratio bound")
 S=1<<prob_bits;U=0;n=0
 for p in targets:
  if W is not None:W.charge()
  l,h=directed(p,S);q=F(l,S)
  U+=ticks(1/(q+(1-q)/Rrate),bits)[1];n+=1
 return U,n

def review(upper,lower,goal,min_extra_bytes,bits,*,admitted_probe_cost=False,actual_witness_extra_bytes=None):
 """Whether a missing-information probe COULD change a paid
 decision; not fabricated expected utility. Upper is actual source
 raw upper, lower optional valid witness. Full actual prep/remaining
 cost feasibility separately required."""
 fee=8*min_extra_bytes*(1<<bits)
 if upper-fee<=goal:return "exclude-paid-upper"
 if lower is not None and actual_witness_extra_bytes is not None and lower-8*actual_witness_extra_bytes*(1<<bits)>goal:return "already-certified-for-declared-scope"
 return "eligible-missing-information"if admitted_probe_cost else"defer-unresolved-full-probe-cost"

def plan_lags(N,m,n,M,requested,W,records):
 """Conservative direct sparse-ring named operation/record forecast
 from actual requested max lag, source size and representation.
 Quantized innovation input has at most min(m,M+1) nonzeros.
 Native probability preparation/wall separately admitted."""
 if min(N,m,n,M,requested,records)<0 or min(m,n,M)<1:raise ValueError("actual source/feature resource contract")
 per=m*n*2+m+1;cost=max(1,N*(min(m,M+1)*n+1))
 return min(requested,records//per,max(0,(W.cap-W.n)//cost),max(0,N-1))

@dataclass
class Lags:
 base:bytes
 source:object
 I:tuple
 O:tuple
 M:int
 H:int
 bits:int
 lower:list
 upper:list
 exposures:list
 events:int
 complete:bool
 reason:str

def lag_moments(R,docs,I,O,M,H,W,*,bits,dense=None,records=None):
 """One actual causal traversal, sparse queried raw byte channels
 only. x_t is integerized PAST DGR innovation; future residual
 uses true DGR outward intervals. Each lag has its actual exposure.
 No raw/event history beyond admitted innovation ring.
 """
 check_docs(docs)
 I=tuple(sorted(set(I)));O=tuple(sorted(set(O)))
 if not I or not O or not 0<M or type(H)is not int or H<1 or type(bits)is not int or bits<0:raise ValueError("actual offered lag feature domain")
 m,n=len(I),len(O);Q=Query(R,W,dense=dense);scale=1<<bits;named=H*(2*m*n+m+1)
 if records is not None and named>records:raise Refused("actual lag accumulator/ring records")
 W.charge(0,named,"lag_innovation_preflight")
 lo=[[[0]*n for _ in I]for _ in range(H)];hi=[[[0]*n for _ in I]for _ in range(H)];C=[0]*H;N=0
 try:
  for raw in docs:
   Q.reset();ring=deque(maxlen=H)
   for y in raw:
    P=Q.pairs(set(I)|set(O));v=[]
    for c in O:
     a,b=directed(P[c],scale);v.append((scale*int(y==c)-b,scale*int(y==c)-a))
    x=Q.quant(P,y,I,M)
    for j,z in enumerate(reversed(ring)):
     W.charge(len(z)*n+1,named,"actual_direct_lag_moments");C[j]+=1
     for i,a in z.items():
      for k,(b,c)in enumerate(v):
       lo[j][i][k]+=a*(b if a>=0 else c);hi[j][i][k]+=a*(c if a>=0 else b)
    Q.update(y);ring.append(x);N+=1
 except (Refused,MemoryError,RecursionError)as e:return Lags(R.cp,docs,I,O,M,H,bits,lo,hi,C,N,False,str(e)or type(e).__name__)
 return Lags(R.cp,docs,I,O,M,H,bits,lo,hi,C,N,True,"actual sparse causal moment pass")

def signs(L,minimum_lag=1):
 """Ternary source direction from certified moment signs. Unknown
 entries zero only in THIS proposal, not proof of no other direction.
 Optional long-only restriction from actual short-control horizon."""
 if not L.complete or type(minimum_lag)is not int or not 1<=minimum_lag<=L.H:raise ValueError("complete actual offered lag packet")
 A=[];s=0
 for j,(R,T)in enumerate(zip(L.lower,L.upper),1):
  D=[]
  for a,b in zip(R,T):
   v=[]
   for x,y in zip(a,b):
    z=(1 if x>0 else -1 if y<0 else 0)if j>=minimum_lag else 0;v.append(z)
    s+=x if z==1 else -y if z==-1 else 0
   D.append(tuple(v))
  A.append(tuple(D))
 return tuple(A),F(s,1<<L.bits)

def solve(equations,n,W,limb=None):
 """Exact linear equality solution (free coords zero deterministic
 candidate). No invented rank threshold. Refusal separate."""
 E=[]
 for a,v in equations:
  a=list(map(F,a));v=F(v)
  if len(a)!=n:raise ValueError("actual equality dimension")
  for p,u,b in E:
   t=a[p]
   if t:
    W.charge(n+1);a=[limited(x-t*y,limb)for x,y in zip(a,u)];v=limited(v-t*b,limb)
  p=next((i for i,x in enumerate(a)if x),None)
  if p is None:
   if v:return None
   continue
  t=a[p];a=[limited(x/t,limb)for x in a];v=limited(v/t,limb);E.append((p,a,v));W.charge(n+1,len(E)*n,"exact_residual_recurrence")
 x=[F(0)]*n
 for p,a,v in reversed(E):x[p]=limited(v-sum(a[j]*x[j]for j in range(n)if j!=p),limb)
 return tuple(x)

def recurrence(A,max_order,W,limb=None):
 """Minimal algebraic common recurrence of the finite offered
 lag direction sequence, not latent process identification.
 Feasibility monotone in order by prepend-zero extension.
 """
 H=len(A);m=len(A[0]);n=len(A[0][0]);rmax=min(H,max_order)
 if rmax<1:return None
 def try_r(r):
  if r==H:return (F(0),)*r
  E=((tuple(A[l+k][i][j]for k in range(r)),A[l+r][i][j])for l in range(H-r)for i in range(m)for j in range(n))
  return solve(E,r,W,limb)
 hi=rmax;v=try_r(hi)
 if v is None:return None
 lo=0
 while hi-lo>1:
  r=(lo+hi)//2;q=try_r(r)
  if q is None:lo=r
  else:hi=r;v=q
 z=1
 for x in v:z=lcm(z,x.denominator)
 A0=tuple(int(x*z)for x in v);g=gcd(z,*map(abs,A0));return tuple(x//g for x in A0),z//g

def readout_offers(D,W,limb=None):
 """Exact direct or low-rank factorization of actual integer
 matrix D, selected independent columns, shared rational divisor.
 No floating SVD/roundoff exclusion. Factorization same logits.
 """
 n=len(D);m=len(D[0]);R=Readout(n,m,"direct",D);yield R
 from predictive_memory_quotient import Lin # required only for exact factorization offer
 B=Lin(n,W,limb)
 for j in range(m):B.add(tuple(D[i][j]for i in range(n)))
 k=len(B.cols)
 if not k or k>=min(n,m):return
 C=tuple(B.coords(tuple(D[i][j]for i in range(n)))for j in range(m));d=1
 for a in C:
  for x in a:d=lcm(d,x.denominator)
 U=tuple(tuple(int(v[i])for v in B.cols)for i in range(n));V=tuple(tuple(int(a[j]*d)for a in C)for j in range(k));Q=Readout(n,m,"factor",U,V,d)
 if Q.matrix()!=D:raise ArithmeticError("actual exact factored logits")
 # Dominated layout cannot improve code or named multiplications.
 if len(Q.wire())<len(R.wire())or Q.named_mult()<R.named_mult():yield Q

def filters(L,*,state_bits,max_state_bytes,maximum_order,minimum_lag,W,limb=None):
 """Actual low-bit recurrence proposal and exact FIR if it fits.
 Rounding/saturate of inferred rational recurrence changes law:
 all-use causal replay mandatory. No claim empirical moment
 Hankel is true hidden transition law."""
 A,s=signs(L,minimum_lag)
 if s<=0:return ()
 m=len(L.I);cap=min(maximum_order,L.H,8*max_state_bytes//(m*state_bits))
 if cap<1 or L.M>=1<<(state_bits-1):return ()
 C=[];R=recurrence(A,cap,W,limb)
 if R is not None:C.append(R)
 if L.H<=cap and (not C or C[0]!=((0,)*L.H,1)):C.append(((0,)*L.H,1))
 D=[]
 for a,d in C:
  r=len(a);X=tuple(row for Q in A[:r]for row in Q)
  for B in readout_offers(X,W,limb):
   F0=Filter(L.I,L.O,L.M,state_bits,a,d,B)
   if F0.state_payload<=max_state_bytes:D.append(F0)
 return tuple(D)

@dataclass(frozen=True)
class Profile:
 source:object
 base:bytes
 filter:Filter
 score_lo:F
 score_hi:F
 variance_bound:F
 events:int
 complete:bool
 reason:str

def profile(f,R,docs,W,*,bits,dense=None):
 """Actual replay of learned finite bounded integer operation.
 Directional exact derivative enclosure at zero (log-odds scale)
 and full curvature bound over every real rate. No teacher."""
 check_docs(docs)
 Q=Query(R,W,dense=dense);scale=1<<bits;l=h=V=N=0
 try:
  for raw in docs:
   Q.reset();S=f.zero()
   for y in raw:
    L=f.logits(S);P=Q.pairs(set(f.inputs)|set(L));g=L.get(y,0)
    a,b=linear_interval(L,P,scale,0)
    l+=scale*g-int(scale*b);h+=scale*g-int(scale*a)
    U=[0]+list(L.values());V+=(max(U)-min(U))**2
    x=Q.quant(P,y,f.inputs,f.M);S=f.advance(S,x);Q.update(y);N+=1
 except (Refused,MemoryError,RecursionError)as e:return Profile(docs,R.cp,f,F(l,scale),F(h,scale),F(V,4),N,False,str(e)or type(e).__name__)
 return Profile(docs,R.cp,f,F(l,scale),F(h,scale),F(V,4),N,True,"actual causal operation direction")
def offer(P,*,cp_cap,goal,source_upper,bits):
 if not P.complete:return None,"partial source"
 z=gain_seed(P.score_lo,P.variance_bound)
 if z is None:return None,"no certified positive directional seed (other directions unresolved)"
 t,raw=z;M=Model(P.base,P.filter,t);w=M.wire();fee=8*(len(w)-len(P.base))*(1<<bits)
 if len(w)>cp_cap or source_upper-fee<=goal:return None,"actual full CP/whole source upper"
 # Concavity and ln(1+a)<=a; 1/ln2<3/2. Safe this actual seed screen.
 upper=ceil(F(3,2)*max(F(0),P.score_hi)*(t-1)*(1<<bits))
 if upper-fee<=goal:return None,"actual seed tangent upper; other rates unresolved"
 return M,"actual source-derived seed; decoded full source score authority"

# Maxent dual witness: categorical changed-byte groups plus complement.
def groups(pairs,O,scale,complement=None):
 a=[];b=[]
 for y in O:
  l,h=directed(pairs[y],scale);a.append(l);b.append(h)
 if len(O)<256:
  l,h=(max(0,scale-sum(b)),min(scale,scale-sum(a)))if complement is None else directed(complement,scale)
  a.append(l);b.append(h)
 if not sum(a)<=scale<=sum(b):raise ArithmeticError("actual proper group probability box")
 return tuple(a),tuple(b)
def nominal(a,b,scale):
 # A deterministic feasible dual construction point, NOT a new
 # model/prior or an asserted true baseline probability.
 D=list(a);z=scale-sum(a)
 for i in range(len(a)):
  t=min(z,b[i]-a[i]);D[i]+=t;z-=t
 if z:raise ArithmeticError("nominal proper simplex")
 return tuple(D)

@dataclass(frozen=True)
class Dual:
 base:bytes
 source:object
 feature_id:bytes
 bits:int
 upper:int|None
 nominal_score:tuple
 gram_rank_scope:str
 reason:str
 witness:tuple|None
 candidate_upper:int|None=None # NOT valid until actual positivity

class Moments:
 """Actual integer causal features f, indicator readout outcomes O,
 all arbitrary real W loglinear coefficients (including low rank).
 Dense finite exact Fisher only when actual cap admits; no false
 rejection of broader unoffered features/transition changes.
 """
 def __init__(self,base,source,feature_id,m,O,prob_bits,tick_bits,W,records,expected_events):
  self.base=base;self.source=source;self.feature_id=feature_id;self.m=m;self.O=tuple(O);self.n=len(O);self.b=prob_bits;self.S=1<<prob_bits;self.bits=tick_bits;self.W=W;self.expected=expected_events
  if type(expected_events)is not int or expected_events<0 or tuple(sorted(set(O)))!=tuple(O)or any(type(y)is not int or not 0<=y<256 for y in O):raise ValueError("actual source/group scope")
  d=m*self.n;self.d=d;self.rec=d*d+3*d+m
  if d<1 or self.rec>records:raise Refused("actual full Fisher moment records")
  W.charge(0,self.rec,"actual_innovation_Fisher_preflight")
  self.s=[0]*d;self.H=[[0]*d for _ in range(d)];self.F=[0]*m;self.err=0;self.N=0;self.low=True;self.complete=False
 def add(self,f,y,pairs,complement=None):
  if len(f)!=self.m or any(type(x)is not int for x in f):raise ValueError("actual causal integer feature")
  S=self.S;n=self.n;l,h=groups(pairs,self.O,S,complement);l0=tuple(max(1,x)for x in l)
  # Strict positive feasible nominal on actual directed grid. Not
  # model smoothing: only a dual construction, possibly expensive
  # KL debit when true probability tiny. No fabricated lower bound.
  if sum(l0)>S or any(a>b for a,b in zip(l0,h)):
   self.low=False;self.N+=1;return
  b=nominal(l0,h,S);U=0;scale=1<<self.bits
  native=[pairs[y][0]for y in self.O]
  if len(self.O)<256:native.append((l[-1],-self.b)if complement is None else complement[0])
  for x,(m,e)in zip(b,native):
   if not m:self.low=False;continue
   U=max(U,ticks(F(x,m),self.bits)[1]-(self.b+e)*scale)
  self.err+=U
  A=[(i,x)for i,x in enumerate(f)if x]
  for i,x in A:
   self.F[i]=max(self.F[i],abs(x))
   for j,c in enumerate(self.O):self.s[i*n+j]+=x*(S*int(y==c)-b[j])
  self.W.charge(len(A)*n+(len(A)*n)**2,self.rec,"actual_innovation_Fisher")
  for i,x in A:
   for k,z in A:
    for j in range(n):
     for t in range(n):self.H[i*n+j][k*n+t]+=x*z*(S*b[j]*int(j==t)-b[j]*b[t])
  self.N+=1
 def seal(self):
  if self.N!=self.expected:raise ValueError("actual complete source moment count")
  self.complete=True
 def dual(self,*,limb=None):
  if not self.complete:return Dual(self.base,self.source,self.feature_id,self.bits,None,tuple(self.s),"partial","same-source full pass required",None)
  if not self.low:return Dual(self.base,self.source,self.feature_id,self.bits,None,tuple(self.s),"nominal full span","positive group lower absent; actual exact/aggregate refinement required",None)
  S=self.S;v=tuple(F(x,S)for x in self.s)
  E=((tuple(F(x,S*S)for x in a),s)for a,s in zip(self.H,v));q=solve(E,self.d,self.W,limb)
  if q is None:raise ArithmeticError("nominal positive Fisher score in range")
  x=sum(a*b for a,b in zip(v,q))
  if x<0:raise ArithmeticError("positive Fisher quadratic")
  # Sufficient positivity of every density 1+centered potential,
  # from actual max per-channel feature and output range.
  R=F(0);n=self.n
  for i,f in enumerate(self.F):
   A=list(q[i*n:(i+1)*n])+([F(0)]if n<256 else[])
   R+=f*(max(A)-min(A))
  U=ceil(F(3,2)*x*(1<<self.bits))+self.err
  if R>1:return Dual(self.base,self.source,self.feature_id,self.bits,None,tuple(self.s),"nominal full span","positivity not certified by actual feature range; optional source replay if decision-changing",tuple(q),U)
  return Dual(self.base,self.source,self.feature_id,self.bits,U,tuple(self.s),"all real coefficients on offered causal feature span","proper dual witness and actual DGR enclosure debit",tuple(q))

def dual_screen(D,goal,min_extra_bytes):
 if D.upper is None:return "unknown"
 return "exclude-entire-offered-linear-readout"if D.upper-8*min_extra_bytes*(1<<D.bits)<=goal else"defer-or-fit-actual-offer"


def collect_moments(f,R,docs,W,*,prob_bits,tick_bits,records,dense=None,group_provider=None):
 """Actual filter feature-state full offered readout span. Sparse
 query union once, optional real native positive complement packet.
 group_provider(q,O) is a trusted actual pre-byte aggregate mask
 API on same DGR reference, not a replacement probability.
 """
 check_docs(docs)
 Q=Query(R,W,dense=dense);M=Moments(R.cp,docs,f.feature_wire(),f.state_values,f.outputs,prob_bits,tick_bits,W,records,sum(map(len,docs)))
 try:
  for raw in docs:
   Q.reset();S=f.zero()
   for y in raw:
    P=Q.pairs(set(f.inputs)|set(f.outputs))
    b=None if group_provider is None or len(f.outputs)==256 else group_provider(Q,f.outputs)
    M.add(S,y,P,b);x=Q.quant(P,y,f.inputs,f.M);S=f.advance(S,x);Q.update(y)
  M.seal()
 except (Refused,MemoryError,RecursionError):pass
 return M

def certify_positive(D,M,f,R,docs,W,*,goal,min_extra_bytes,dense=None,group_provider=None):
 """One optional actual repeated causal pass ONLY if positivity
 refinement could certify the actual paid rejection. Candidate
 upper alone is NOT a pruning bound before this pass."""
 if D.upper is not None:return D
 if D.witness is None or D.candidate_upper is None or D.candidate_upper-8*min_extra_bytes*(1<<D.bits)>goal:return D
 check_docs(docs)
 if M.source is not docs or D.source is not docs or D.base!=R.cp or M.base!=R.cp or D.feature_id!=f.feature_wire()or M.feature_id!=D.feature_id or M.O!=f.outputs or M.m!=f.state_values or M.d!=len(D.witness)or M.bits!=D.bits or not M.complete:raise ValueError("same actual source/feature receipt")
 Q=Query(R,W,dense=dense);n=M.n;N=0;q=D.witness;defect=[F(0)]*M.d;quad=F(0);err=0
 try:
  for raw in docs:
   Q.reset();S=f.zero()
   for y in raw:
    P=Q.pairs(set(f.inputs)|set(f.outputs));z=None if group_provider is None or n==256 else group_provider(Q,f.outputs)
    a,b=groups(P,f.outputs,M.S,z);l=tuple(max(1,x)for x in a)
    if sum(l)>M.S or any(x>y for x,y in zip(l,b)):return D
    B=nominal(l,b,M.S);V=[sum(x*q[i*n+j]for i,x in enumerate(S))for j in range(n)]+([F(0)]if n<256 else[])
    mean=sum(v*F(w,M.S)for v,w in zip(V,B))
    if any(1+v-mean<0 for v in V):return D
    # Do not assume a second native pass has the identical
    # nominal box endpoints. Check ALL exact aggregate moment
    # constraints and quadratic/debit for THIS actual replay.
    rho=tuple(F(w,M.S)*(1+v-mean)for v,w in zip(V,B))
    for i,x0 in enumerate(S):
     if x0:
      for j,c in enumerate(f.outputs):defect[i*n+j]+=x0*(rho[j]-int(y==c))
    quad+=sum(F(w,M.S)*(v-mean)**2 for w,v in zip(B,V))
    native=[P[c][0]for c in f.outputs]
    if n<256:native.append((a[-1],-M.b)if z is None else z[0])
    U=0
    for w,(v,e)in zip(B,native):
     if not v:return D
     U=max(U,ticks(F(w,v),M.bits)[1]-(M.b+e)*(1<<M.bits))
    err+=U;W.charge(M.d)
    x=Q.quant(P,y,f.inputs,f.M);S=f.advance(S,x);Q.update(y);N+=1
 except (Refused,MemoryError,RecursionError):return D
 if N!=M.expected or any(defect):return D
 U=ceil(F(3,2)*quad*(1<<D.bits))+err
 return Dual(D.base,D.source,D.feature_id,D.bits,U,D.nominal_score,"all real coefficients on offered causal feature span","actual full positivity + exact moment/debit replay",q)

def efficient_score(M,short_coordinates,limb=None):
 """Optional exact B-categorical Fisher tangent projection against
 actual nuisance/short-control coordinates. Not a nonlinear
 global short-model optimum or population significance."""
 if not M.complete or not M.low:raise ValueError("actual complete nominal moments")
 A=tuple(sorted(set(short_coordinates)));D=M.d;B=tuple(i for i in range(D)if i not in A)
 if any(i<0 or i>=D for i in A):raise ValueError("actual nuisance coordinate IDs")
 if not A:return tuple((i,F(M.s[i],M.S))for i in B)
 s=tuple(F(v,M.S)for v in M.s);h=lambda i,j:F(M.H[i][j],M.S*M.S)
 x=solve(((tuple(h(i,j)for j in A),s[i])for i in A),len(A),M.W,limb)
 if x is None:raise ArithmeticError("nominal nuisance score in range")
 return tuple((i,s[i]-sum(h(i,j)*v for j,v in zip(A,x)))for i in B)

def long_separation(long_score,short_dual,min_short_extra_bytes):
 """Actual same DGR/source/units; short bound covers ALL real
 coefficients in declared stronger short feature span. This is
 source-class separation, not intrinsic non-copy identification."""
 if not long_score.complete or short_dual.upper is None or long_score.source is not short_dual.source or long_score.base!=short_dual.base or long_score.bits!=short_dual.bits:return "unresolved"
 U=short_dual.upper-8*min_short_extra_bytes*(1<<short_dual.bits)
 return "strict-paid-vs-declared-short-control"if long_score.lo>U else"not-certified"


def same_law_profiles(P,filters):
 """One actual causal profile suffices for exact same readout matrix,
 recurrence and quantization. Reprice each actual code/layout;
 no repeated source traversal for a mere representation change."""
 return tuple(replace(P,filter=f)for f in filters if f.semantic()==P.filter.semantic())
