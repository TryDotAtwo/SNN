"""Exact repeated-use viability coordinate for normalized WCA semantic
heads. Positive marked integer occurrence polynomials, one common
unpriced convex discrete optimizer and actual canonical code plateaus.
No corpus; optional whole raw positive oracle from shared scorer."""
from weighted_composition_chart import Weighted,WeightedRules,canonical_weight
from binary_composition_learning import normalize
from fractions import Fraction as F
from math import lcm,comb
from collections import Counter,defaultdict
from time import perf_counter
from bcd_rows import cmp
from certified_log_accumulation import canonical
from big_factor_log_intervals import bounded
from ctw_mdl import Refuse

class MarkedBank:
 def __init__(self,W,D,pair,*,deadline=float('inf'),record_cap=None,product_cap=None,query_budget=None):
  self.W=W;self.pair=tuple(pair);self.old=W.exponents.get(self.pair,0);self.C=len(W.model.symbols);self.deadline=deadline;self.records=record_cap;self.cap=product_cap;R=self.R=WeightedRules(W);a,b=self.pair
  if not 0<=a<self.C or not 0<=b<self.C:raise ValueError('WCA pair')
  sigma=1<<(self.old-R.lo);q=tuple(F(R.Q//R.s0)*x*sigma for x in W.model.law(a,b))
  if any(x.denominator!=1 for x in q):raise AssertionError('marked integer rule')
  self.target=tuple(map(int,q));self.cache={};self.bank={};self.log=Counter()
  W0={w for d in D for w,n in d};S=set()
  for w in W0:
   if perf_counter()>=deadline:raise Refuse('marked plan deadline')
   for i in range(len(w)):
    for j in range(i+1,len(w)+1):S.add(w[i:j])
  direct=sum(comb(len(w)+1,3)for w in W0);upper=sum(sum(i*(len(w)-i)for i in range(1,len(w)))for w in S);payload=self.C*(sum(len(w)for w in S)+sum(max(len(w)for w,n in d)for d in D));evalwork=sum(max(len(w)for w,n in d)*self.C for d in D)
  rowwork=self.C+sum(1 if x[3] is None or x[3][0]==0 else self.C for x in R.rows);self.plan=dict(words=len(W0),subwords=len(S),direct_named_splits=direct,marked_upper_products=upper,coefficient_record_upper=payload,evaluation_cells_upper=evalwork,query_budget=query_budget,direct_product_work=rowwork,marked_product_work=rowwork+2*self.C)
  # Actual named arithmetic proxy only. If caller just needs scores,
  # choose direct when bank cannot plausibly amortize. For a new exact
  # occurrence/convexity certificate caller may explicitly omit Q.
  if record_cap is not None and payload>record_cap:raise Refuse('marked coefficient record preflight')
  if query_budget is not None and upper*(rowwork+2*self.C)+query_budget*evalwork>=query_budget*max(1,direct*rowwork):raise Refuse('ordinary exact chart replay named work no worse')
  for d in D:
   if not d or len({len(w)for w,n in d})!=1 or any(n<=0 for w,n in d):raise ValueError('same-length positive descriptor')
   B=defaultdict(lambda:[0]*self.C)
   for w,n in d:
    for k,v in self.word(w).items():
     for y,x in enumerate(v):B[k][y]+=n*x
   self.bank[d]=tuple((k,tuple(v))for k,v in sorted(B.items())if any(v));self.log['coeff_cells']+=len(self.bank[d])*self.C
  self.cache.clear()
 def word(self,w):
  if w in self.cache:self.log['subword_hits']+=1;return self.cache[w]
  if perf_counter()>=self.deadline:raise Refuse('marked coefficient deadline')
  C=self.C;R=self.R;a,b=self.pair
  if len(w)==1:
   x=w[0];P={0:tuple(R.d*int(x==i)for i in range(C))if 0<=x<C else tuple(R.B)}
  else:
   P=defaultdict(lambda:[0]*C)
   for j in range(1,len(w)):
    A=self.word(w[:j]);B=self.word(w[j:])
    for d,X in A.items():
     for e,Y in B.items():
      if self.cap is not None and self.log['marked_products']>=self.cap:raise Refuse('marked convolution product cap')
      Z=[0]*C;R.add_product(Z,X,Y);f=X[a]*Y[b];u=P[d+e];v=P[d+e+1]if f else None
      for k,z in enumerate(Z):
       t=f*self.target[k];assert t<=z;u[k]+=z-t
       if f:v[k]+=t
      self.log['marked_products']+=1
   P={k:tuple(v)for k,v in P.items()if any(v)}
  self.cache[w]=P;self.log['coeff_cells']+=len(P)*C
  if self.records is not None and self.log['coeff_cells']>self.records:raise Refuse('marked coefficient cells')
  return P
 def laws(self,v):
  # exact dyadic replacement, even when common native scaling shifts
  d=v-self.old;P={}
  for key,A in self.bank.items():
   E=max(k for k,x in A);z=[0]*self.C
   for k,u in A:
    s=(d*k)if d>=0 else (-d)*(E-k)
    for y,x in enumerate(u):z[y]+=x<<s
   P[key]=normalize(z)
  return P
 def sum_poly(self,d,Y=None):
  return tuple((k,sum(v)if Y is None else sum(v[y]for y in Y))for k,v in self.bank[d])
 def total(self,d,v):
  A=self.sum_poly(d);E=max(k for k,z in A);u=v-self.old
  if u>=0:return sum(z<<(u*k)for k,z in A),0
  return sum(z<<((-u)*(E-k))for k,z in A),u*E

def gauge_plateaus(W,p,L,H):
 """Every exact-width WCA viability field plateau after least-code
 common integer gauge. Vary one pair value v in declared integer box.
 Actual SMP1 head field length is a monotone function of WCA bytes."""
 if type(L)!=int or type(H)!=int or L>H:raise ValueError('integer viability range')
 C=len(W.model.symbols);E=tuple(set(W.exponents.get((a,b),0)for a in range(C)for b in range(C)if(a,b)!=p));E=E or (0,)
 span=max(max(E),H)-min(min(E),L);T={0,1};x=64
 while x<=span:T.update((x,-x));x*=128
 B={L,H+1}
 # Constant shifts: threshold - fixed exponent, variable v+s crosses
 # threshold. Variable shifts: threshold-v, fixed shifted value falls
 # from threshold to threshold-1 at E+tau-rho+1. Zero/one starts
 # include feasibility endpoints of the admissible gauge interval.
 for e in E:
  for a in T:
   for b in T:
    for v in (e-a+b,e+a-b+1):
     if L<v<=H:B.add(v)
 V=sorted(B);return tuple((a,b-1)for a,b in zip(V,V[1:]))

def changed(W,p,v):
 E=dict(W.exponents)
 if v:E[p]=v
 else:E.pop(p,None)
 X=canonical_weight(Weighted(W.model,E));assert Weighted.read(X.wire()).wire()==X.wire();return X

class Aux:
 def __init__(self,B,D):
  self.B=B;C={d:tuple(F(x)for x in v)for d,v in D.items()if sum(v)};S=lcm(*(x.denominator for v in C.values()for x in v));self.M={};expected=F(0)
  for d,row in C.items():
   v=tuple(int(x*S)for x in row);self.M[d]=sum(v);A=B.bank[d]
   for y,c in enumerate(v):
    if not c:continue
    a=sum(x[y]for k,x in A);u=sum(k*x[y]for k,x in A)
    if not a:raise ValueError('conditioned positive WCA target')
    expected+=F(c*u,a)
  self.d=expected.denominator;self.C=expected.numerator;self.scale=S*self.d
 def delta(self,a,b,fee=0):
  R=Counter({2:-self.C*(b-a)+8*fee*self.scale})
  for d,m in self.M.items():
   x,ex=self.B.total(d,a);y,ey=self.B.total(d,b);c=m*self.d;R[y]+=c;R[x]-=c;R[2]+=c*(ey-ex)
  return canonical(R.items())

def optimize_aux(B,D,L,H,wire_builder,*,deadline=float('inf'),comparison_cap=None,tolerance=F(1,32)):
 """Exact fixed-posterior all-value one-pair viability optimum over
 declared exponent domain and actual gauge code. Not raw marginal."""
 if not L<=B.old<=H:raise ValueError('include incumbent')
 A=Aux(B,D);W=B.W;p=B.pair;P=gauge_plateaus(W,p,L,H);a,b=L,H;N=0;complete=True
 def compare(x,y):
  nonlocal N
  if perf_counter()>=deadline or comparison_cap is not None and N>=comparison_cap:raise Refuse('exact coordinate comparison cap')
  N+=1;return cmp(x,y)
 try:
  while a<b:
   m=(a+b)//2;z=compare(A.delta(m,m+1),())
   if z>=0:b=m
   else:a=m+1
 except Refuse:complete=False
 root=a;old=wire_builder(W);best=((),B.old,W);seen=0
 for l,h in P:
  v=min(h,max(l,root))
  if perf_counter()>=deadline:complete=False;break
  X=changed(W,p,v);fee=len(wire_builder(X))-len(old);Z=A.delta(B.old,v,fee)
  try:z=compare(Z,best[0])
  except Refuse:complete=False;break
  seen+=1
  if z<0:best=(Z,v,X)
 u,v,_=bounded(best[0],A.scale*F(tolerance));return best[2],best[1],dict(complete=complete and seen==len(P),unpriced_first_min=root,plateaus=len(P),plateaus_scored=seen,comparisons=N,scaled_positive_expected_uses=str(F(A.C,A.scale)),paid_aux_gain_bits=[str(-v/A.scale),str(-u/A.scale)],bank=B.plan,bank_actual=dict(B.log),scope='conditional normalized latent complete-data auxiliary only')
def derivative_order(B,d,Y):
 """Sign of exact polynomial derivative numerator. All coefficients
 same sign sufficient; mixed signs unresolved, not false monotonicity."""
 a=dict(B.sum_poly(d,Y));z=dict(B.sum_poly(d));R=Counter()
 for i in z:
  for j in z:
   if i>j:R[i+j-1]+=(i-j)*(a.get(i,0)*z[j]-a.get(j,0)*z[i])
 s={int(x>0)-int(x<0)for x in R.values()if x};return next(iter(s))if len(s)==1 else(0 if not s else None)
def monotonicity(B,O):
 s=set();checks=0
 for i,G,N,T in O.rows:
  for k,Y in T:
   for d,n in G:
    z=derivative_order(B,d,Y);checks+=1
    if z is None:return None,checks
    if z:s.add(z)
    if len(s)>1:return None,checks
 return next(iter(s))if s else 0,checks
def ratio_bounds(B,d,Y,L,H):
 a=dict(B.sum_poly(d,Y));z=dict(B.sum_poly(d));sg=derivative_order(B,d,Y);A=F(2)**(L-B.old);D=F(2)**(H-B.old)
 def q(x):return sum(v*x**k for k,v in a.items())/sum(v*x**k for k,v in z.items())
 if sg is not None:
  u,v=q(A),q(D);return min(u,v),max(u,v)
 R=[F(a.get(k,0),v)for k,v in z.items()if v];u=sum(v*A**k for k,v in a.items())/sum(v*D**k for k,v in z.items());v=sum(v*D**k for k,v in a.items())/sum(v*A**k for k,v in z.items());return max(min(R),u),min(max(R),v)
def upper_table(B,O,L,H):
 """A lawful-input upper table when all relaxed matched masses per
 onset sum<=1 (actual single-match NSL). Otherwise use a relaxed graph
 oracle; this proper-only native interface refuses, never underbounds."""
 from raw_semantic_launch import wire
 R=[]
 for i,G,N,T in O.rows:
  Q={k:sum(n*ratio_bounds(B,d,Y,L,H)[1]for d,n in G)/N for k,Y in T}
  if sum(Q.values())>1:raise Refuse('relaxed matching masses need general positive graph oracle')
  R.append((i,Q))
 return wire(R)

def optimize_raw(B,O,session,gate,L,H,wire_builder,base_bytes,*,deadline=float('inf'),node_cap=None,old_score=None,proposal_v=None):
 """Exact full observed raw all-use coordinate over actual fixed-gate
 NSL1/D WCA ABI. Monotone coefficient certificate or positive raw
 interval B&B. Unresolved resource/cmp overlap never called optimum."""
 from causal_gate_native import dyadcmp,log_interval
 from semantic_raw_training import scored
 from functools import cmp_to_key
 if not L<=B.old<=H:raise ValueError('include incumbent')
 W=B.W;p=B.pair;old=wire_builder(W);t=perf_counter();P=gauge_plateaus(W,p,L,H);sg,checks=monotonicity(B,O);history=[];work=Counter();unknown=[];pending=[];evaluated={}
 def fee_score(R,w):
  z=scored(R);k=8*len(w);return (z['lo_m'],z['lo_e']-k),(z['hi_m'],z['hi_e']-k)
 prior=old_score if old_score is not None else session.score(O.table(B.laws(B.old)),*gate,len(old)-base_bytes,max(0,deadline-perf_counter()))
 best=[B.old,W,old,prior,fee_score(prior,old)];evaluated[B.old]=best[:]
 def can():
  return perf_counter()<deadline and(node_cap is None or work['native_scores']<node_cap)
 def actual(v):
  if v in evaluated:return evaluated[v]
  if not can():raise Refuse('full raw coordinate score budget')
  X=changed(W,p,v);w=wire_builder(X);R=session.score(O.table(B.laws(v)),*gate,len(w)-base_bytes,max(0,deadline-perf_counter()));work['native_scores']+=1;work['actual_scores']+=1
  Q=[v,X,w,R,fee_score(R,w)];evaluated[v]=Q;take=dyadcmp(Q[4][0],best[4][1])>0
  if take:best[:]=Q
  history.append(dict(kind='actual',value=v,bytes=len(w),strict_vs_current=take,score=R))
  return Q
 def upper(l,h):
  if not can():raise Refuse('positive raw coordinate bound budget')
  w=wire_builder(changed(W,p,l));R=session.score(upper_table(B,O,l,h),*gate,len(w)-base_bytes,max(0,deadline-perf_counter()));work['native_scores']+=1;work['box_scores']+=1
  a,b=fee_score(R,w);history.append(dict(kind='upper',box=[l,h],bytes=len(w),upper=b));return b
 if proposal_v is not None and L<=proposal_v<=H:
  try:actual(proposal_v)
  except (Refuse,RuntimeError):unknown.append((proposal_v,proposal_v))
 if sg is not None:
  V=[(h if sg>0 else l)for l,h in P]
  if not sg:
   # All matching arc laws constant. Cheapest actual physical endpoint
   # suffices, still make one full native replay before acceptance.
   V=[min(V,key=lambda v:(len(wire_builder(changed(W,p,v))),v))]
  for v in V:
   try:actual(v)
   except (Refuse,RuntimeError):unknown.append((v,v))
 else:
  # Positive arc envelopes are valid even with latent path switching.
  # Initial plateau boxes partition every representable integer value.
  for l,h in P:
   if l==h:
    try:actual(l)
    except (Refuse,RuntimeError):unknown.append((l,h))
   else:
    try:u=upper(l,h)
    except (Refuse,RuntimeError):unknown.append((l,h));continue
    if dyadcmp(u,best[4][0])>0:pending.append((l,h,u))
    else:work['pruned_boxes']+=1
  def order(a,b):return dyadcmp(a[2],b[2])
  while pending and can():
   j=max(range(len(pending)),key=cmp_to_key(lambda i,j:order(pending[i],pending[j])));l,h,u=pending.pop(j)
   if dyadcmp(u,best[4][0])<=0:work['pruned_boxes']+=1;continue
   if l==h:
    try:actual(l)
    except (Refuse,RuntimeError):pending.append((l,h,u));break
    continue
   m=(l+h)//2
   for a,b in ((l,m),(m+1,h)):
    if a==b:
     try:actual(a)
     except (Refuse,RuntimeError):pending.append((a,b,u))
    else:
     try:x=upper(a,b)
     except (Refuse,RuntimeError):pending.append((a,b,u));continue
     if dyadcmp(x,best[4][0])>0:pending.append((a,b,x))
     else:work['pruned_boxes']+=1
 # Any evaluated rival with overlapping exact intervals is unresolved
 # unless byte-identical actual checkpoint (same raw law); strict best
 # may still be accepted, but no fabricated global certificate.
 unresolved=[]
 for v,Q in evaluated.items():
  if Q[2]!=best[2]and dyadcmp(Q[4][1],best[4][0])>0:unresolved.append(v)
 pending=[q for q in pending if dyadcmp(q[2],best[4][0])>0]
 high=best[4][1]
 for q in pending:
  if dyadcmp(q[2],high)>0:high=q[2]
 for Q in evaluated.values():
  if dyadcmp(Q[4][1],high)>0:high=Q[4][1]
 a,b=log_interval(scored(prior));c,d=log_interval(scored(best[3]));fee=8*(len(best[2])-len(old));return best[1],best[0],best[2],dict(scope='one fixed viability coordinate/full sparse raw likelihood/actual gauge code',monotone=sg,monotone_checks=checks,complete=not pending and not unknown and not unresolved,accepted=best[2]!=old,paid_gain_bits=[str(c-b-fee),str(d-a-fee)],global_paid_upper_dyadic=None if unknown else high,unknown_boxes=unknown,pending=len(pending),unresolved_rivals=unresolved,work=dict(work),history=history,seconds=perf_counter()-t)
