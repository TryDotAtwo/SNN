"""Exact shared binary success masks on root WSC1. Positive support-set
polynomial (idempotent OR), sparse vs dense zeta split selected by actual
work/records; signed fallback-aware interval bounds and real codec.
No raw data access. Fixed full WCA law per compilation."""
from weighted_success_composition import WSC,WSCChart
from weighted_composition_chart import WeightedRules
from binary_composition_learning import uv
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import lcm
from time import perf_counter
from ctw_mdl import Refuse
from bcd_rows import cmp,join
from certified_log_accumulation import canonical
from big_factor_log_intervals import bounded
from functools import cmp_to_key

def ul(n):return len(uv(n))
def all_pairs(C):return tuple((a,b)for a in range(C)for b in range(C))
def allowed_model(W,G):
 C=len(W.model.symbols);V=[]
 for d in(0,1):
  base=tuple(range(C))if d else ();R={p:tuple(sorted(G.get(p,())))for p in all_pairs(C)if tuple(sorted(G.get(p,())))!=base};V.append(WSC(W,d,R))
 X=min(V,key=lambda M:(len(M.wire()),M.wire()));assert WSC.read(X.wire()).wire()==X.wire();return X
def install(X,cells,bits):
 C=len(X.W.model.symbols);R={p:set(X.get(p))for p in all_pairs(C)}
 for i,(a,b,c)in enumerate(cells):
  if bits>>i&1:R[a,b].add(c)
  else:R[a,b].discard(c)
 return allowed_model(X.W,R)
def initial_bits(X,cells):return sum((1<<i)for i,(a,b,c)in enumerate(cells)if c in X.get((a,b)))
def code_lower(X,cells,L,H):
 """Exact minimum WSC head bytes over this independent Boolean box,
 including the actual optimal choice of global default. No expectation
 of code saving or assumed fixed bitset."""
 if L&~H or not 0<=L<=H<1<<len(cells):raise ValueError('support cost box')
 C=len(X.W.model.symbols);R={p:set(X.get(p))for p in all_pairs(C)};P={p:z.copy()for p,z in R.items()}
 for i,(a,b,c)in enumerate(cells):
  if L>>i&1:R[a,b].add(c)
  else:R[a,b].discard(c)
  if H>>i&1:P[a,b].add(c)
  else:P[a,b].discard(c)
 w=X.W.wire();header=4+ul(len(w))+len(w)+1;best=None
 for d in(0,1):
  base=set(range(C))if d else set();n=fees=0
  for p in R:
   a,b=R[p],P[p]
   if a<=base<=b:continue
   n+=1;k=p[0]*C+p[1];fees+=ul(k)+min(1+ul(len(a))+sum(ul(c)for c in a),1+(C+7)//8)
  q=header+ul(n)+fees;best=q if best is None else min(best,q)
 return best

class SupportBank:
 def __init__(self,X,D,cells,*,deadline=float('inf'),record_cap=None,product_cap=None,dense_cell_cap=0):
  self.X=X;self.C=C=len(X.W.model.symbols);self.cells=tuple(cells);self.B=len(cells);self.Q=1<<self.B;self.deadline=deadline;self.cap=record_cap;self.product_cap=product_cap;self.dense=dense_cell_cap;self.log=Counter();self.cache={};self.bank={};self.full={};R=self.R=WeightedRules(X.W)
  if len(set(cells))!=len(cells)or any(len(p)!=3 or any(type(x)!=int or not 0<=x<C for x in p)for p in cells):raise ValueError('editable WSC rule cells')
  J={p:1<<i for i,p in enumerate(cells)};self.rows=[]
  for a,b in all_pairs(C):
   T=[];sigma=1<<(X.W.exponents.get((a,b),0)-R.lo)
   for c,q in enumerate(X.W.model.law(a,b)):
    bit=J.get((a,b,c),0)
    if not bit and c not in X.get((a,b)):continue
    v=F(R.Q//R.s0)*q*sigma
    if v.denominator!=1:raise AssertionError('integer success rule')
    if v:T.append((c,int(v),bit))
   if T:self.rows.append((a,b,tuple(T)))
  self.nnz=sum(len(t)for a,b,t in self.rows);words=tuple(sorted({w for d in D for w,n in d}));F0={}
  for w in words:
   if perf_counter()>=deadline:raise Refuse('full denominator prep deadline')
   F0[w]=sum(R.word(w));self.word(w)
  for d in D:
   if not d or len({len(w)for w,n in d})!=1 or any(n<=0 for w,n in d):raise ValueError('positive same-length descriptor')
   Z=sum(n*F0[w]for w,n in d);P={}
   for w,n in d:
    for m,v in self.cache[w].items():
     a=self.get(P,m)
     for c,q in enumerate(v):a[c]+=n*q
   self.bank[d]=tuple((m,tuple(a))for m,a in sorted(P.items())if any(a));self.full[d]=Z;self.log['coefficient_cells']+=len(P)*C
   assert sum(sum(v)for m,v in self.bank[d])<=Z
   if self.cap is not None and self.log['coefficient_cells']>self.cap:raise Refuse('support records')
  self.cache.clear()
 def get(self,D,m):
  if m not in D:
   if self.cap is not None and self.log['coefficient_cells']+(len(D)+1)*self.C>self.cap:raise Refuse('support record cap')
   D[m]=[0]*self.C
  return D[m]
 def budget(self,n=1):
  if self.product_cap is not None and self.log['rule_products']+n>self.product_cap:raise Refuse('support product cap')
  self.log['rule_products']+=n
 def split(self,A,B):
  C=self.C;Q=self.Q;P={};sp=len(A)*len(B)*self.nnz;dense=Q*self.nnz+3*self.B*Q*C
  if 3*Q*C<=self.dense and dense<sp:
   self.log['dense_splits']+=1;X=[[0]*C for _ in range(Q)];Y=[[0]*C for _ in range(Q)];Z=[[0]*C for _ in range(Q)]
   for k,a in A.items():X[k]=list(a)
   for k,a in B.items():Y[k]=list(a)
   for j in range(self.B):
    bit=1<<j
    for k in range(Q):
     if k&bit:
      for c in range(C):X[k][c]+=X[k^bit][c];Y[k][c]+=Y[k^bit][c]
   for k in range(Q):
    if perf_counter()>=self.deadline:raise Refuse('dense support deadline')
    a,b=X[k],Y[k];v=Z[k]
    for i,j,T in self.rows:
     n=a[i]*b[j]
     if n:
      for z,t,m in T:
       if not m or k&m:self.budget();v[z]+=n*t
   for j in range(self.B):
    bit=1<<j
    for k in range(Q):
     if k&bit:
      for c in range(C):Z[k][c]-=Z[k^bit][c]
   for k,v in enumerate(Z):
    if min(v)<0:raise AssertionError('exact positive Mobius inverse')
    if any(v):self.get(P,k)[:]=v
   self.log['zeta_scalar_updates']+=3*self.B*(Q//2)*C
   return P
  self.log['sparse_splits']+=1
  for m,A0 in A.items():
   for n,B0 in B.items():
    if perf_counter()>=self.deadline:raise Refuse('sparse support deadline')
    k=m|n
    for a,b,T in self.rows:
     q=A0[a]*B0[b]
     if q:
      for c,t,bit in T:self.budget();self.get(P,k|bit)[c]+=q*t
  return P
 def word(self,w):
  if w in self.cache:self.log['subword_hits']+=1;return self.cache[w]
  if perf_counter()>=self.deadline:raise Refuse('support chart deadline')
  C=self.C
  if len(w)==1:
   x=w[0];P={0:tuple(self.R.d*int(c==x)for c in range(C))if 0<=x<C else tuple(self.R.B)}
  else:
   T={}
   for j in range(1,len(w)):
    A,B=self.word(w[:j]),self.word(w[j:]);R=self.split(A,B)
    for k,v in R.items():
     z=self.get(T,k)
     for c,x in enumerate(v):z[c]+=x
   P={k:tuple(v)for k,v in T.items()if any(v)}
  self.cache[w]=P;self.log['coefficient_cells']+=len(P)*C
  if self.cap is not None and self.log['coefficient_cells']>self.cap:raise Refuse('support record cap')
  return P
 def laws(self,bits):
  if not 0<=bits<self.Q:raise ValueError('support assignment')
  P={};b=self.X.W.model.base
  for d,V in self.bank.items():
   Z=self.full[d];z=[0]*self.C
   for m,v in V:
    if not m&~bits:
     for y,x in enumerate(v):z[y]+=x
   S=tuple(F(x,Z)for x in z);s=sum(S);q=tuple(x+(1-s)*v for x,v in zip(S,b));assert sum(q)==1;P[d]=(q,s,S)
  return P
 def bound(self,d,Y,L,H):
  """Exact signed optional-coefficient box upper/lower for matching
  label-set event. Full partition fixed, successful fallback explicit."""
  if L&~H or H>=self.Q:raise ValueError('Boolean box')
  Z=self.full[d];b=sum(self.X.W.model.base[y]for y in Y);lo=hi=b
  for m,v in self.bank[d]:
   h=F(sum(v[y]for y in Y)-b*sum(v),Z)
   if not m&~L:lo+=h;hi+=h
   elif not m&~H:lo+=min(F(0),h);hi+=max(F(0),h)
  return max(F(0),lo),min(F(1),hi)
def raw_upper_table(B,O,L,H):
 from raw_semantic_launch import wire
 R=[]
 for i,G,N,T in O.rows:
  Q={k:sum(n*B.bound(d,Y,L,H)[1]for d,n in G)/N for k,Y in T}
  if sum(Q.values())>1:raise Refuse('independent arc bounds need relaxed graph interface')
  R.append((i,Q))
 return wire(R)

def optimize(B,D,*,deadline=float('inf'),node_cap=None,fee_map=lambda n:n):
 """Exact independent observed-label product on declared editable
 support block; full raw renewal needs caller's native oracle instead.
 fee_map is actual monotone framing size function of WSC head bytes."""
 X=B.X;D={d:tuple(F(x)for x in v)for d,v in D.items()if sum(v)};S=lcm(*(x.denominator for v in D.values()for x in v));C={d:tuple(int(x*S)for x in v)for d,v in D.items()};oldbits=initial_bits(X,B.cells);old=X.wire();oldfee=fee_map(len(old));L=Counter()
 def score(Q,fee):
  R=Counter({2:-8*S*fee})
  for d,v in C.items():
   for y,c in enumerate(v):
    if not c:continue
    p=Q(d,y)
    if not p:return None
    R[p.numerator]+=c;R[p.denominator]-=c
  return canonical(R.items())
 def at(bits):
  Y=install(X,B.cells,bits);P=B.laws(bits)
  return score(lambda d,y:P[d][0][y],fee_map(len(Y.wire()))),Y
 oldP=B.laws(oldbits);initial=score(lambda d,y:oldP[d][0][y],oldfee)
 if initial is None:raise ValueError('positive observed incumbent required')
 best=at(oldbits);chosen=oldbits;assert cmp(best[0],initial)>=0
 def upper(l,h):
  return score(lambda d,y:B.bound(d,(y,),l,h)[1],fee_map(code_lower(X,B.cells,l,h)))
 # Global potential only chooses branch order (no exclusion).
 impact=[F(0)]*B.B
 for d,V in getattr(B,'bank',{}).items():
  if d not in C:continue
  b=X.W.model.base;Z=B.full[d]
  for m,v in V:
   q=sum(c*abs(F(v[y])-b[y]*sum(v))for y,c in enumerate(C[d]))/Z
   while m:
    v=m&-m;impact[v.bit_length()-1]+=q;m-=v
 try:U=upper(0,B.Q-1)
 except Refuse:U=score(lambda d,y:F(1),fee_map(code_lower(X,B.cells,0,B.Q-1)))
 Q=[(0,B.Q-1,U)]
 while Q and perf_counter()<deadline and(node_cap is None or L['nodes']<node_cap):
  j=max(range(len(Q)),key=cmp_to_key(lambda i,j:cmp(Q[i][2],Q[j][2])));l,h,u=Q.pop(j);L['nodes']+=1
  if cmp(u,best[0])<=0:L['pruned']+=1;continue
  if l==h:
   try:a=at(l)
   except Refuse:Q.append((l,h,u));break
   L['actual']+=1
   if cmp(a[0],best[0])>0:best=a;chosen=l
   continue
  v=max((i for i in range(B.B)if(h^l)>>i&1),key=lambda i:(impact[i],-i));m=1<<v
  for a,b in ((l|m,h),(l,h^m)):
   if perf_counter()>=deadline:Q.append((a,b,u));continue
   try:z=upper(a,b)
   except Refuse:Q.append((a,b,u));continue
   if cmp(z,best[0])>0:Q.append((a,b,z))
   else:L['pruned']+=1
 up=best[0]
 for l,h,u in Q:
  if cmp(u,up)>0:up=u
 def delta(a,b):return canonical(a+tuple((n,-c)for n,c in b))
 a,b,_=bounded(delta(best[0],initial),S*F(1,64));u,v,_=bounded(delta(up,initial),S*F(1,64));return best[1],chosen,dict(complete=not Q,pending=len(Q),scope='all assignments on finite declared editable cells; independent end-label product, not full raw renewal',paid_gain=[str(a/S),str(b/S)],global_upper_gain=str(v/S),work=dict(L),support=dict(B.log),actual_bytes=len(best[1].wire()))

class ChartBox:
 """General positive definite/possible success bound if support-set
 polynomial compilation is not cost-justified. Exact ordinary WSC
 chart fallback, no support-set explosion. External native adapter
 may supply the same complete exact q,s,S ABI."""
 def __init__(self,X,D,cells,*,deadline=float('inf'),cache_cap=0,law_oracle=None):
  self.X=X;self.D=D;self.cells=tuple(cells);self.B=len(cells);self.Q=1<<self.B;self.deadline=deadline;self.cache_cap=cache_cap;self.cache={};self.log=Counter();self.oracle=law_oracle
 def laws(self,bits):
  if bits in self.cache:self.log['cache_hits']+=1;return self.cache[bits]
  if perf_counter()>=self.deadline:raise Refuse('definite/possible chart deadline')
  M=install(self.X,self.cells,bits);P=self.oracle(M,self.D,self.deadline)if self.oracle is not None else WSCChart(M).laws(self.D,self.deadline)
  if P is None:raise Refuse('definite/possible chart refusal')
  self.log['chart_evaluations']+=1
  if self.cache_cap:
   if len(self.cache)>=self.cache_cap:self.cache.pop(next(iter(self.cache)))
   self.cache[bits]=P
  return P
 def bound(self,d,Y,L,H):
  _,l,S=self.laws(L)[d];_,h,T=self.laws(H)[d];p=sum(self.X.W.model.base[y]for y in Y);a=sum(S[y]for y in Y);b=sum(T[y]for y in Y)
  # Complement sign matters: success root outside Y decreases event.
  return max(F(0),p+(1-p)*a-p*(h-b)),min(F(1),p+(1-p)*b-p*(l-a))

def optimize_raw(B,O,session,gate,wire_builder,base_bytes,fee_map,*,deadline=float('inf'),node_cap=None,old_score=None,seed_bits=()):
 """All-use binary support edit on one declared block, fixed full WCA
 and fixed gate. Actual shared raw renewal scorer for exact candidates
 and positive enlarged observed semantic arc upper bounds.
 fee_map(head_bytes) must be actual monotone full framing length."""
 from semantic_raw_training import scored
 from causal_gate_native import dyadcmp,log_interval
 X=B.X;oldbits=initial_bits(X,B.cells);old=wire_builder(X);t=perf_counter();work=Counter();history=[];evaluated={}
 def score_table(T,n):
  if perf_counter()>=deadline or node_cap is not None and work['native_scores']>=node_cap:raise Refuse('raw support score budget')
  R=session.score(T,*gate,n-base_bytes,max(0,deadline-perf_counter()));work['native_scores']+=1
  return R
 def pair(R,n):
  z=scored(R);return (z['lo_m'],z['lo_e']-8*n),(z['hi_m'],z['hi_e']-8*n)
 def table(bits):return O.table({d:x[0]for d,x in B.laws(bits).items()})
 prior=old_score if old_score is not None else session.score(table(oldbits),*gate,len(old)-base_bytes,max(0,deadline-perf_counter()));best=[oldbits,X,old,prior,pair(prior,len(old))]
 def point(m):
  if m in evaluated:return evaluated[m]
  Y=install(X,B.cells,m);w=wire_builder(Y);assert len(w)==fee_map(len(Y.wire()))
  # Same installed allowed set and full WCA law; exact prior score
  # reused even if only the canonical default spelling became cheaper.
  R=prior if m==oldbits else score_table(table(m),len(w));a=[m,Y,w,R,pair(R,len(w))];evaluated[m]=a;work['actual_scores']+=int(m!=oldbits)
  take=dyadcmp(a[4][0],best[4][1])>0
  if take:best[:]=a
  history.append(dict(kind='actual',bits=m,bytes=len(w),accepted=take,score=R));return a
 for m in (oldbits,*seed_bits):
  try:point(m)
  except (Refuse,RuntimeError):break
 def upper(l,h,parent=None):
  try:
   n=fee_map(code_lower(X,B.cells,l,h));R=score_table(raw_upper_table(B,O,l,h),n);work['box_scores']+=1;u=pair(R,n)[1]
   if parent is not None and dyadcmp(parent,u)<0:u=parent
   return u
  except (Refuse,RuntimeError):return parent
 Q=[(0,B.Q-1,upper(0,B.Q-1))]
 def cmpbox(a,b):
  if a[2]is None:return int(b[2]is not None)
  if b[2]is None:return -1
  return dyadcmp(a[2],b[2])
 def can():
  return perf_counter()<deadline and(node_cap is None or work['nodes']<node_cap and work['native_scores']<node_cap)
 while Q and can():
  j=max(range(len(Q)),key=cmp_to_key(lambda i,j:cmpbox(Q[i],Q[j])));l,h,u=Q.pop(j);work['nodes']+=1
  if u is not None and dyadcmp(u,best[4][0])<=0:work['pruned']+=1;continue
  if l==h:
   try:point(l)
   except (Refuse,RuntimeError):Q.append((l,h,u));break
   continue
  bit=(h^l)&-(h^l)
  for a,b in ((l|bit,h),(l,h^bit)):
   if a==b:
    try:point(a)
    except (Refuse,RuntimeError):Q.append((a,b,u))
   else:
    z=upper(a,b,u)
    if z is not None and dyadcmp(z,best[4][0])<=0:work['pruned']+=1
    else:Q.append((a,b,z))
 Q=[(l,h,u)for l,h,u in Q if u is None or dyadcmp(u,best[4][0])>0];pending=sum(u is None for l,h,u in Q);over=[m for m,a in evaluated.items()if a[2]!=best[2]and dyadcmp(a[4][1],best[4][0])>0]
 if old!=best[2]and dyadcmp(pair(prior,len(old))[1],best[4][0])>0:over.append('original')
 high=best[4][1]
 for l,h,u in Q:
  if u is not None and dyadcmp(u,high)>0:high=u
 for a in evaluated.values():
  if dyadcmp(a[4][1],high)>0:high=a[4][1]
 a,b=log_interval(scored(prior));c,d=log_interval(scored(best[3]));fee=8*(len(best[2])-len(old));return best[1],best[0],best[2],dict(scope='exact full raw shared mask-coordinate block, fixed WCA and gate',complete=not Q and not over,accepted=best[2]!=old,paid_gain_bits=[str(c-b-fee),str(d-a-fee)],pending=len(Q),unknown_upper_boxes=pending,unresolved_rivals=over,global_paid_upper_dyadic=None if pending else high,work=dict(work),history=history,seconds=perf_counter()-t)
