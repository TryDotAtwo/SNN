"""True raw-posterior semantic head update for SMP1 shared PPM/COPY.
Caller supplies frozen causal onset descriptors and native renewal
branch responsibilities. No corpus/data loader or model-specific mask.
Positive whole raw directed score is the only acceptance authority."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import perf_counter
from math import isfinite
import numpy as np
from weighted_composition_chart import Weighted,WeightedRules,canonical_weight
from binary_composition_learning import Model
from grouped_composition_learner import propose_rows
from raw_semantic_launch import wire
from causal_gate_aux import Stats,best_row
from causal_gate_native import strict_sign,log_interval
from ctw_mdl import Refuse

class Onsets:
 def __init__(self,raw,Z,A):
  # Exact same ABI as raw_semantic_launch.launch_rows. Active onset
  # survives even when no output spelling matches this observed raw.
  if not A or any(not w for w in A)or len(set(A))!=len(A):raise ValueError('proper unique positive spellings')
  D=defaultdict(Counter);self.C=len(A)
  for i,d,f in Z:
   if type(i)!=int or not 0<=i<len(raw):raise ValueError('observed onset')
   D[i][d]+=1
  V=[];self.descriptors={d:tuple([1]*len(A))for c in D.values()for d in c};self.nnz=0
  for i,G in sorted(D.items()):
   Y=defaultdict(list)
   for y,w in enumerate(A):
    k=min(len(w),len(raw)-i)
    if k and raw[i:i+k]==w[:k]:Y[(k,int(k<len(w)))].append(y)
   T=tuple((k,tuple(v))for k,v in sorted(Y.items()));V.append((i,tuple(G.items()),sum(G.values()),T));self.nnz+=len(T)
  self.rows=tuple(V);self.N=len(V)
 def laws(self,W,deadline=float('inf')):
  P=WeightedRules(W).laws(self.descriptors,deadline)
  if P is None:raise Refuse('full normalized WCA law deadline')
  return P
 def table(self,P):
  R=[]
  for i,G,N,T in self.rows:
   Q={}
   for k,Y in T:
    q=sum(n*sum(P[d][y]for y in Y)for d,n in G)/N
    if q<=0:raise ValueError('positive WCA observed spelling support')
    Q[k]=q
   if sum(Q.values())>1:raise ValueError('proper semantic spelling mass')
   R.append((i,Q))
  return wire(R)
 def split(self,P,ordinary,semantic,*,exact=False):
  """Native posterior vector ordered by NSL1 rows and sorted (k,c)
  arcs. Ordinary and semantic responsibilities include full boundary
  reach probability; they do NOT each sum to one at an onset."""
  if len(ordinary)!=self.N or len(semantic)!=self.nnz:raise ValueError('NSL1 posterior ABI')
  conv=lambda x:F(x)if exact else float(x)
  old=[conv(x)for x in ordinary];q=[conv(x)for x in semantic]
  if any(x<0 or not isfinite(float(x))for x in old+q):raise ValueError('conditioned branch masses')
  D=defaultdict(lambda:[F(0) if exact else 0. for _ in range(self.C)]);p=0
  for i,G,N,T in self.rows:
   for k,Y in T:
    R=q[p];p+=1
    if not R:continue
    # Latent uniform descriptor occurrence then proper q_d(y).
    # The common 1/N cancels in conditional matching-arc split.
    Z=sum(n*sum(P[d][y]for y in Y)for d,n in G)
    if Z<=0:raise ValueError('posterior on empty spelling support')
    for d,n in G:
     for y in Y:
      f=F(n)*P[d][y]/Z;D[d][y]+=R*(f if exact else float(f))
  total=sum(sum(v)for v in D.values());z=sum(q)
  if exact and total!=z:raise AssertionError('exact descriptor responsibility conservation')
  return dict(D),sum(old),z,dict(onsets=self.N,semantic_arcs=self.nnz,descriptors=len(D),posterior_semantic_launches=float(z),descriptor_mass=float(total),fp_mass_error=float(total-z),exact_split=exact)
def normalized_adjoint(W,D,deadline=float('inf')):
 """Signed derivative of sum_d,y C_dy log q_d(y) with q=A/sum A.
 NOT the prior target-surrogate reserve formula. Same-length WCA
 normalizer; common viability shift cancels all derivation scales."""
 M=W.model;C=len(M.symbols);R=np.array([[list(map(float,M.law(a,b)))for b in range(C)]for a in range(C)])
 top=max(0,*W.exponents.values())if W.exponents else 0;V=np.ones((C,C))*2.**(-top)
 for (a,b),e in W.exponents.items():V[a,b]=2.**(e-top)
 T=R*V[:,:,None];Ft=T.reshape(C*C,C);B=np.asarray(M.base,dtype=float);I={};seed={};ops=0;words=tuple(sorted({w for d,c in D.items()if sum(c)>0 for w,n in d}))
 for w in words:
  if perf_counter()>=deadline:raise Refuse('normalized inside deadline')
  n=len(w);X={}
  for j,a in enumerate(w):X[j,j+1]=np.eye(C)[a]if 0<=a<C else B.copy()
  for k in range(2,n+1):
   for i in range(n-k+1):
    j=i+k;z=np.zeros(C)
    for m in range(i+1,j):z+=np.outer(X[i,m],X[m,j]).ravel()@Ft;ops+=1
    X[i,j]=z
  I[w]=X;seed[w]=np.zeros(C)
 for d,c in D.items():
  if not sum(c):continue
  if len({len(w)for w,n in d})!=1:raise ValueError('same-length weighted descriptor')
  v=np.asarray(c,dtype=float);A=sum(n*I[w][0,len(w)]for w,n in d);S=A.sum()
  if S<=0 or not np.all(np.isfinite(A))or np.any((A<=0)&(v>0)):raise Refuse('positive finite root FP proposal')
  Z=np.divide(v,A,out=np.zeros(C),where=A>0)-v.sum()/S
  for w,n in d:seed[w]+=n*Z
 G=np.zeros_like(T)
 for w,X in I.items():
  if perf_counter()>=deadline:raise Refuse('normalized outside deadline')
  n=len(w);O=defaultdict(lambda:np.zeros(C));O[0,n]=seed[w]
  for k in range(n,1,-1):
   for i in range(n-k+1):
    j=i+k;z=O[i,j]
    if not np.any(z):continue
    P=np.tensordot(T,z,axes=(2,0))
    for m in range(i+1,j):
     a,b=X[i,m],X[m,j];G+=np.outer(a,b)[:,:,None]*z[None,None,:];O[i,m]+=P@b;O[m,j]+=P.T@a
 E=G*T
 if not np.all(np.isfinite(E)):raise Refuse('finite signed proposal')
 return E,dict(words=len(words),inside_splits=ops,common_gauge_residual=float(E.sum()),scope='FP signed gradient of actual normalized WCA auxiliary; proposal only')
def proposals(W,E,old_gate,b,s,wire_builder,*,deadline=float('inf'),max_k=8):
 """One finite all-use block from true raw posterior. No assertion
 monotonicity of signed row or simultaneous gradient edits."""
 M=W.model;C=len(M.symbols);grad=E.sum(axis=2);old_gate=tuple(old_gate);old=wire_builder(W,old_gate);V=[];R=[];seen=set();base=len(old)
 def add(X,g,kind):
  X=canonical_weight(X);w=wire_builder(X,g)
  if w==old or w in seen:return
  seen.add(w);V.append((X,g,kind,w))
 # Fixed posterior Bernoulli optimum proposal for the actual common
 # launch gate. Positive gate only (OFF can be separately compared).
 T=Stats({0:(b,s)});g,info=best_row(T.C.get(0,(0,0)),T.S,default=True,deadline=deadline)
 if not g[1]:g=old_gate
 # All paired one-step/origin-restoration exponent choices ranked by
 # true signed all-use derivative in bits, with actual direct head fee.
 X=dict(W.exponents);best={}
 for a in range(C):
  for d in range(C):
   if perf_counter()>=deadline:break
   p=(a,d);cur=X.get(p,0)
   for v in {cur-1,cur+1,0}-{cur}:
    A=X.copy()
    if v:A[p]=v
    else:A.pop(p,None)
    Y=Weighted(M,A);fee=len(wire_builder(Y,old_gate))-base;rank=float(grad[p])*(v-cur)-8*fee
    if rank>0 and (p not in best or rank>best[p][0]):best[p]=(rank,v)
 # Existing positive-part proper row menu proposes candidate laws;
 # rank AGAIN using actual signed log-row directional derivative.
 rr,complete=propose_rows(M,np.maximum(E,0),max_k,deadline)if perf_counter()<deadline else([],False);rows={}
 for _,p,v in rr:
  if perf_counter()>=deadline:break
  A=dict(M.rows)
  if v is None:A.pop(p,None)
  else:A[p]=v
  Q=Model(M.symbols,M.base,A);fee=len(wire_builder(Weighted(Q,W.exponents),old_gate))-base;oldq=np.asarray(M.law(*p),dtype=float);newq=np.asarray(Q.law(*p),dtype=float);rank=float(np.sum(E[p]*np.log2(newq/oldq)))-8*fee
  if rank>0:rows[p]=v
 # Combined actual block, separate components and gate-only fallback.
 X=dict(W.exponents)
 for p,(_,v) in best.items():
  if v:X[p]=v
  else:X.pop(p,None)
 Y=dict(M.rows)
 for p,v in rows.items():
  if v is None:Y.pop(p,None)
  else:Y[p]=v
 Z=Model(M.symbols,M.base,Y)
 if best or rows:add(Weighted(Z,X),g,'joint true-posterior signed block + gate')
 if best:add(Weighted(M,X),g,'viability block + gate')
 if rows:add(Weighted(Z,W.exponents),g,'row block + gate')
 if g!=old_gate:add(W,g,'gate-only fixed-posterior proposal')
 return V,dict(exponent_pairs=len(best),row_pairs=len(rows),gate_proposal=g,gate_aux=info,row_menu_completed=complete,offered=len(V),scope='finite constructive signed gradient proposals; exact whole raw score only')
def candidate_bundle(O,W,P,ordinary,semantic,gate,wire_builder,*,deadline=float('inf'),max_k=8):
 D,b,s,J=O.split(P,ordinary,semantic);E,H=normalized_adjoint(W,D,deadline);V,L=proposals(W,E,gate,b,s,wire_builder,deadline=deadline,max_k=max_k);return V,dict(branch_split=J,normalized_gradient=H,proposal=L)

def endpoint_midpoint(R):
 from math import ldexp
 return sum(ldexp(float(m),int(e))if m else 0. for m,e in R)/2
def scored(R):
 l,h=R.get('raw',R.get('raw_ratio'));return dict(lo_m=int(l[0]),lo_e=int(l[1]),hi_m=int(h[0]),hi_e=int(h[1]))
def run_one(session,O,W,gate,wire_builder,base_bytes,*,deadline,posterior_memory,max_k=8,old_table=None,old_score=None):
 """One true-posterior FIT update only. Reuses one prepared immutable
 PPM/COPY session. Caller binds supplied raw/context ledger; no data IO.
 Score old/new raw endpoints directly and actual FULL SMP1 bytes."""
 t=perf_counter();P=O.laws(W,deadline);T=O.table(P)
 if old_table is not None and bytes(old_table)!=T:raise ValueError('frozen actual NSL1 reproduction')
 A=wire_builder(W,gate)
 prior=old_score if old_score is not None else session.score(T,*gate,len(A)-base_bytes,max(0,deadline-perf_counter()))
 reserve=float(prior.get('seconds',session.plan.get('baseline_seconds',0.)))
 end=deadline-reserve
 if perf_counter()>=end:return W,gate,A,dict(status='no posterior time after actual score reserve',seconds=perf_counter()-t)
 old,sem,S=session.posterior(T,*gate,posterior_memory,max(0,end-perf_counter()))
 try:V,L=candidate_bundle(O,W,P,tuple(map(endpoint_midpoint,old)),tuple(map(endpoint_midpoint,sem)),gate,wire_builder,deadline=end,max_k=max_k)
 except Refuse as ex:return W,gate,A,dict(status='proposal resource refusal',detail=str(ex),posterior=S,seconds=perf_counter()-t)
 history=[]
 for X,g,k,B in V:
  if perf_counter()>=deadline:break
  try:Q=O.laws(X,deadline);table=O.table(Q);R=session.score(table,*g,len(B)-base_bytes,max(0,deadline-perf_counter()))
  except (Refuse,RuntimeError)as ex:history.append(dict(kind=k,accepted=False,status=str(ex)));break
  fee=len(B)-len(A);n,o=scored(R),scored(prior);sg=strict_sign(n,o,fee);a,b=log_interval(o);c,d=log_interval(n);history.append(dict(kind=k,accepted=sg==1,sign=sg,actual_bytes=len(B),gate=g,paid_gain_bits=[str(c-b-8*fee),str(d-a-8*fee)],native=R))
  if sg==1:return X,g,B,dict(status='one strict whole raw paid update',posterior=S,proposal=L,history=history,prior=prior,seconds=perf_counter()-t)
 return W,gate,A,dict(status='no strict accept in offered true posterior update'if perf_counter()<deadline else 'resource deadline',posterior=S,proposal=L,history=history,prior=prior,seconds=perf_counter()-t)
