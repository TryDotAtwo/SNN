"""Exact full/success marked WSC viability and prospective fractional
mask coordinate. Reuse general exact WCA marked arithmetic and optimizer.
Actual WSC1 deployment masks remain binary."""
from semantic_wca_coordinate import MarkedBank,Aux,optimize_aux,optimize_raw,changed
from weighted_success_composition import WSC,WSCChart
from wsc_support import install,allowed_model,all_pairs
from weighted_composition_chart import WeightedRules
from fractions import Fraction as F
from collections import defaultdict,Counter
from types import SimpleNamespace
from math import comb
from time import perf_counter
from ctw_mdl import Refuse

class SuccessMarked(MarkedBank):
 def __init__(self,X,D,pair,*,cell=None,deadline=float('inf'),record_cap=None,product_cap=None):
  self.W=X.W;self.pair=tuple(pair);self.old=X.W.exponents.get(self.pair,0);self.C=C=len(X.W.model.symbols);self.deadline=deadline;self.records=record_cap;self.cap=product_cap;self.cache={};self.bank={};self.log=Counter();A=WSCChart(X);R=A.full;self.R=SimpleNamespace(d=R.d,B=R.B,add_product=A.success_product)
  a,b=self.pair;s=1<<(self.old-R.lo);q=tuple(F(R.Q//R.s0)*v*s if c in X.get((a,b))and(cell is None or c==cell)else F(0)for c,v in enumerate(X.W.model.law(a,b)))
  if any(v.denominator!=1 for v in q):raise AssertionError('success integer marker')
  self.target=tuple(map(int,q));self.plan=dict(scope='positive masked marked chart')
  for d in D:
   if perf_counter()>=deadline:raise Refuse('success marker deadline')
   if not d or len({len(w)for w,n in d})!=1 or any(n<=0 for w,n in d):raise ValueError('same-length positive descriptor')
   B=defaultdict(lambda:[0]*C)
   for w,n in d:
    for k,v in self.word(w).items():
     for y,x in enumerate(v):B[k][y]+=n*x
   self.bank[d]=tuple((k,tuple(v))for k,v in sorted(B.items())if any(v));self.log['coeff_cells']+=len(self.bank[d])*C
   if self.records is not None and self.log['coeff_cells']>self.records:raise Refuse('success coefficient cells')
  self.cache.clear()

class DualBank(MarkedBank):
 """Observed output numerator polynomial from full/success coefficients.
 Every coefficient is positive full-failure-preserving, not a condition
 on successful parses. All prior WCA exact raw/aux coordinate machinery
 applies to the observed numerator/partition ratio."""
 def __init__(self,X,D,pair,*,deadline=float('inf'),record_cap=None,product_cap=None):
  self.X=X;self.W=X.W;self.pair=tuple(pair);self.old=X.W.exponents.get(self.pair,0);self.C=C=len(X.W.model.symbols)
  A=self.full=MarkedBank(X.W,D,pair,deadline=deadline,record_cap=record_cap,product_cap=product_cap);B=self.success=SuccessMarked(X,D,pair,deadline=deadline,record_cap=None if record_cap is None else max(0,record_cap-A.log['coeff_cells']),product_cap=None if product_cap is None else max(0,product_cap-A.log['marked_products']))
  self.bank={};b=A.R.B;d=A.R.d
  for key,V in A.bank.items():
   T=dict(B.bank[key]);P=[]
   for k,v in V:
    s=T.get(k,(0,)*C);z=sum(v);f=z-sum(s);assert f>=0 and all(u<=x for u,x in zip(s,v));N=tuple(d*x+y*f for x,y in zip(s,b));assert sum(N)==d*z;P.append((k,N))
   if set(T)-{k for k,v in V}:raise AssertionError('masked full support subset')
   self.bank[key]=tuple(P)
  self.plan=dict(scope='full and success marked banks with exact positive failed coefficient',full=A.plan,success=B.plan);self.log=A.log+B.log;self.log['dual_output_cells']=sum(len(v)*C for v in self.bank.values())
  if record_cap is not None and self.log['coeff_cells']+self.log['dual_output_cells']>record_cap:raise Refuse('dual marked total coefficient cap')
 def success_laws(self,v):
  u=v-self.old;P={}
  for d,A in self.full.bank.items():
   B=self.success.bank[d];E=max(k for k,q in A)
   def shift(k):return u*k if u>=0 else (-u)*(E-k)
   z=sum(sum(q)<<shift(k)for k,q in A);s=[0]*self.C
   for k,q in B:
    for y,x in enumerate(q):s[y]+=x<<shift(k)
   S=tuple(F(x,z)for x in s);p=sum(S);q=tuple(x+(1-p)*b for x,b in zip(S,self.W.model.base));assert sum(q)==1;P[d]=(q,p,S)
  return P

def viable_candidate(B,D,L,H,*,deadline=float('inf'),comparison_cap=None,wire_builder=None):
 X=B.X
 def model(W):return allowed_model(W,{p:set(X.get(p))for p in all_pairs(B.C)})
 if wire_builder is None:wire_builder=lambda X:X.wire()
 W,v,R=optimize_aux(B,D,L,H,lambda W:wire_builder(model(W)),deadline=deadline,comparison_cap=comparison_cap);return model(W),v,R

def viable_raw(B,O,session,gate,L,H,wire_builder,base_bytes,**kw):
 X=B.X
 def model(W):return allowed_model(W,{p:set(X.get(p))for p in all_pairs(B.C)})
 W,v,w,R=optimize_raw(B,O,session,gate,L,H,lambda W:wire_builder(model(W)),base_bytes,**kw);return model(W),v,w,R

def subdivide(V,t):
 t=F(t);A=[tuple(F(x)for x in V)];L=[A[0][0]];R=[A[0][-1]]
 while len(A[-1])>1:
  u=A[-1];v=tuple((1-t)*x+t*y for x,y in zip(u,u[1:]));A.append(v);L.append(v[0]);R.append(v[-1])
 return tuple(L),tuple(reversed(R))
def restrict(V,a,b):
 a,b=F(a),F(b)
 if not 0<=a<=b<=1:raise ValueError('Bernstein interval')
 if a==b:
  v=subdivide(V,a)[0][-1];return (v,)*len(V)
 _,R=subdivide(V,a)
 return subdivide(R,(b-a)/(1-a))[0]if a<1 else R

class MaskBernstein:
 """One fractional mask coordinate with all uses marked including
 old zero support. Positive observed Bernstein coefficients via exact
 full-minus-success coefficient dominance. Binary endpoints are WSC1."""
 def __init__(self,X,D,cell,*,deadline=float('inf'),record_cap=None,product_cap=None):
  self.X=X;self.cell=tuple(cell);a,b,c=cell;Y=install(X,(self.cell,),1);self.B=B=SuccessMarked(Y,D,(a,b),cell=c,deadline=deadline,record_cap=record_cap,product_cap=product_cap);R=WeightedRules(X.W);C=self.C=len(X.W.model.symbols);self.q={};self.s={};self.Z={}
  words={w:sum(R.word(w))for w in {w for d in D for w,n in d}}
  for d in D:
   if perf_counter()>=deadline:raise Refuse('mask Bernstein deadline')
   Z=sum(n*words[w]for w,n in d);P=B.bank[d];E=max((k for k,v in P),default=0);S=[];Q=[]
   for j in range(E+1):
    v=tuple(sum((F(x[y])*F(comb(j,k),comb(E,k))for k,x in P if k<=j),F(0))for y in range(C));s=sum(v);assert 0<=s<=Z
    p=tuple(x/Z+(1-s/Z)*b for x,b in zip(v,X.W.model.base));assert min(p)>=0 and sum(p)==1;S.append(tuple(x/Z for x in v));Q.append(p)
   self.q[d]=tuple(tuple(v[y]for v in Q)for y in range(C));self.s[d]=tuple(tuple(v[y]for v in S)for y in range(C));self.Z[d]=Z
 def laws(self,m):
  m=F(m)
  if not 0<=m<=1:raise ValueError('mask probability')
  P={}
  for d,Q in self.q.items():
   p=tuple(subdivide(v,m)[0][-1]for v in Q);S=tuple(subdivide(v,m)[0][-1]for v in self.s[d]);P[d]=(p,sum(S),S)
  return P
 def bound(self,d,Y,L,H):
  V=tuple(sum(self.q[d][y][j]for y in Y)for j in range(len(self.q[d][0])));W=restrict(V,L,H);return min(W),max(W)
 def derivative(self,d,y,m):
  V=self.q[d][y];n=len(V)-1
  return F(0)if not n else subdivide(tuple(n*(b-a)for a,b in zip(V,V[1:])),m)[0][-1]
