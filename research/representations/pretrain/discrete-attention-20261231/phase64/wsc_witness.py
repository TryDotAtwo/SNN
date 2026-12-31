"""Causal descriptor support birth candidates from the actual full WCA
latent derivation law. No target-specific deployment masks; all learned
allowed cells shared globally, actual whole score decides."""
from wsc_support import *
from collections import defaultdict,Counter
from fractions import Fraction as F
from time import perf_counter

def cell_id(C,a,b,c):return (a*C+b)*C+c
def trip(C,k):a,c=divmod(k,C);a,b=divmod(a,C);return a,b,c
def cells_of(C,m):
 while m:
  b=m&-m;yield trip(C,b.bit_length()-1);m-=b
def mask_bits(X):
 C=len(X.W.model.symbols);return sum(1<<cell_id(C,a,b,c)for a,b in all_pairs(C)for c in X.get((a,b)))
def from_mask(X,m):
 C=len(X.W.model.symbols);R=defaultdict(set)
 for a,b,c in cells_of(C,m):R[a,b].add(c)
 return allowed_model(X.W,R)

class Witness:
 def __init__(self,W,deadline=float('inf'),product_cap=None):
  self.W=W;self.R=WeightedRules(W);self.C=C=len(W.model.symbols);self.cap=product_cap;self.deadline=deadline;self.log=Counter();self.cache={};self.total={};self.T=[];self.touched=set(W.model.rows)|set(W.exponents);self.default=tuple(int(F(self.R.Q)*q)for q in W.model.base)
  for a,b in sorted(self.touched):
   s=1<<(W.exponents.get((a,b),0)-self.R.lo);T=[]
   for c,q in enumerate(W.model.law(a,b)):
    x=F(self.R.Q//self.R.s0)*q*s;assert x.denominator==1
    if x:T.append((c,int(x),1<<cell_id(C,a,b,c)))
   self.T.append((a,b,tuple(T)))
 def word(self,w):
  if w in self.cache:self.log['hits']+=1;return self.cache[w]
  if perf_counter()>=self.deadline:raise Refuse('witness chart deadline')
  C=self.C
  if len(w)==1:
   x=w[0];A=[(self.R.d*int(c==x),0)for c in range(C)]if 0<=x<C else[(v,0)for v in self.R.B]
  else:
   A=[(0,0)]*C
   def offer(c,w,s):
    if self.cap is not None and self.log['products']>=self.cap:raise Refuse('witness product cap')
    self.log['products']+=1;old=A[c]
    # Exact max-weight Viterbi; support choice on ties only heuristic.
    if w>old[0]or w==old[0]and(s.bit_count(),s)<(old[1].bit_count(),old[1]):A[c]=w,s
   for j in range(1,len(w)):
    L=self.word(w[:j]);R=self.word(w[j:]);right=tuple(sorted((b for b,x in enumerate(R)if x[0]),key=lambda b:(-R[b][0],b)));best=(0,0,0,0)
    # All untouched pairs share the same categorical/viability row.
    # For each left label only the highest non-touched right mass is
    # needed; each skipped pair belongs to the actual sparse touched set.
    for a,(u,U)in enumerate(L):
     if not u:continue
     for b in right:
      self.log['default_pair_tests']+=1
      if (a,b)in self.touched:continue
      m=u*R[b][0];s=U|R[b][1]
      if m>best[0]or m==best[0]and(s.bit_count(),s,a,b)<(best[1].bit_count(),best[1],best[2],best[3]):best=m,s,a,b
      break
    m,s,a,b=best
    if m:
     for c,t in enumerate(self.default):
      if t:offer(c,m*t,s|(1<<cell_id(C,a,b,c)))
    for a,b,T in self.T:
     m=L[a][0]*R[b][0]
     if not m:continue
     q=L[a][1]|R[b][1]
     for c,v,k in T:offer(c,m*v,q|k)
  self.cache[w]=tuple(A);return self.cache[w]
 def descriptor(self,d):
  C=self.C;A=[(0,0)]*C;Z=0
  for w,n in d:
   if w not in self.total:self.total[w]=sum(self.R.word(w))
   Z+=n*self.total[w]
   for c,(v,m)in enumerate(self.word(w)):
    q=n*v;old=A[c]
    if q>old[0]or q==old[0]and(m.bit_count(),m)<(old[1].bit_count(),old[1]):A[c]=q,m
  return tuple(A),Z

def witnesses(X,D,*,deadline=float('inf'),product_cap=None):
 """All distinct observed target witnesses offered in data-derived
 exact weight/count order. Labels are training evidence only, not
 deployment mask conditions. Resource cutoff not an exclusion."""
 V=Witness(X.W,deadline,product_cap);R=defaultdict(F);G=0;done=0;complete=True
 try:
  for d,c in D.items():
   if perf_counter()>=deadline:raise Refuse('witness proposal deadline')
   Q,Z=V.descriptor(d);done+=1
   for y,x in enumerate(c):
    if not x:continue
    v,m=Q[y]
    if not v:continue
    R[m]+=F(x)*F(v,Z);G|=m
 except Refuse:complete=False
 H=tuple(sorted(R,key=lambda m:(-R[m],m.bit_count(),m)));return G,H,R,dict(complete=complete,descriptors=done,distinct_supports=len(H),union_cells=G.bit_count(),work=dict(V.log),scope='max-weight witness group proposals, not full success mass or optimal code support')
def candidate_masks(X,D,*,deadline=float('inf'),product_cap=None,model_cap=None):
 G,H,R,L=witnesses(X,D,deadline=deadline,product_cap=product_cap);old=mask_bits(X);seen={X.wire()}
 def candidates():
  # Complete data-derived union first; individual/cumulative witnesses
  # retain joint births from all-fail even when singleton cannot work.
  yield G,'witness union allow only'
  yield old|G,'joint witness union birth'
  yield old&G,'restrict to witness intersection'
  q=0
  for m in H:
   q|=m
   yield old|m,'one joint derivation support'
   yield old|q,'ranked cumulative witness birth'
   yield q,'ranked cumulative witness restriction'
 def stream():
  for m,k in candidates():
   if perf_counter()>=deadline:return
   Y=from_mask(X,m);w=Y.wire()
   if w in seen or model_cap is not None and len(w)>model_cap:continue
   seen.add(w);yield Y,k,dict(allowed_cells=m.bit_count(),actual_bytes=len(w))
 return stream(),G,L
