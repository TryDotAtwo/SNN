"""Prefix-code Bayesian structural posterior, exact Dirichlet mixture
density contraction and robust whole-continuation resource tradeoff."""
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import product
from math import comb,factorial
from bayes_structure_equiv import View,equivalent,Work,Limit

def prefix_prior(codes,*,escape=False):
 """Actual finite predeclared byte codewords, not inferred from FIT without
 paying selection. Self-delimiting validation and exact Kraft weights."""
 codes=tuple(bytes(c)for c in codes)
 if not codes or len(set(codes))!=len(codes):raise ValueError("codewords")
 s=sorted(codes)
 if any(b.startswith(a)for a,b in zip(s,s[1:])):raise ValueError("not prefix free")
 w=tuple(F(2)**(-8*len(c))for c in codes);z=sum(w)
 if z>1:raise AssertionError("Kraft")
 return (w,1-z)if escape else(tuple(x/z for x in w),F(0))

class Posterior:
 def __init__(self,views,weights):
  self.views=[v.copy()for v in views];self.w=list(map(F,weights));self.A=views[0].A
  if len(self.views)!=len(self.w)or any(v.A!=self.A for v in views)or min(self.w)<=0 or sum(self.w)!=1:raise ValueError("posterior")
 def law(self,views=None,w=None):
  v=self.views if views is None else views;w=self.w if w is None else w
  p=[F(0)]*self.A
  for d,x in zip(v,w):
   for y,a in enumerate(d.law()):p[y]+=x*a
  if sum(p)!=1:raise AssertionError("normalization")
  return tuple(p)
 def observe(self,y):
  q=[w*v.law()[y]for v,w in zip(self.views,self.w)];p=sum(q)
  self.w=[x/p for x in q]
  for d in self.views:d.observe(y)
  return p
 def prob(self,word):
  q=Posterior(self.views,self.w);z=F(1)
  for y in word:z*=q.observe(y)
  return z
 def merge_equal(self,cost,*,max_units=None,max_pairs=None,max_basis=None):
  """Use exact one-step identity filter then all-future proof. Cost callback
  measures ACTUAL current whole-component resource (scalar for ranking,
  e.g. packed bytes incl shared graph and posterior weights), no fake prior.
  Probe only pairs with positive potential saving and explicit proof budget.
  Unresolved candidates are left intact. Each accepted merge preserves law."""
  attempts=0;ledger=[];W=Work(max_units);closed=set()
  # Recompute after every accepted merge, since shared graph/weight code
  # can change actual resource price. Equality of distinct representations
  # need not be tested again at SAME raw prefix.
  while True:
   try:W.spend(len(self.views)*self.A)
   except Limit:break
   laws=[v.law()for v in self.views];old=cost(self.views,self.w)
   cand=[]
   try:
    for i in range(len(self.views)):
     for j in range(i):
      W.spend(self.A)
      if laws[i]!=laws[j]or(id(self.views[i]),id(self.views[j]))in closed:continue
      choices=[]
      for keep,drop in ((i,j),(j,i)):
       W.spend(len(self.views));vv=[v for k,v in enumerate(self.views)if k!=drop];ww=[(x+self.w[drop]if k==keep else x)for k,x in enumerate(self.w)if k!=drop]
       choices.append((cost(vv,ww),keep,drop,vv,ww))
      c,k,d,v,w=min(choices,key=lambda z:(z[0],z[1]))
      if c<old:cand.append((old-c,i,j,k,d,c))
   except Limit:break
   if not cand:break
   # Highest actual bytes/work-resource saving before cost-limited proof.
   save,i,j,k,d,c=max(cand,key=lambda z:(z[0],-z[1],-z[2]));attempts+=1
   v=[v for i,v in enumerate(self.views)if i!=d];w=[(x+self.w[d]if i==k else x)for i,x in enumerate(self.w)if i!=d]
   cap=None if W.cap is None else W.cap-W.used
   z=equivalent(self.views[i],self.views[j],max_units=cap,max_pairs=max_pairs,max_basis=max_basis);W.spend(z["work"])
   ledger.append(dict(i=i,j=j,potential_saving=save,proof=z))
   if z["status"]=="equal":self.views,self.w=v,w;closed=set()
   elif z["status"]=="different":closed.add((id(self.views[i]),id(self.views[j])))
   else:break # more budget may be necessary; preserve both.
  return dict(attempts=attempts,proof_work=W.used,remaining=len(self.views),ledger=ledger)

def rising(x,n,W=None):
 if n<0:raise ValueError("integer shift")
 if W:W.spend(n)
 z=F(1)
 for i in range(n):z*=x+i
 return z
def normalizer(beta,d,W=None):
 """Density Dir(beta+d)/Dir(beta) = constant×monomial, integer d>=0."""
 if len(beta)!=len(d)or any(n<0 or int(n)!=n for row in d for n in row):raise ValueError("shift")
 d=tuple(tuple(int(n)for n in row)for row in d)
 q=F(1)
 for row,delta in zip(beta,d):
  if len(row)!=len(delta)or min(row)<=0:raise ValueError("shape")
  m=sum(delta);z=rising(sum(row),m,W)
  for x,n in zip(row,delta):z/=rising(x,n,W)
  q*=z
 return q
def min_base(states):
 if not states:raise ValueError("empty")
 return tuple(tuple(min(s[q][i]for s in states)for i in range(len(states[0][q])))for q in range(len(states[0])))
def ints(beta,st):
 if len(beta)!=len(st)or any(len(a)!=len(b)for a,b in zip(beta,st)):raise ValueError("shape")
 out=[]
 for b,r in zip(beta,st):
  z=tuple(F(y)-F(x)for x,y in zip(b,r))
  if any(x.denominator!=1 or x<0 for x in z):raise ValueError("common integer lattice")
  out.append(tuple(x.numerator for x in z))
 return tuple(out)
def state(beta,d):return tuple(tuple(x+n for x,n in zip(b,z))for b,z in zip(beta,d))
def flat(x):return tuple(z for r in x for z in r)
def unflat(x,sizes):
 p=0;r=[]
 for n in sizes:r.append(tuple(x[p:p+n]));p+=n
 return tuple(r)
def mono_max(d):
 p=F(1)
 for r in d:
  n=sum(r)
  if n:
   for i in r:
    if i:p*=F(i,n)**i
 return p
def density_dominance(beta,states,weights,*,max_units=None):
 """Robust all-future P_mixture ≤ C·P_reference for SAME aligned controller
 and independent row Dirichlet laws. Reference beta coordinatewise <= each
 state, integer differences. Exact sum of rowwise monomial sup bounds.
 """
 W=Work(max_units);w=tuple(map(F,weights))
 if len(w)!=len(states)or min(w)<0 or sum(w)!=1:raise ValueError("weights")
 try:
  C=F(0);a=[]
  for s,p in zip(states,w):
   if not p:a.append(F(0));continue
   d=ints(beta,s);z=normalizer(beta,d,W)*mono_max(d);a.append(z);C+=p*z
  return dict(status="bounded",constant=C,component_bounds=tuple(a),work=W.used)
 except Limit:return dict(status="unresolved",work=W.used)

def compositions(n,k):
 if k==1:yield (n,);return
 for a in range(n+1):
  for b in compositions(n-a,k-1):yield (a,)+b
def multinomial(n,k):
 z=1
 for x in k:z*=comb(n,x);n-=x
 return z

def density_compare(states,weights,targets,target_weights,*,max_units=None,max_terms=None):
 """Exact equality of parameter MEASURES under common same-graph alignment,
 integer posterior shifts. Sufficient future-law equality; not necessary on
 controllers lacking predictive identifiability. Homogenization on each
 simplex gives canonical polynomial coefficients, no floating gamma."""
 W=Work(max_units);w=tuple(map(F,weights));v=tuple(map(F,target_weights))
 if len(w)!=len(states)or len(v)!=len(targets)or not w or not v or min(w)<0 or min(v)<0 or sum(w)!=1 or sum(v)!=1:raise ValueError("weights")
 try:
  signed=tuple((s,p)for s,p in zip(tuple(states)+tuple(targets),w+tuple(-x for x in v))if p);allstates=tuple(s for s,p in signed);b=min_base(allstates);ds=[ints(b,s)for s in allstates]
  deg=tuple(max(sum(a[q])for a in ds)for q in range(len(b)));P=defaultdict(F)
  for d,(_,p) in zip(ds,signed):
   if not p:continue
   c=p*normalizer(b,d,W)
   extra=tuple(m-sum(z)for m,z in zip(deg,d))
   count=1
   for n,r in zip(extra,d):count*=comb(n+len(r)-1,len(r)-1)
   W.spend(count)
   if max_terms is not None and count>max_terms:raise Limit
   blocks=[]
   for n,r in zip(extra,d):
    blocks.append([(tuple(x+y for x,y in zip(r,k)),multinomial(n,k))for k in compositions(n,len(r))])
   for z in product(*blocks):
    k=tuple(r for r,v in z);a=c
    for r,v in z:a*=v
    if k not in P and max_terms is not None and len(P)>=max_terms:raise Limit
    P[k]+=a
    if not P[k]:del P[k]
  return dict(status="equal"if not P else "different_density",degree=deg,residual_terms=len(P),work=W.used)
 except Limit:return dict(status="unresolved",work=W.used)
def density_identity(states,weights,target,**kw):
 return density_compare(states,weights,(target,),(F(1),),**kw)

def contract_siblings(beta,states,weights,*,max_units=None):
 """Exact partial Dirichlet posterior mixture contractions, same controller
 aligned rows. Dir_b = sum_y (b_y/B) Dir_{b+e_y}.
 No need all weights proportional: contract min(w_y/p_y) mass, retain
 residual. Degree decreases lexicographically, finite. Cost-limited
 contractions retain exact law even if unresolved further opportunities."""
 w=tuple(map(F,weights));W=Work(max_units)
 if len(w)!=len(states)or min(w)<0 or sum(w)!=1:raise ValueError("weights")
 sizes=tuple(len(r)for r in beta);d=[flat(ints(beta,s))for s in states]
 P=defaultdict(F)
 for a,x in zip(d,w):
  if x:P[a]+=x
 cuts=[];o=0
 for n in sizes:cuts.append(tuple(range(o,o+n)));o+=n
 count=0;status="done"
 try:
  while True:
   if len(P)<min(sizes):break
   # All possible parents of present children; process highest degree
   # first. An exact contraction removes at least one child at that degree,
   # creates only lower degree parent; no infinite reverse expansions.
   cand=set()
   for d in tuple(P):
    for i,x in enumerate(d):
     W.spend(1)
     if x:
      a=list(d);a[i]-=1;cand.add(tuple(a))
   found=None
   for p in sorted(cand,key=lambda x:(-sum(x),x)):
    for q,ix in enumerate(cuts):
     if len(P)<len(ix):continue
     ch=[]
     for i in ix:
      W.spend(1);a=list(p);a[i]+=1;ch.append(tuple(a))
     if not all(x in P and P[x]>0 for x in ch):continue
     b=tuple(beta[q][j]+p[i]for j,i in enumerate(ix));B=sum(b);pr=tuple(x/B for x in b)
     m=min(P[x]/z for x,z in zip(ch,pr))
     found=(p,ch,pr,m);break
    if found:break
   if not found:break
   p,ch,pr,m=found
   for c,u in zip(ch,pr):
    P[c]-=m*u
    if not P[c]:del P[c]
   P[p]+=m;count+=1
 except Limit:status="deferred"
 if sum(P.values())!=1 or min(P.values())<=0:raise AssertionError("mass")
 return dict(status=status,states=tuple(state(beta,unflat(d,sizes))for d in sorted(P)),weights=tuple(P[d]for d in sorted(P)),contractions=count,work=W.used)

def simultaneous_bound(constants):
 """For replacements of disjoint posterior groups preserving their total
 weights, max group dominance constant bounds entire future mixture."""
 c=tuple(F(x)for x in constants)
 if any(x<1 for x in c):raise ValueError("dominance")
 return max(c,default=F(1))
def ticket_once_bound(w,k):
 """Existing APQ component domination applied ONCE to architecture prior;
 exact future Bayes update after this has one fixed regret constant.
 Repeated rounding is a different per-step bound."""
 if len(w)!=len(k)or any(i<=0 for i in k)or min(w)<0 or sum(w)!=1:raise ValueError("tickets")
 D=sum(k);return max(F(a)*D/b for a,b in zip(w,k))

def tail_greedy(active_joint,tail_upper):
 """Unevaluated prefix-code subtree evidence ≤ tail_upper. For exact
 choice of next raw symbol denominator common, compare known joint masses;
 unknown nonnegative total contribution ≤tail_upper. Strictly separated
 winner certified without loading all architecture hypotheses.
 """
 a=tuple(map(F,active_joint));u=F(tail_upper)
 if min(a)<0 or u<0:raise ValueError("envelope")
 y=max(range(len(a)),key=a.__getitem__)
 if not u:return y
 other=max((v for i,v in enumerate(a)if i!=y),default=F(0))
 return y if a[y]>other+u else None

def options_frontier(groups,resource,max_ratio,*,max_work=None):
 """Finite resource options per disjoint posterior group. Each option is
 (payload, whole-continuation dominance ratio). Complete combined resource
 vector callback handles shared graphs/serialization; no additive assumption
 or invented resource scalarization. Return nondominated exact tested
 options and complete flag. max group ratio, not product within one step."""
 W=Work(max_work);cap=F(max_ratio);out=[];complete=True
 menu=[tuple((a,F(c))for a,c in G if F(c)<=cap)for G in groups]
 try:
  for z in product(*menu):
   W.spend(1);v=tuple(a for a,c in z);C=simultaneous_bound(c for a,c in z);p=tuple(resource(v))
   def dom(a,b):return a[0]<=b[0]and all(x<=y for x,y in zip(a[1],b[1]))
   item=(C,p,v)
   if any(dom(a,item)for a in out):continue
   out=[a for a in out if not dom(item,a)];out.append(item)
 except Limit:complete=False
 return dict(frontier=out,complete=complete,combinations=W.used)

def aligned_options(states,weights,resource,*,max_ratio=F(1),max_units=None,max_terms=None):
 """Ordinary same-controller integer-lattice group selector: keep, exact
 algebraic contraction, unique possible single density beta_min, robust
 beta_min if explicit regret ratio permits. No arbitrary count-menu.
 Nondominated supplied actual resource vectors; not all possible approx.
 """
 w=tuple(map(F,weights))
 if len(w)!=len(states)or min(w)<0 or sum(w)!=1 or max_ratio<1:raise ValueError("options")
 pairs=tuple((s,p)for s,p in zip(states,w)if p);st=tuple(s for s,p in pairs);w=tuple(p for s,p in pairs)
 O=[];total=0;logs=[]
 def add(S,w,C,kind):
  C=F(C)
  if C>max_ratio:return
  v=tuple(resource(S,w))
  if any(x<0 for x in v)or(O and len(v)!=len(O[0]["resource"])):raise ValueError("resource")
  q=dict(states=S,weights=w,ratio=C,resource=v,kind=kind)
  def dom(a,b):return a["ratio"]<=b["ratio"]and all(x<=y for x,y in zip(a["resource"],b["resource"]))
  if any(dom(a,q)for a in O):return
  O[:]=[a for a in O if not dom(q,a)];O.append(q)
 add(st,w,1,"keep")
 beta=min_base(st)
 try:
  for s in st:ints(beta,s)
 except ValueError:return dict(options=O,logs=["noninteger common lattice; keep or separate proof"],work=0)
 def rem():return None if max_units is None else max_units-total
 z=contract_siblings(beta,st,w,max_units=rem());total+=z["work"];logs.append(("contract",z["status"],z["contractions"]))
 a,b=z["states"],z["weights"];add(a,b,1,"sibling")
 if len(a)==1:return dict(options=O,logs=logs,work=total)
 j=density_identity(a,b,beta,max_units=rem(),max_terms=max_terms);total+=j["work"];logs.append(("identity",j["status"]))
 if j["status"]=="equal":add((beta,),(F(1),),1,"exact_single")
 elif max_ratio>1:
  c=density_dominance(beta,a,b,max_units=rem());total+=c["work"];logs.append(("dominance",c["status"]))
  if c["status"]=="bounded":add((beta,),(F(1),),c["constant"],"dominated_single")
 return dict(options=O,logs=logs,work=total)
