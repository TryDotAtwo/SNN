"""Conflict-guided tied-coordinate refinement for discrete causal programs.

Input is a finite common typed observed DAG, proper local factor tables from
actual discrete structural/precision/weight programs, and exact price factors.
No hidden continuous weights, corpus assumptions or probabilistic search prior.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from collections import defaultdict,Counter
from math import prod
from functools import lru_cache

class Limit(Exception):pass
class Work:
 def __init__(self,cap=None):self.cap=cap;self.used=0
 def spend(self,n):
  if self.cap is not None and self.used+n>self.cap:raise Limit
  self.used+=n
 def can(self,n):return self.cap is None or self.used+n<=self.cap

@dataclass(frozen=True)
class Factor:
 scope:tuple; entries:tuple
 @classmethod
 def make(cls,scope,entries):
  scope=tuple(scope)
  if len(set(scope))!=len(scope):raise ValueError("scope")
  rows=[];seen=set()
  for x,w in entries.items():
   x=tuple(x);w=F(w)
   if len(x)!=len(scope)or x in seen or w<0:raise ValueError("table")
   seen.add(x)
   if w:rows.append((x,w))
  return cls(scope,tuple(rows))
 def table(self):return dict(self.entries)
 def at(self,assignment):return dict(self.entries).get(tuple(assignment[i]for i in self.scope),F(0))
@dataclass(frozen=True)
class Relation:
 scope:tuple; rows:tuple
@dataclass(frozen=True)
class Edge:
 a:int;b:int;factor:Factor
@dataclass(frozen=True)
class Doc:
 final:int;edges:tuple

def factor(domains,scope,fun):
 return Factor.make(scope,{z:F(fun(*z))for z in product(*(domains[i]for i in scope))})

def project_join(domains,relations,keep,work):
 """Exact projected natural join: local rows can independently choose omitted
 coordinates. Returns consistent partial assignment or None.
 """
 kept=set(keep);rs=[]
 for R in relations:
  ids=[j for j,i in enumerate(R.scope)if i in kept]
  work.spend(len(R.rows)+1)
  rows=tuple(dict.fromkeys(tuple(x[j]for j in ids)for x in R.rows))
  if not rows:return None
  sc=tuple(R.scope[j]for j in ids)
  if sc:rs.append((sc,rows))
 def dfs(rs,a):
  work.spend(1)
  if not rs:return dict(a)
  vs={}
  for sc,rr in rs:
   for j,i in enumerate(sc):
    work.spend(len(rr))
    z={r[j]for r in rr}
    vs[i]=z if i not in vs else vs[i]&z
  if any(not v for v in vs.values()):return None
  i=min(vs,key=lambda i:(len(vs[i]),i))
  for v in domains[i]:
   if v not in vs[i]:continue
   a[i]=v;nxt=[];ok=True
   for sc,rr in rs:
    if i not in sc:nxt.append((sc,rr));continue
    j=sc.index(i);work.spend(len(rr));r=tuple(dict.fromkeys(x[:j]+x[j+1:]for x in rr if x[j]==v))
    if not r:ok=False;break
    if len(sc)>1:nxt.append((sc[:j]+sc[j+1:],r))
   if ok:
    z=dfs(nxt,a)
    if z is not None:return z
   del a[i]
  return None
 return dfs(rs,{})

def disagreement(relations,projected,work):
 vals=defaultdict(set)
 for R in relations:
  row=None
  for z in R.rows:
   work.spend(1)
   if all(i not in projected or projected[i]==v for i,v in zip(R.scope,z)):row=z;break
  if row is None:raise AssertionError("join witness")
  for i,v in zip(R.scope,row):vals[i].add(v)
 return frozenset(i for i,v in vals.items()if len(v)>1)

def min_product_hit(sizes,sets,work):
 """Exact least multiplicative domain cardinality hitting set.
 Positive integral domain sizes; tie smallest cardinality then index order.
 """
 C=tuple(set(s)for s in sets)
 if any(not s for s in C):raise ValueError("empty conflict")
 best=None;bestkey=None
 def dfs(p,cost,left):
  nonlocal best,bestkey
  work.spend(1)
  key=(cost,len(p),tuple(sorted(p)))
  if bestkey is not None and key>=bestkey:return
  if not left:best=frozenset(p);bestkey=key;return
  s=min(left,key=lambda s:(len(s),tuple(sorted(s))))
  for i in sorted(s,key=lambda i:(sizes[i],i)):
   dfs(p|{i},cost*sizes[i],[a for a in left if i not in a])
 dfs(set(),1,list(C))
 return best

def minimum_refinement(domains,relations,retained,work):
 """For a *specific inconsistent maximum witness*, find minimal outer
 profile cardinality restoration excluding simultaneous local maxima.
 Exact separation by projected join; not a global best refinement theorem.
 """
 retained=frozenset(retained);R=frozenset();conflicts=[]
 while True:
  w=project_join(domains,relations,retained|R,work)
  if w is None:
   if not R:raise ValueError("already inconsistent retained profile")
   return R,len(conflicts)
  D=disagreement(relations,w,work)
  if not D:return None,len(conflicts) # full consensus (not an inconsistent witness)
  if D&(retained|R):raise AssertionError("retained inconsistency")
  conflicts.append(D)
  R=min_product_hit(tuple(map(len,domains)),conflicts,work)

def eliminate(domains,factors,work,fixed=None):
 """Exact joint maximum of a product of nonnegative local factors.
 Dense-bucket size preflight; variable order minimizes actual induced table
 cardinality upper. Expected physical time is not implied. Returns full
 assignment and value or Limit before next unaffordable bucket.
 """
 dom=[(fixed[i],)if fixed and i in fixed else tuple(d)for i,d in enumerate(domains)]
 groups=Counter(factors);work.spend(sum(1+len(f.entries)*(1+2*n.bit_length()) for f,n in groups.items()));tab=[(f.scope,{a:w**n for a,w in f.entries})for f,n in groups.items()];todo=set(range(len(dom)));back=[];peak=0;arith=0
 while todo:
  def width(i):
   s={j for sc,_ in tab if i in sc for j in sc}|{i}
   return prod(len(dom[j])for j in s),len(s),i
  v=min(todo,key=width);todo.remove(v);bucket=[x for x in tab if v in x[0]];tab=[x for x in tab if v not in x[0]]
  scope=tuple(sorted({j for sc,_ in bucket for j in sc}-{v}))
  n=prod(len(dom[j])for j in scope)
  # Charge table generation + factor products + backpointer output.
  cost=n*len(dom[v])*(1+len(bucket))+n
  work.spend(cost);peak=max(peak,n);out={};arg={}
  for z in product(*(dom[i]for i in scope)):
   a=dict(zip(scope,z));best=None;bv=None
   for x in dom[v]:
    a[v]=x;p=F(1)
    for sc,T in bucket:
     p*=T.get(tuple(a[i]for i in sc),F(0));arith+=1
     if not p:break
    if best is None or p>best:best=p;bv=x
   arg[z]=bv
   if best:out[z]=best
  tab.append((scope,out));back.append((v,scope,arg))
 value=F(1)
 for sc,T in tab:
  if sc:raise AssertionError("uneliminated")
  value*=T.get((),F(0))
 a={}
 for i,sc,arg in reversed(back):a[i]=arg[tuple(a[j]for j in sc)]
 return tuple(a[i]for i in range(len(dom))),value,dict(peak_bucket=peak,multiplies=arith)

class Problem:
 def __init__(self,domains,docs,price=(),deterministic=True):
  self.domains=tuple(tuple(d)for d in domains);self.n=len(domains)
  if any(not d or len(set(d))!=len(d)for d in self.domains):raise ValueError("domains")
  self.docs=tuple(Doc(d.final,tuple(sorted(d.edges,key=lambda e:(e.a,e.b))))for d in docs)
  self.price=tuple(price);self.det=deterministic
  for d in self.docs:
   if d.final<0 or any(not 0<=e.a<e.b<=d.final for e in d.edges):raise ValueError("DAG")
  self.factors=tuple(dict.fromkeys(self.price+tuple(e.factor for d in self.docs for e in d.edges)))
  for f in self.factors:
   if any(not 0<=i<self.n for i in f.scope):raise ValueError("scope")
   for x,w in f.entries:
    if any(v not in self.domains[i]for i,v in zip(f.scope,x)):raise ValueError("domain entry")
  self.tables={f:dict(f.entries)for f in self.factors}
  self.cache={};self.ledger=Counter()
  self.unit=sum(d.final+1+len(d.edges)for d in self.docs)+len(self.price)+1
  self.relevant=frozenset(i for f in self.factors for i in f.scope)
 def value(self,f,a):
  return self.tables[f].get(tuple(a[i]for i in f.scope),F(0))
 def eval(self,a,check=True):
  if len(a)!=self.n or any(z not in d for z,d in zip(a,self.domains)):raise ValueError("assignment")
  p=F(1)
  for f in self.price:p*=self.value(f,a)
  if not p:return None # infeasible by exact price/constraint gate
  for d in self.docs:
   z=[F(0)]*(d.final+1);z[0]=F(1)
   cnt=[0]*(d.final+1);cnt[0]=1
   for e in d.edges:
    w=self.value(e.factor,a)
    if w:
     z[e.b]+=w*z[e.a]
     if check and self.det:cnt[e.b]+=cnt[e.a]
   if check and self.det and cnt[-1]>1:raise ValueError("not deterministic on observed support")
   p*=z[-1]
  self.ledger["concrete_replays"]+=1
  return p
 def projection(self,f,S):
  ids=tuple(j for j,i in enumerate(f.scope)if i in S);key=f,ids
  if key in self.cache:self.ledger["projection_hits"]+=1;return self.cache[key]
  r={}
  for x,w in f.entries:
   z=tuple(x[j]for j in ids);y=r.get(z)
   if y is None or w>y[0]:r[z]=(w,[x])
   elif w==y[0]:y[1].append(x)
  out=(tuple(f.scope[j]for j in ids),{z:(v,Relation(f.scope,tuple(a)))for z,(v,a)in r.items()})
  self.cache[key]=out;self.ledger["projection_rows"]+=len(f.entries)
  return out
 def bound_work(self,S):
  S=frozenset(S)
  missing=sum(len(f.entries)for f in self.factors if (f,tuple(j for j,i in enumerate(f.scope)if i in S))not in self.cache)
  profiles=prod(len(self.domains[i])for i in S)
  # include one extra full witness-profile sweep.
  return missing+(profiles+1)*self.unit
 def direct_work(self):
  return prod(len(self.domains[i])for i in self.relevant)*self.unit
 def relaxed(self,S,work):
  """Monotone upper over retained-coordinate profiles, local forgotten
  variables independent per edge/price use. Positive maximum witness."""
  S=tuple(sorted(set(S)));cost=self.bound_work(S);work.spend(cost)
  pro={f:self.projection(f,S)for f in self.factors}
  def get(f,a):
   sc,r=pro[f];return r.get(tuple(a[i]for i in sc),(F(0),None))
  def dscore(d,a,witness=False):
   L=d.final+1;mass=[F(0)]*L;path=[F(0)]*L;pred=[None]*L
   mass[0]=path[0]=F(1);W=[]
   for e in d.edges:
    w,rel=get(e.factor,a)
    if witness:W.append((e,w,rel))
    z=mass[e.a]*w
    if self.det:
     if z>mass[e.b]:mass[e.b]=z
    else:mass[e.b]+=z
    v=path[e.a]*w
    if v>path[e.b]:path[e.b]=v;pred[e.b]=e
   if not witness:return mass[-1]
   paths=[];rels=[]
   if mass[-1]:
    p=d.final
    while p:
     e=pred[p]
     if e is None:raise AssertionError("path")
     paths.append(e.factor);p=e.a
    paths.reverse()
    if self.det:rels=[get(f,a)[1]for f in paths]
    else:
     # Every edge lying on any positive complete path must attain its
     # relaxed factor maximum for sum-product equality. No path enum.
     live=[False]*L;live[-1]=True
     for e,w,rel in reversed(W):
      if w and live[e.b]:live[e.a]=True
     rels=[rel for e,w,rel in W if w and mass[e.a] and live[e.b]]
   return mass[-1],tuple(paths),tuple(rels)
  best=F(-1);ba=None
  for z in product(*(self.domains[i]for i in S)):
   a=dict(zip(S,z));p=F(1)
   for f in self.price:p*=get(f,a)[0]
   if p:
    for d in self.docs:p*=dscore(d,a)
   self.ledger["profiles"]+=1
   if p>best:best=p;ba=a
  out=dict(upper=best,retained=S,fixed=ba,relations=(),path_factors=())
  if best:
   R=[];P=list(self.price)
   for f in self.price:R.append(get(f,ba)[1])
   p=F(1)
   for f in self.price:p*=get(f,ba)[0]
   for d in self.docs:
    z,paths,rels=dscore(d,ba,True);p*=z;P.extend(paths);R.extend(rels)
   if p!=best or any(r is None for r in R):raise AssertionError("witness")
   out.update(relations=tuple(dict.fromkeys(R)),path_factors=tuple(P))
  return out
 def direct(self,work):
  work.spend(self.direct_work());best=None;ba=None
  ids=tuple(sorted(self.relevant));base=[d[0]for d in self.domains]
  for profile in product(*(self.domains[i]for i in ids)):
   a=list(base)
   for i,x in zip(ids,profile):a[i]=x
   a=tuple(a);z=self.eval(a)
   if z is not None and (best is None or z>best):best=z;ba=a
  return ba,best

 def solve(self,*,max_profile_units=None,max_join_units=None,max_ve_units=None,
           max_refinements=None,seed=None,try_path=True,adaptive_direct=True,max_replay_units=None):
  """Exact if the certified gap closes. Otherwise real feasible lower and
  mathematically valid upper, or unresolved feasibility. Explicit work
  caps are abstract operations, not physical wall/bit/RSS guarantees."""
  pw,jw,vw,rw=Work(max_profile_units),Work(max_join_units),Work(max_ve_units),Work(max_replay_units)
  inc=None;best=None;upper=None;S=frozenset();trace=[];stop="";feas_unknown=False
  def offer(a):
   nonlocal inc,best
   rw.spend(self.unit);z=self.eval(a)
   if z is not None and (inc is None or z>inc):inc=z;best=a
   return z
  if seed is not None:
   try:offer(tuple(seed))
   except Limit:feas_unknown=True
  if inc is None:
   try:
    # Exact positive-price feasibility with all available price relations.
    R=[Relation(f.scope,tuple(x for x,p in f.entries))for f in self.price]
    a=project_join(self.domains,R,range(self.n),jw)
    if a is None:return dict(assignment=None,lower=None,upper=None,infeasible=True,complete=True,stop="price_infeasible",trace=[])
    offer(tuple(a.get(i,d[0])for i,d in enumerate(self.domains)))
   except Limit:feas_unknown=True
  while True:
   nextcost=self.bound_work(S)
   if adaptive_direct and self.direct_work()<=nextcost and pw.can(self.direct_work()):
    a,z=self.direct(pw);best,inc=a,z;upper=z;stop="direct";break
   try:w=self.relaxed(S,pw)
   except Limit:
    stop="profile_budget";break
   u=w["upper"]
   if upper is not None and u>upper:raise AssertionError("nonmonotone")
   upper=u;item={"retained":tuple(sorted(S)),"upper":u,"lower_before":inc,"fixed":dict(w["fixed"])};trace.append(item)
   if inc is not None and inc==upper:stop="bound_closed";break
   if not upper:stop="zero_bound";break
   R=w["relations"];P=w["path_factors"]
   try:
    j=project_join(self.domains,R,range(self.n),jw)
   except Limit:
    stop="consensus_budget";break
   if j is not None:
    a=tuple(j.get(i,w["fixed"].get(i,d[0]))for i,d in enumerate(self.domains))
    try:z=offer(a)
    except Limit:stop="consensus_replay_budget";break
    if z!=upper:raise AssertionError("bad consensus")
    stop="consensus";break
   if try_path:
    try:
     a,z,cert=eliminate(self.domains,P,vw,w["fixed"])
     item["path_proposal"]=(a,z,cert)
     if z:
      full=offer(a)
      if full is None or full<z or(self.det and full!=z):raise AssertionError("path bound")
    except Limit:item["path_deferred"]=True
   if inc is not None and inc==upper:stop="path_closed";break
   if max_refinements is not None and len(trace)-1>=max_refinements:stop="refinement_cap";break
   try:r,h=minimum_refinement(self.domains,R,S,jw)
   except Limit:
    stop="refinement_budget";break
   if r is None or not r or r&S:raise AssertionError("inconsistent refinement")
   item["restore"]=tuple(sorted(r));item["separating_conflicts"]=h
   S=S|r
  complete=(inc is not None and upper is not None and inc==upper)or(stop=="direct"and inc is None)
  return dict(assignment=best,lower=inc,upper=upper,infeasible=stop=="direct"and inc is None,complete=complete,
   stop=stop,trace=trace,profile_units=pw.used,join_units=jw.used,ve_units=vw.used,replay_units=rw.used,ledger=dict(self.ledger),feasibility_unknown=feas_unknown and inc is None)

def path_constraints(domains,events,price=(),*,max_compile_units=None):
 """Compile a caller-proved desired typed path (including initial/reset
 compatibility). Each event is (local scope, exact evaluator), evaluator
 returns (transition/initial compatibility, observed conditional mass).
 It never reads a future target as a *deployment feature*. This is FIT path
 synthesis; choosing desired state path is distinct from true global search.
 """
 work=Work(max_compile_units);hard=[];prob=[]
 for sc,fn in events:
  sc=tuple(sc);work.spend(prod(len(domains[i])for i in sc))
  yes={};z={}
  for a in product(*(domains[i]for i in sc)):
   ok,p=fn(*a);p=F(p)
   if not 0<=p<=1:raise ValueError("local probability")
   if ok:
    yes[a]=F(1)
    if p:z[a]=p
  hard.append(Factor.make(sc,yes));prob.append(Factor.make(sc,z))
 return dict(hard=tuple(price)+tuple(hard),score=tuple(price)+tuple(prob),compile_units=work.used)

def round_even(z,shift):
 if shift<=0:return z<<(-shift)
 a,b=divmod(z,1<<shift);d=1<<shift
 return a+int(2*b>d or 2*b==d and a%2!=0)
def quantized(z,shift,lo,hi):
 if lo>hi:raise ValueError("bounds")
 return min(hi,max(lo,round_even(z,shift)))
def ceildiv(a,b):return -((-a)//b)
def preimage(q,shift,lo,hi):
 """Exact integer accumulator interval of clamped round-to-even dyadic.
 None endpoint = unbounded; None return = empty. No fitting threshold.
 """
 if not lo<=q<=hi:return None
 if lo==hi:return (None,None)
 if shift<0:
  d=1<<(-shift)
  if q==lo:return (None,lo//d)
  if q==hi:return (ceildiv(hi,d),None)
  return (q//d,q//d)if q%d==0 else None
 d=1<<shift;L=(2*q-1)*d;U=(2*q+1)*d
 l=ceildiv(L,2)if q%2==0 else L//2+1
 u=U//2 if q%2==0 else ceildiv(U,2)-1
 return (None if q==lo else l,None if q==hi else u)

def within(x,r):
 return r is not None and (r[0]is None or x>=r[0])and(r[1]is None or x<=r[1])
def affine_bound(domains,coeff,bias,partial):
 """Sharp extrema of an integer affine accumulator on an independent
 finite coordinate box. Range intersection is necessary, not generally
 sufficient (holes/subset-sum). No assumption of continuous weights."""
 if len(domains)!=len(coeff):raise ValueError("length")
 l=u=bias
 for i,c in enumerate(coeff):
  v=(partial[i],)if i in partial else domains[i]
  L,H=min(v),max(v);a,b=c*L,c*H;l+=min(a,b);u+=max(a,b)
 return l,u
def range_disjoint(a,b):
 if b is None:return True
 return (b[0]is not None and a[1]<b[0])or(b[1]is not None and a[0]>b[1])
def blend_allowed(h,target,den,shift,lo,hi,u_values,n_values):
 """Compact exact allowed candidate n interval for each discrete u in
 accumulator z=(den−u)*h+u*n. State precision is an actual argument.
 This is a path constraint builder, not a smooth surrogate or fit to QDR.
 """
 out={};r=preimage(target,shift,lo,hi)
 if r is None:return out
 for u in u_values:
  c=(den-u)*h
  if not u:
   if within(c,r):out[u]=tuple(n_values)
   continue
  A,B=r
  if u<0:
   # Multiply inequalities by −1 so divisor positive.
   A,B=(None if B is None else -B),(None if A is None else -A);c=-c;k=-u
  else:k=u
  L=None if A is None else ceildiv(A-c,k);H=None if B is None else (B-c)//k
  v=tuple(n for n in n_values if (L is None or n>=L)and(H is None or n<=H))
  if v:out[u]=v
 return out
