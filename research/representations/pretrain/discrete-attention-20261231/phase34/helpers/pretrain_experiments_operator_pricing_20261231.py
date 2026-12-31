"""Exact signed raw-event pricing functional and rational outer dual certificate.
No corpus or provider assumptions beyond declared proper input-only law.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
import math,time
@dataclass(frozen=True)
class Event:
 kind:str
 raw:bytes
 def __post_init__(self):assert self.kind in('stop','prefix')and isinstance(self.raw,bytes)
 def contains(self,y):return y==self.raw if self.kind=='stop'else y.startswith(self.raw)
def reward_compile(margins,anchors):
 # margins: (observable_context, plus_event, minus_event, nonnegative dual)
 # anchors: (observable_context, target, positive anchor mass, sampleweight, dual)
 R=defaultdict(F)
 for x,p,n,l in margins:
  l=F(l);assert l>=0;R[x,p]+=l;R[x,n]-=l
 for x,y,p,w,l in anchors:
  p=F(p);w=F(w);l=F(l);assert p>0 and w>0 and l>=0
  R[x,Event('stop',y)]+=l*w/p
 return {k:v for k,v in R.items()if v}
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def value(y,events):return sum(w for e,w in events.items()if e.contains(y))
def event_extreme(events,alphabet=tuple(range(256)),maximize=True):
 # Exact deterministic price for a single context across ALL finite strings.
 # Finite weighted cylinder/singleton trie; outside-child branch constant reward.
 A=tuple(sorted(set(alphabet)));assert all(0<=b<=255 for b in A)
 allow=set(A);s=[{}];p=[F(0)];q=[F(0)]
 for e,w in events.items():
  w=F(w);assert isinstance(e,Event)
  if any(b not in allow for b in e.raw):continue # unreachable event under declared alphabet
  u=0
  for b in e.raw:
   if b not in s[u]:s[u][b]=len(s);s.append({});p.append(F(0));q.append(F(0))
   u=s[u][b]
  if e.kind=='prefix':p[u]+=w
  else:q[u]+=w
 best=None;witness=None;stack=[(0,b'',F(0))]
 def offer(v,y):
  nonlocal best,witness
  if best is None or ((v>best)if maximize else(v<best))or(v==best and y<witness):best,witness=v,y
 while stack:
  u,h,v=stack.pop();v+=p[u];offer(v+q[u],h)
  b=next((b for b in A if b not in s[u]),None)
  if b is not None:offer(v,h+bytes([b]))
  for b,j in s[u].items():stack.append((j,h+bytes([b]),v))
 assert best is not None and value(witness,events)==best
 return best,witness,len(s)
def reward_extremes(R,alphabet=tuple(range(256))):
 # Group identical actual observable contexts BEFORE maximizing/minimizing.
 G=defaultdict(lambda:defaultdict(F))
 for (x,e),v in R.items():G[x][e]+=F(v)
 lo=hi=F(0);w={};nodes=0
 for x,a in G.items():
  l,y,n=event_extreme(a,alphabet,False);u,z,m=event_extreme(a,alphabet,True);assert n==m
  lo+=l;hi+=u;w[x]=(l,y,u,z);nodes+=n
 return lo,hi,w,nodes
def evaluate_reward(R,mass,fee=0,eta=0,D=1,nu=0,oracle=None):
 # Per-event interval valid even with dependencies; optional exact joint
 # observer can give tighter interval externally. Signed multiplication.
 v=w=F(0)
 for (x,e),c in R.items():
  c=F(c);z=mass(x,e)
  if isinstance(z,(tuple,list)):l,u=map(F,z)
  else:l=u=F(z)
  assert 0<=l<=u<=1
  v+=c*(l if c>=0 else u);w+=c*(u if c>=0 else l)
 if oracle is not None:
  l,u=map(F,oracle);v=max(v,l);w=min(w,u)
 assert v<=w
 cost=F(eta)*F(fee)/D+F(nu);assert F(eta)>=0 and F(fee)>=0 and D>0
 return v-cost,w-cost
def omitted_reward_bound(known,unknown_mass,event_min,event_max):
 # Positive omitted probability mass δ, possibly interval. Whole signed
 # deterministic observer bound, not independent event double-counting.
 if isinstance(unknown_mass,(tuple,list)):a,b=map(F,unknown_mass)
 else:a=b=F(unknown_mass)
 l=F(event_min);u=F(event_max);assert 0<=a<=b<=1 and l<=u
 return F(known)+min(a*l,b*l),F(known)+max(a*u,b*u)
@dataclass
class Candidate:
 name:object
 fee:F
 mass:object
 # Optional exact or narrower certified interval fallback on same column.
 refine:object=None
@dataclass
class Dual:
 D:int
 rhs:tuple
 lam:tuple
 nu:F
 zcols:tuple
 objectives:tuple
 def __post_init__(self):
  self.rhs=tuple(map(F,self.rhs));self.lam=tuple(map(F,self.lam));self.nu=F(self.nu)
  self.zcols=tuple(tuple(map(F,a))for a in self.zcols);self.objectives=tuple(map(F,self.objectives))
  assert self.D>0 and len(self.rhs)==len(self.lam)and all(x>=0 for x in self.lam)
  assert len(self.zcols)==len(self.objectives)and all(len(x)==len(self.rhs)for x in self.zcols)
 def z_valid(self):return all(dot(self.lam,a)>=v for a,v in zip(self.zcols,self.objectives))
 def reduced(self,col):
  assert len(col)==len(self.lam)
  return -self.nu-dot(self.lam,tuple(map(F,col)))
 def base_upper(self):
  assert self.z_valid()
  return dot(self.lam,self.rhs)+self.nu*self.D
 def upper(self,known=(),missing_groups=(),trivial=None):
  """Known columns individually verified; missing groups (mass cap,reduced upper).
  Provide only true upper bounds and disjoint/exhaustive missing universe groups.
  """
  assert self.z_valid()
  U=self.base_upper();R=max([F(0)]+[self.reduced(c)for c in known])
  # Known columns have total cap D; missing groups actual valid mass caps;
  # correction maximized over all nonnegative allocations sum≤D.
  G=[(self.D,R)]+[(int(m),F(r))for m,r in missing_groups]
  assert all(m>=0 for m,r in G)
  n=self.D
  for m,r in sorted(G,key=lambda z:z[1],reverse=True):
   if r<=0 or not n:break
   q=min(n,m);U+=q*r;n-=q
  return min(U,F(trivial))if trivial is not None else U
def finite_price(candidates,R,eta,D,nu,alphabet=tuple(range(256)),seconds=None):
 """Resource-aware exact finite-menu pricing: law callbacks only if upper can beat incumbent.
 Interval outputs never turn into exact claimed optimum unless price bound closes.
 """
 assert F(eta)>=0 and D>0
 st=time.perf_counter();l,u,_,nodes=reward_extremes(R,alphabet);Q=[]
 for i,c in enumerate(candidates):
  fee=F(c.fee);assert fee>=0;U=u-F(eta)*fee/D-F(nu);Q.append((U,i,c))
 Q.sort(key=lambda a:(-a[0],a[1]))
 best=None;name=None;pending=[];stats=Counter()
 for k,(bound,i,c)in enumerate(Q):
  if best is not None and bound<=best:stats['oracle_pruned']+=1;continue
  if seconds is not None and time.perf_counter()-st>=seconds:
   pending.extend(a[0]for a in Q[k:]);break
  a,b=evaluate_reward(R,c.mass,c.fee,eta,D,nu,(l,u));stats['evaluated']+=1;assert b<=bound
  if best is None or a>best:best=a;name=c.name
  if a!=b and c.refine is not None and(b>best)and(seconds is None or time.perf_counter()-st<seconds):
   aa,bb=evaluate_reward(R,c.refine,c.fee,eta,D,nu,(l,u));stats['refined']+=1
   a=max(a,aa);b=min(b,bb);assert a<=b
   if a>best:best=a;name=c.name
  if a!=b:pending.append(b);stats['interval_unresolved']+=1
 if best is None:return dict(lower=None,upper=max(pending)if pending else None,certified=False,name=None,stats=dict(stats),trie_nodes=nodes,wall=time.perf_counter()-st)
 U=max([best]+pending);return dict(lower=best,upper=U,certified=U==best,name=name,stats=dict(stats),trie_nodes=nodes,wall=time.perf_counter()-st)

