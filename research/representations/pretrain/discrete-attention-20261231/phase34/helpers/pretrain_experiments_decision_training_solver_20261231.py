"""Exact integer decision training for proper finite native mixtures.

Generic complete linear MAP constraints, normalized linear-fractional
likelihood terms, actual-resource predicates and safe box lower bound.
No assumptions about the training corpus. Integer arithmetic throughout;
optional exact factor comparator is injectable for large positive products.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
import math,heapq,time
def dot(a,t):return sum(x*y for x,y in zip(a,t))
def integerize(a):
 a=tuple(map(F,a));d=math.lcm(*(x.denominator for x in a));z=tuple(x.numerator*(d//x.denominator)for x in a)
 g=math.gcd(*z)
 return tuple(x//g for x in z)if g else z
@dataclass(frozen=True)
class Cut:
 a:tuple[int,...]
 need:int=0
 def __post_init__(self):assert self.need in(0,1)
 @staticmethod
 def from_margin(a,strict=False):return Cut(integerize(a),int(strict))
 def satisfied(self,t):return dot(self.a,t)>=self.need
@dataclass
class Row:
 cuts:tuple[Cut,...]
 weight:int=1
 impossible:bool=False
 # Optional exact separator: returns (True/False/None, violated Cut or None).
 # None is unresolved; known cuts alone never certify a positive.
 separator:object=None
 def correct(self,t):
  if self.impossible or any(not c.satisfied(t)for c in self.cuts):return False
  if self.separator is None:return True
  ok,c=self.separator(t)
  if c is not None:
   assert not c.satisfied(t)and ok is False
   self.cuts=tuple(dict.fromkeys((*self.cuts,c)))
  return ok
@dataclass(frozen=True)
class Term:
 a:tuple[int,...]
 b:tuple[int,...]
 weight:int=1
 # Common scaling constants of a,b cancel against reference at every t.
 def ratio(self,t):return F(dot(self.a,t),dot(self.b,t))
def tighten(lo,hi,D):
 l=list(lo);u=list(hi)
 if any(x>y or x<0 for x,y in zip(l,u))or sum(l)>D or sum(u)<D:return None
 while True:
  L=sum(l);U=sum(u);nl=[max(x,D-U+y)for x,y in zip(l,u)];nu=[min(y,D-L+x)for x,y in zip(l,u)]
  if any(x>y for x,y in zip(nl,nu)):return None
  if l==nl and u==nu:return tuple(l),tuple(u)
  l,u=nl,nu
def optimize_linear(c,lo,hi,D,maximize=True):
 t=list(lo);r=D-sum(lo)
 for j in sorted(range(len(c)),key=lambda j:(c[j],j),reverse=maximize):
  n=min(r,hi[j]-lo[j]);t[j]+=n;r-=n
  if not r:break
 assert r==0
 return dot(c,t),tuple(t)
def frac_extreme(a,b,lo,hi,D,maximize=True):
 # Exact finite Dinkelbach on bounded integer simplex. Each linear optimum
 # integral; strict improvement in actual rational ratio or exact termination.
 _,t=optimize_linear(a,lo,hi,D,maximize)
 n=dot(a,t);d=dot(b,t);assert d>0
 steps=0
 while True:
  c=tuple(x*d-y*n for x,y in zip(a,b));z,v=optimize_linear(c,lo,hi,D,maximize)
  steps+=1
  if z==0:return F(n,d),t,steps
  assert z>0 if maximize else z<0
  nn=dot(a,v);dd=dot(b,v);assert dd>0 and ((nn*d>n*dd)==maximize)
  n,d,t=nn,dd,v
def factor_sign(f):
 # Exact reference arbitrary-int consumer; caller may inject certified
 # interval/fallback comparator to avoid materializing huge product.
 A=[pow(x,n)for x,n in f.items()if n>0 and x!=1];B=[pow(x,-n)for x,n in f.items()if n<0 and x!=1]
 p=math.prod(A);q=math.prod(B);return (p>q)-(p<q)
def addfactor(C,n,d,w=1):
 assert n>0 and d>0
 g=math.gcd(n,d);n//=g;d//=g
 if n>1:C[n]+=w
 if d>1:C[d]-=w
class Likelihood:
 def __init__(self,terms,ref,cmp=factor_sign):
  C=Counter()
  for t in terms:
   assert t.weight>0 and all(v>=0 for v in t.a)and all(v>0 for v in t.b)
   # Optional caller supplies already reduced integer forms; merge exact forms.
   C[(t.a,t.b)]+=t.weight
  self.T=[Term(a,b,w)for(a,b),w in C.items()];self.ref=tuple(ref);self.cmp=cmp
  self.R=[(dot(t.a,ref),dot(t.b,ref))for t in self.T];assert all(a>0 and b>0 for a,b in self.R)
  self.N=sum(t.weight for t in self.T)
 def factors(self,t):
  C=Counter()
  for x,(a,b)in zip(self.T,self.R):
   addfactor(C,dot(x.a,t),a,x.weight);addfactor(C,b,dot(x.b,t),x.weight)
  return C
 def zero(self,t):return any(dot(x.a,t)==0 for x in self.T)
 def sign(self,t):return -1 if self.zero(t) else self.cmp(self.factors(t))
 def compare(self,t,u):
  z,w=self.zero(t),self.zero(u)
  if z or w:return int(w)-int(z)
  C=self.factors(t);C.subtract(self.factors(u));return self.cmp(C)
 def box_upper(self,l,u,D):
  C=Counter()
  for x,(a,b)in zip(self.T,self.R):
   p,_,_=frac_extreme(x.a,x.b,l,u,D,True)
   if not p:return -1
   addfactor(C,p.numerator*b,p.denominator*a,x.weight)
  return self.cmp(C)
 def coupled_amgm_upper(self,l,u,D):
  # Necessary sum_i w_i (F_i(t)/F_i(ref)-1)>=0. Signed numerator
  # divided by positive bounded denominator; convex two-slope majorant
  # on exact numerator range via chord. Shared affine bound.
  A=[F(0)]*len(l);c=F(0)
  for t,(n,d)in zip(self.T,self.R):
   x=tuple(F(a*d,n)-b for a,b in zip(t.a,t.b))
   L,_=optimize_linear(t.b,l,u,D,False);U,_=optimize_linear(t.b,l,u,D,True);assert L>0
   m,_=optimize_linear(x,l,u,D,False);M,_=optimize_linear(x,l,u,D,True)
   h=lambda z:max(z/L,z/U)
   if m==M:c+=t.weight*h(m);continue
   s=(h(M)-h(m))/(M-m);r=h(m)-s*m;c+=t.weight*r
   for j,v in enumerate(x):A[j]+=t.weight*s*v
  v,_=optimize_linear(A,l,u,D,True)
  return c+v # negative proves likelihood constraint impossible
 def line(self,t,a,b,delta):
  # Exact grouped affine ratio factors for a one-dimensional ticket transfer.
  C=Counter()
  for x,(n,d)in zip(self.T,self.R):
   N=dot(x.a,t)+delta*(x.a[b]-x.a[a]);D=dot(x.b,t)+delta*(x.b[b]-x.b[a]);assert N>=0 and D>0
   if not N:return -1
   addfactor(C,N,n,x.weight);addfactor(C,d,D,x.weight)
  return self.cmp(C)
def activation_lb(lo,hi,D,fixed,costs):
 mandatory=[j for j,v in enumerate(lo)if v>0];base=fixed+sum(costs[j]for j in mandatory);R=max(0,D-sum(hi[j]for j in mandatory))
 if not R:return base
 # Exact minimum additive private support activation cover; truncated capacity.
 dp=[None]*(R+1);dp[0]=0
 for j in range(len(lo)):
  if lo[j] or not hi[j]:continue
  v=dp[:]
  for i,x in enumerate(dp):
   if x is None:continue
   k=min(R,i+hi[j]);z=x+costs[j]
   if v[k]is None or z<v[k]:v[k]=z
  dp=v
 return math.inf if dp[R]is None else base+dp[R]
def row_range(row,l,u,D):
 if row.impossible:return False,False
 certain=row.separator is None
 for c in row.cuts:
  mx,_=optimize_linear(c.a,l,u,D,True)
  if mx<c.need:return False,False
  if certain:
   mn,_=optimize_linear(c.a,l,u,D,False)
   if mn<c.need:certain=False
 return True,certain
def ceildiv(a,b):assert b>0;return -((-a)//b)
def line_interval(row,t,a,b,L,U):
 if row.impossible:return None
 h,k=L,U
 for c in row.cuts:
  m=dot(c.a,t);s=c.a[b]-c.a[a]
  if s>0:h=max(h,ceildiv(c.need-m,s))
  elif s<0:k=min(k,(m-c.need)//(-s))
  elif m<c.need:return None
  if h>k:return None
 return h,k
def line_counts(rows,t,a,b,L,U):
 diff=[0]*(U-L+2)
 for r in rows:
  I=line_interval(r,t,a,b,L,U)
  if I is not None:
   l,u=I;diff[l-L]+=r.weight;diff[u-L+1]-=r.weight
 out=[];s=0
 for v in diff[:-1]:s+=v;out.append(s)
 return out
def cache_line_rows(rows,t):
 return [(r.weight,tuple((c.a,dot(c.a,t)-c.need)for c in r.cuts))for r in rows if not r.impossible]
def cached_line_counts(rows,a,b,L,U):
 diff=[0]*(U-L+2)
 for weight,cs in rows:
  h,k=L,U
  for v,m in cs:
   s=v[b]-v[a]
   if s>0:h=max(h,ceildiv(-m,s))
   elif s<0:k=min(k,m//(-s))
   elif m<0:h=k+1;break
   if h>k:break
  if h<=k:diff[h-L]+=weight;diff[k-L+1]-=weight
 out=[];s=0
 for v in diff[:-1]:s+=v;out.append(s)
 return out
def eval_count(rows,t):
 z=unknown=0
 for r in rows:
  k=r.correct(t)
  if k is True:z+=r.weight
  elif k is None:unknown+=r.weight
 return z,unknown
class Search:
 def __init__(self,rows,likelihood,D,lo,hi,resource=lambda t:0,resource_lb=lambda l,u:0,cap=math.inf):
  self.rows=rows;self.lik=likelihood;self.D=D;self.lo=tuple(lo);self.hi=tuple(hi);self.res=resource;self.lb=resource_lb;self.cap=cap
  self.stats=Counter()
 def valid(self,t):
  return len(t)==len(self.lo)and sum(t)==self.D and all(l<=v<=u for l,v,u in zip(self.lo,t,self.hi))
 def solve(self,incumbent,node_limit=None,seconds=None,amgm=True,ratio_bound=True):
  st=time.perf_counter();base=tuple(incumbent);assert self.valid(base)and self.res(base)<=self.cap and self.lik.sign(base)>=0
  best,un=eval_count(self.rows,base);assert un==0
  bt=base;serial=0;root=tighten(self.lo,self.hi,self.D);assert root is not None
  N=sum(r.weight for r in self.rows);Q=[(-N,serial,*root)];unresolved=0;stats=Counter()
  while Q:
   if node_limit is not None and stats['nodes']>=node_limit:break
   if seconds is not None and time.perf_counter()-st>=seconds:break
   old,_,l,u=heapq.heappop(Q);upper=-old
   if upper<=best:stats['parent_prune']+=1;continue
   stats['nodes']+=1
   if self.lb(l,u)>self.cap:stats['resource_prune']+=1;continue
   possible=guaranteed=0
   for r in self.rows:
    p,c=row_range(r,l,u,self.D);possible+=r.weight*int(p);guaranteed+=r.weight*int(c)
   if possible<=best:stats['decision_prune']+=1;continue
   if l==u:
    stats['leaf']+=1
    if self.res(l)>self.cap or self.lik.sign(l)<0:stats['leaf_constraint']+=1;continue
    v,z=eval_count(self.rows,l)
    if z:unresolved=max(unresolved,v+z);stats['oracle_unresolved']+=1
    if v>best and not z:best=v;bt=l;stats['incumbents']+=1
    continue
   if ratio_bound and self.lik.box_upper(l,u,self.D)<0:stats['ratio_prune']+=1;continue
   if amgm and self.lik.coupled_amgm_upper(l,u,self.D)<0:stats['amgm_prune']+=1;continue
   j=max(range(len(l)),key=lambda j:(u[j]-l[j],-j));m=(l[j]+u[j])//2;assert l[j]<u[j]
   v=list(u);v[j]=m;w=list(l);w[j]=m+1
   for a,b in ((l,v),(w,u)):
    z=tighten(a,b,self.D)
    if z is not None:serial+=1;heapq.heappush(Q,(-possible,serial,*z))
   stats['branch']+=1
  U=max([best,unresolved]+[-x[0]for x in Q]);return dict(t=bt,correct=best,upper=U,exact=U==best,wall=time.perf_counter()-st,stats=dict(stats),pending=len(Q))
 def transfer(self,incumbent,seconds=None):
  # Full all-pair line interval search, exact best correct on offered union.
  # For incomplete separator rows, counts are upper bounds; actual feasible
  # contenders call exact separator at candidate. Never accept unresolved.
  st=time.perf_counter();base=tuple(incumbent);assert self.valid(base)and self.res(base)<=self.cap and self.lik.sign(base)>=0
  baseline,un=eval_count(self.rows,base);assert not un
  proposals=[];max_possible=baseline;line_checks=0;skipped=0
  cache=cache_line_rows(self.rows,base);all_upper=sum(w for w,c in cache);incomplete=False
  for a in range(len(base)):
   for b in range(a+1,len(base)):
    L=max(base[a]-self.hi[a],self.lo[b]-base[b]);U=min(base[a]-self.lo[a],self.hi[b]-base[b]);assert L<=0<=U
    if L==U:continue
    if seconds is not None and time.perf_counter()-st>=seconds:incomplete=True;break
    C=cached_line_counts(cache,a,b,L,U);line_checks+=1
    for d,v in enumerate(C,L):
     if not d or v<=baseline:skipped+=1;continue
     max_possible=max(max_possible,v);proposals.append((v,a,b,d))
   if incomplete:break
  proposals.sort(key=lambda r:(-r[0],r[1],r[2],r[3]))
  best=baseline;bt=base;processed=0;unresolved=all_upper if incomplete else 0;resource_fail=0;lik_fail=0
  for j,(u,a,b,d)in enumerate(proposals):
   if u<=best:break
   if seconds is not None and time.perf_counter()-st>=seconds:unresolved=max(unresolved,u);break
   t=list(base);t[a]-=d;t[b]+=d;t=tuple(t);processed+=1
   if self.res(t)>self.cap:resource_fail+=1;continue
   if self.lik.line(base,a,b,d)<0:lik_fail+=1;continue
   v,z=eval_count(self.rows,t)
   if z:unresolved=max(unresolved,v+z)
   elif v>best:best=v;bt=t
  upper=max(best,unresolved);return dict(t=bt,correct=best,upper=upper,exact=upper==best,baseline=baseline,raw_line_upper=max_possible,lines=line_checks,line_compilation_complete=not incomplete,proposals=len(proposals),processed=processed,
   resource_fail=resource_fail,lik_fail=lik_fail,skipped_no_decision_gain=skipped,wall=time.perf_counter()-st)
def prefix_mode(alphabet,prefix_mass,stop_mass,exclude=(),seconds=None):
 """Exact tie-min mode of positive proper stopped law on finite byte alphabet.
 Return best complete word, probability and certified flag; no beam or depth cap.
 """
 st=time.perf_counter();A=tuple(sorted(set(alphabet)));assert A
 E=set(exclude);best=b''
 while best in E:best+=bytes([A[0]])
 p=F(stop_mass(best));assert p>0
 H=[(-F(prefix_mass(b'')),b'')];nodes=0
 while H:
  if seconds is not None and time.perf_counter()-st>=seconds:return best,p,False,nodes
  mm,x=heapq.heappop(H);m=-mm
  if m<p:break
  nodes+=1;s=F(stop_mass(x));assert 0<=s<=m
  if x not in E and (s>p or(s==p and x<best)):best,p=x,s
  for y in A:
   z=x+bytes([y]);v=F(prefix_mass(z));assert 0<=v<=m
   if v>=p:heapq.heappush(H,(-v,z))
 return best,p,True,nodes

