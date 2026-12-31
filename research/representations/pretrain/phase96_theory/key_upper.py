"""Exact whole-raw upper for partial causal donor-key trajectories.
Known labeled prefix groups, unassigned donor singletons relaxed and
contracted by actual eligibility/match-type histogram. No raw fixture.
"""
from fractions import Fraction as F
from numbers import Rational
from collections import Counter
from bisect import bisect_left,bisect_right
from collections import defaultdict
from heapq import merge

class Refused(RuntimeError):pass

def exact(x):
 if isinstance(x,bool)or not isinstance(x,Rational):raise ValueError("exact rational required")
 return F(x)

class Meter:
 """Named records/work caps, not physical byte or wall ceilings."""
 def __init__(self,limits=None):self.limits={}if limits is None else dict(limits);self.count=Counter()
 def charge(self,k,n=1):
  z=self.count[k]+n
  if k in self.limits and z>self.limits[k]:raise Refused(k)
  self.count[k]=z

Z=F(0);O=F(1)
def uint(x):return isinstance(x,int)and not isinstance(x,bool)and x>=0
def intervals(t,K):
 q=min(t,K);return q*(2*t-q+1)//2

class Index:
 """Immutable observed-tape scorer index. Suffix order/LCP may use
 whole tape offline; EVERY donor range explicitly cuts p+l<=launch.
 No future source content participates in causal predictive law."""
 def __init__(self,raw,meter=None,cache_limit=0):
  if not isinstance(raw,bytes)or not uint(cache_limit):raise ValueError("source/index")
  self.raw=raw;self.N=n=len(raw);self.me=Meter()if meter is None else meter;self.cache_limit=cache_limit;self.cache={}
  self.me.charge("suffix_initial_cells",3*n);sa=list(range(n));r=list(raw);h=1
  while h<n:
   self.me.charge("suffix_sort_records",n)
   sa.sort(key=lambda i:(r[i],r[i+h]if i+h<n else -1));v=[0]*n;c=0;last=None
   for i in sa:
    k=r[i],r[i+h]if i+h<n else -1
    if last is not None and k!=last:c+=1
    v[i]=c;last=k
   r=v
   if c==n-1:break
   h*=2
  # n=0/1 special sorts already trivial.
  rank=[0]*n
  for j,p in enumerate(sa):rank[p]=j
  lcp=[0]*n;k=0
  for i in range(n):
   j=rank[i]
   if not j:k=0;continue
   p=sa[j-1]
   while i+k<n and p+k<n and raw[i+k]==raw[p+k]:
    self.me.charge("kasai_matches");k+=1
   lcp[j]=k;k=max(0,k-1)
  self.sa=tuple(sa);self.rank=tuple(rank);self.lcp0=tuple(lcp)
  b=1
  while b<n:b*=2
  self.B=b;self.me.charge("suffix_rmq_cells",2*b);M=[n+1]*(2*b);M[b:b+n]=lcp
  for i in range(b-1,0,-1):M[i]=min(M[2*i],M[2*i+1])
  self.M=tuple(M)
  # Static 2D merge-sort tree: SA interval × chronological p range.
  # Correct exact donor eligibility even with overlaps in suffix order.
  S=[()]*(2*b)
  for j,p in enumerate(sa):self.me.charge("suffix_range_cells");S[b+j]=(p,)
  for j in range(b-1,0,-1):
   z=len(S[2*j])+len(S[2*j+1]);self.me.charge("suffix_range_cells",z);S[j]=tuple(merge(S[2*j],S[2*j+1]))
  self.R=tuple(S)
 def _rmq(self,l,r):
  z=self.N+1;l+=self.B;r+=self.B
  while l<r:
   self.me.charge("suffix_rmq_visits")
   if l&1:z=min(z,self.M[l]);l+=1
   if r&1:r-=1;z=min(z,self.M[r])
   l//=2;r//=2
  return z
 def rank_lcp(self,l,r):
  if l==r:return self.N-self.sa[l]
  if l>r:l,r=r,l
  return self._rmq(l+1,r+1)
 def lcp(self,i,p):
  if not 0<=i<self.N or not 0<=p<self.N:raise ValueError("suffix position")
  return self.rank_lcp(self.rank[i],self.rank[p])
 def group(self,i,l):
  """All suffix ranks with exact physical first l bytes equal."""
  if not 0<=i<self.N or not 1<=l<=self.N-i:raise ValueError("prefix group")
  k=i,l
  if k in self.cache:self.me.charge("suffix_group_hits");return self.cache[k]
  r=self.rank[i]
  def first(l,r,right):
   # Locate the first/last LCP below l in an index interval, by
   # descending a min-pruned segment tree. O(log N) visited nodes.
   def rec(v,a,b):
    self.me.charge("suffix_boundary_visits")
    if b<=r0 or a>=r1 or self.M[v]>=l:return None
    if b-a==1:return a
    c=(a+b)//2;children=((2*v,a,c),(2*v+1,c,b))
    if right:children=children[::-1]
    for w,d,e in children:
     z=rec(w,d,e)
     if z is not None:return z
    return None
   r0,r1=r;return rec(1,0,self.B)
  L=first(l,(1,r+1),True);R=first(l,(r+1,self.N),False)
  T=0 if L is None else L,self.N if R is None else R
  if self.cache_limit and len(self.cache)<self.cache_limit:
   # Cache admission is optional. A named cache cap is not refusal
   # of the mathematical answer, just recomputation on next use.
   try:self.me.charge("suffix_group_cache_records")
   except Refused:pass
   else:self.cache[k]=T
  return T
 def extreme(self,L,R,a,b,largest=True):
  """Extreme actual start within the SA × position rectangle."""
  if not 0<=L<=R<=self.N:raise ValueError("rank range")
  if a>b:return None
  z=None;L+=self.B;R+=self.B
  while L<R:
   self.me.charge("suffix_extreme_visits")
   J=[]
   if L&1:J.append(L);L+=1
   if R&1:R-=1;J.append(R)
   for j in J:
    A=self.R[j]
    k=bisect_right(A,b)-1 if largest else bisect_left(A,a)
    if 0<=k<len(A) and a<=A[k]<=b:
     z=A[k]if z is None else (max if largest else min)(z,A[k])
   L//=2;R//=2
  return z
 def count(self,L,R,a,b):
  """SA half-open [L,R), starts inclusive [a,b]."""
  if not 0<=L<=R<=self.N:raise ValueError("rank range")
  if a>b:return 0
  z=0;L+=self.B;R+=self.B
  while L<R:
   self.me.charge("suffix_range_visits")
   if L&1:
    A=self.R[L];z+=bisect_right(A,b)-bisect_left(A,a);L+=1
   if R&1:
    R-=1;A=self.R[R];z+=bisect_right(A,b)-bisect_left(A,a)
   L//=2;R//=2
  return z

class Labels:
 """Actual assigned causal state-prefix labels, rollbackable sparse
 Fenwick buckets per state and rank node. Every bucket contains
 chronological donor positions, inserted/pop in that order."""
 def __init__(self,X,Q,labels=()):
  if not uint(Q)or not Q:raise ValueError("key states")
  self.X=X;self.Q=Q;self.v=[];self.by={};self.F={};self.live=0;self.peak=0
  for q in labels:self.append(q)
 def _nodes(self,p):
  if p>=self.X.N:return ()
  i=self.X.rank[p]+1;J=[]
  while i<=self.X.N:J.append(i);i+=i&-i
  return tuple(J)
 def append(self,q):
  p=len(self.v)
  if not uint(q)or q>=self.Q or p>self.X.N:raise ValueError("label")
  J=self._nodes(p);self.X.me.charge("known_label_insert_records",len(J)+1)
  self.v.append(q)
  if p<self.X.N:
   self.by.setdefault(q,[]).append(p)
   for j in J:self.F.setdefault((q,j),[]).append(p)
   self.live+=len(J)+1;self.peak=max(self.peak,self.live)
 def pop(self):
  if not self.v:raise ValueError("empty label prefix")
  p=len(self.v)-1;q=self.v[-1];J=self._nodes(p);self.X.me.charge("known_label_pop_records",len(J)+1)
  self.v.pop()
  if p<self.X.N:
   A=self.by[q];assert A.pop()==p
   if not A:del self.by[q]
   for j in J:
    k=q,j;B=self.F[k];assert B.pop()==p
    if not B:del self.F[k]
   self.live-=len(J)+1
  return q
 def count_pos(self,q,b):
  return bisect_right(self.by.get(q,()),b)
 def _prefix(self,q,j,b):
  z=0
  while j:
   self.X.me.charge("known_range_visits");z+=bisect_right(self.F.get((q,j),()),b);j-=j&-j
  return z
 def count(self,q,L,R,b):
  if not 0<=L<=R<=self.X.N:raise ValueError("known rank range")
  return self._prefix(q,R,b)-self._prefix(q,L,b)

class Box:
 """Independent positive weight intervals per directional query/donor
 cell. Relaxing any tied normalization/code constraint is safe; fixed
 full matrix yields exact known-key replay."""
 def __init__(self,lo,hi):
  L=tuple(tuple(map(exact,r))for r in lo);U=tuple(tuple(None if x is None else exact(x)for x in row)for row in hi);Q=len(L)
  if not Q or len(U)!=Q or any(len(r)!=Q for r in L+U)or any(x<1 or y is not None and y<x for a,b in zip(L,U)for x,y in zip(a,b)):raise ValueError("positive box")
  self.Q=Q;self.lo=L;self.hi=U;self.unknown=tuple((min(a),None if any(v is None for v in b)else max(b))for a,b in zip(L,U))
 def fixed(self):return self.lo==self.hi

def fractional(groups,meter=None):
 """Exact supremum of positive linear-fractional local box.
 Groups=(H,C,lo,hi); H>0 eligible mass, C>=0 suffix payoff.
 None hi unbounded. Finite endpoints sorted payoff ratios."""
 N=D=Z;finite=[];best=Z;infinite=[]
 for h,c,a,b in groups:
  h=exact(h);c=exact(c);a=exact(a);b=None if b is None else exact(b)
  if h<=0 or c<0 or a<1 or b is not None and b<a:raise ValueError("fractional group")
  N+=a*c;D+=a*h
  if b is None:infinite.append(c/h)
  elif b>a:finite.append((c/h,h,c,b-a))
 if not D:raise ValueError("no donor reserve")
 best=N/D
 for ratio,h,c,d in sorted(finite,reverse=True):
  if meter is not None:meter.charge("fractional_endpoints")
  N+=d*c;D+=d*h;best=max(best,N/D)
 return max((best,*infinite))

def groups(X,L,i,K,V,include_unknown=True):
 """Exact known-label groups + unknown singleton equivalence by
 (eligible donor max length, matched prefix length capped at horizon).
 Payoff uses actual complete endpoints <h and strict/complete censor."""
 n=X.N;h=n-i;k=min(K,h);cut=i-K;u=min(len(L.v),n);me=X.me
 if not 0<i<n or K<=0 or len(V)!=n+1:raise ValueError("launch")
 G=defaultdict(lambda:[0,Z]);H=defaultdict(int)
 # Prefix payoff for known matching complete lengths. Censored
 # final interval lengths >=h counted once per eligible interval.
 F0=[Z]
 for j in range(1,min(K,h-1)+1):F0.append(F0[-1]+V[i+j])
 def payoff(d,m):
  return F0[min(m,h-1)]+(d-h+1)*V[n]if h<=d and m>=h else F0[min(m,h-1)]
 # Immutable actual matching SA intervals for each necessary length.
 R=[(0,n)]+[X.group(i,j)for j in range(1,k+1)]
 # Old known starts p<=i-K: every donor has exactly K legal lengths.
 if cut>=0:
  b=min(cut,u-1)
  if b>=0:
   for s in L.by:
    c=L.count_pos(s,b)
    if not c:continue
    a=G[s];a[0]+=c*K
    for j in range(1,min(K,h-1)+1):
     me.charge("known_old_match_queries");x,y=R[j];a[1]+=L.count(s,x,y,b)*V[i+j]
    if h<=K:
     x,y=R[h];a[1]+=L.count(s,x,y,b)*(K-h+1)*V[n]
  # Old unknown start range [u,cut], D=K. Nested LCP threshold
  # counts yield exact maximal capped match histogram, not pair scans.
  if include_unknown and u<=cut:
   A=[cut-u+1]
   for j in range(1,k+1):
    me.charge("unknown_old_match_queries");a,b=R[j];A.append(X.count(a,b,u,cut))
   A.append(0)
   for j in range(k+1):
    m=A[j]-A[j+1]
    if m<0:raise AssertionError("nested match support")
    if m:H[K,j]+=m
 # Recent starts p>i-K, at most K-1 actual positions, each D=i-p.
 for p in range(max(0,cut+1),i if include_unknown else min(i,u)):
  me.charge("recent_donor_visits");d=i-p;m=min(d,h,X.lcp(i,p))
  if p<u:
   a=G[L.v[p]];a[0]+=d;a[1]+=payoff(d,m)
  else:H[d,m]+=1
 unknown=tuple((d*m,m*payoff(d,k))for (d,k),m in H.items()if m)
 known={s:tuple(a)for s,a in G.items()if a[0]}
 if include_unknown and sum(h for h,c in known.values())+sum(h for h,c in unknown)!=intervals(i,K):raise AssertionError("eligible donor partition")
 return known,unknown,H

def singleton_max(X,i,K,V,u):
 """Exact highest payoff/eligibility for an unassigned donor start,
 over p in [u,i). For each complete matched length l, select nearest
 eligible occurrence; extra matches only improve its realized payoff.
 If horizon censor possible, exact payoff ratio is V_N+A/D, so use
 appropriate extreme of D. This is NOT a per-length independent
 selection in actual decoder; it is an exact max over whole donors."""
 h=X.N-i
 if u>=i:return Z
 F0=best=Z
 for l in range(1,min(K,h-1)+1):
  F0+=V[i+l];L,R=X.group(i,l)
  X.me.charge("singleton_prefix_extrema")
  p=X.extreme(L,R,u,i-l,True)
  if p is not None:best=max(best,F0/min(K,i-p))
 if h<=K:
  a=F0-(h-1)*V[X.N];L,R=X.group(i,h)
  X.me.charge("singleton_prefix_extrema")
  p=X.extreme(L,R,u,i-h,a>=0)
  if p is not None:best=max(best,V[X.N]+a/min(K,i-p))
 return best

def direct_groups(X,L,i,K,V,include_unknown=True):
 """Exact all-donor fallback and reference on the same indexed tape."""
 h=X.N-i;F0=[Z]
 for j in range(1,min(K,h-1)+1):F0.append(F0[-1]+V[i+j])
 A=defaultdict(lambda:[0,Z]);H=defaultdict(int)
 def payoff(d,m):return F0[min(m,h-1)]+((d-h+1)*V[X.N]if d>=h and m>=h else 0)
 for p in range(i if include_unknown else min(i,len(L.v))):
  X.me.charge("direct_group_donor_visits");d=min(K,i-p);m=min(d,h,X.lcp(i,p))
  if p<len(L.v):
   a=A[L.v[p]];a[0]+=d;a[1]+=payoff(d,m)
  else:H[d,m]+=1
 B=tuple((d*z,z*payoff(d,m))for (d,m),z in H.items())
 return {q:tuple(a)for q,a in A.items()},B,H

def route_at(X,L,i,K):
 """Compare named upper scalar comparison/visit counts AFTER shared
 suffix-index preparation; no wall-optimal claim. Small/few-donor
 launches often prefer direct, many old donors prefer range groups."""
 h=X.N-i;k=min(K,h);cut=i-K;u=min(len(L.v),X.N);d=X.B.bit_length()
 # LCP segment range ≤2d nodes, plus one actual donor visit.
 direct=i*(1+2*d)
 # Min-pruned first/last boundary descent uses O(d) nodes.
 missing=sum((i,j)not in X.cache for j in range(1,k+1));p=missing*16*d
 oldq=sum(bool(L.count_pos(q,min(cut,u-1)))for q in L.by)if cut>=0 and u else 0
 # Prefix Fenwick visits ≤2d buckets, bisection ≤d comparisons;
 # static SA ranges ≤2d nodes and two bisections each.
 p+=oldq*k*(2*d*d+1)
 if u<=cut:p+=k*(4*d*d+1)
 p+=min(i,K-1)*(1+2*d)+k+oldq
 return "direct"if direct<=p else "range"

def unchanged_on_append(L,box,q):
 """Proved raw upper equality for a no-information labeling step.
 Called BEFORE append; both current and new prefix use default all
 unknown query sets. Does not assert all possible key programs equal.
 """
 p=len(L.v)
 if box.Q!=L.Q or not uint(q)or q>=box.Q or p>L.X.N:raise ValueError("label")
 if p==L.X.N:return True # terminal key no observed launch
 rows=tuple((a,b)for a,b in zip(box.lo,box.hi))
 if box.fixed()and len({x for row in box.lo for x in row})==1:return True
 if any(r!=rows[0]for r in rows[1:]):return False
 # Query row label then irrelevant. A newly named donor remains
 # singleton iff no previous donor with that state; its box must
 # equal the old relaxed unknown donor box.
 return not L.by.get(q)and (box.lo[0][q],box.hi[0][q])==box.unknown[0]

def upper(X,L,box,K,base,a,b,fee_bits=0,old=None,query_sets=None,details=False,route="auto",use_singleton=True):
 """Whole observed external-prefix raw upper over every completion
 of partial key state trajectory and globally tied W in box.
 base[i] true causal literal probability of observed byte.
 Additional query_sets optional certified possible query states.
 Caps unresolved, no arbitrary evaluation of heldout or source.
 """
 if route not in ("auto","range","direct"):raise ValueError("group route")
 if X is not L.X or L.Q!=box.Q or not uint(K)or not K or not uint(a)or not a or not uint(b)or not isinstance(fee_bits,int)or isinstance(fee_bits,bool):raise ValueError("bound ABI")
 p=tuple(map(exact,base));n=X.N
 if len(p)!=n or any(not 0<v<=1 for v in p):raise ValueError("positive causal base")
 if old is not None:
  old=exact(old)
  if not 0<old<=1:raise ValueError("positive old raw")
 Q={}if query_sets is None else {i:tuple(z)for i,z in query_sets.items()}
 if any(not 0<=i<n or not z or len(set(z))!=len(z)or any(not uint(j)or j>=box.Q for j in z)for i,z in Q.items()):raise ValueError("certified query support")
 V=[Z]*(n+1);V[n]=O;g=F(a,a+b);c=F(b,a+b);trace=[]
 try:
  for i in range(n-1,-1,-1):
   X.me.charge("raw_bound_launches")
   if not i or not b:V[i]=p[i]*V[i+1];continue
   r=route_at(X,L,i,K)if route=="auto"else route;X.me.charge("raw_route_"+r)
   qs=(L.v[i],)if i<len(L.v)else Q.get(i,range(box.Q))
   # If one allowed query row permits arbitrarily large weight in
   # EVERY donor cell, its sup attains the overall relaxation's max
   # group payoff ratio. Other rows cannot exceed this.
   shortcut=use_singleton and any(all(v is None for v in box.hi[q])for q in qs)
   selector=groups if r=="range"else direct_groups
   if shortcut:
    X.me.charge("raw_singleton_shortcuts")
    u=min(i,len(L.v))
    A=selector(X,L,i,K,V,False)[0]if u else {}
    B=()
    best=max(singleton_max(X,i,K,V,u),max((m/h for h,m in A.values()),default=Z))
   else:
    A,B,H=selector(X,L,i,K,V);best=Z
    for q in qs:
     X.me.charge("raw_bound_query_rows")
     z=[(h,m,box.lo[q][s],box.hi[q][s])for s,(h,m)in A.items()]
     lo,hi=box.unknown[q];z.extend((h,m,lo,hi)for h,m in B)
     X.me.charge("raw_bound_groups",len(z));best=max(best,fractional(z,X.me))
   V[i]=g*p[i]*V[i+1]+c*best
   if not 0<V[i]<=1:raise AssertionError("bounded raw upper")
   if details:trace.append((i,len(A),len(B),best))
 except Refused as e:return {"status":"unresolved","upper":O,"reason":str(e),"counts":dict(X.me.count)}
 u0=V[0];f=F(1<<fee_bits)if fee_bits>=0 else F(1,1<<(-fee_bits));paid=u0/f
 out={"status":"exact_replay"if len(L.v)>=n and box.fixed()else "certified_upper","upper":u0,"paid_upper":paid,"excluded":old is not None and paid<=old,"counts":dict(X.me.count),"known_peak_records":L.peak}
 if details:out["trace"]=tuple(reversed(trace))
 return out
