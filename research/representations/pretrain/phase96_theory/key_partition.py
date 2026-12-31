"""Exact raw bound for a certified position partition/domain cover.
The key learner supplies forced same-state classes; distinct classes
need NOT have distinct labels. No trajectory/operation acquisition.
"""
from key_upper import *

class Partition:
 """Scopes are observed positions BEFORE next byte incl terminal.
 Allowed domain for every supplied equivalence class; singleton
 domains with same fixed label are canonically coalesced. Different
 non-singleton classes may still realize the same actual label.
 """
 def __init__(self,Q,classes,allowed=None,unequal=()):
  if not uint(Q)or not Q:raise ValueError("states")
  v=tuple(classes);J=set(v);A={}if allowed is None else dict(allowed)
  if not v or any(not uint(j)for j in v)or any(j not in J for j in A):raise ValueError("partition")
  allD=tuple(range(Q));I={allD:allD};rawD={j:allD for j in J}
  for j,values in A.items():
   v0=tuple(values)
   if not v0 or any(not uint(q)or q>=Q for q in v0):raise ValueError("certified label domain")
   d=tuple(sorted(set(v0)));rawD[j]=I.setdefault(d,d)
  E=defaultdict(set)
  for j,k in unequal:
   if j not in J or k not in J or j==k:raise ValueError("certified inequality")
   E[j].add(k);E[k].add(j)
  # Exact propagation of singleton exclusions. This is NOT a
  # complete finite-domain feasibility test; unmerged classes may
  # share a label unless certified otherwise.
  todo=[j for j,d in rawD.items()if len(d)==1]
  for j in todo:
   q=next(iter(rawD[j]))
   for k in E[j]:
    if q in rawD[k]:
     d=tuple(s for s in rawD[k]if s!=q);rawD[k]=I.setdefault(d,d)
     if not rawD[k]:raise ValueError("empty certified completion")
     if len(rawD[k])==1:todo.append(k)
  C={};D=[];c=[];N=[];R={}
  for j in v:
   d=rawD[j];k=(0,d[0])if len(d)==1 else (1,j)
   if k not in C:C[k]=len(C);D.append(d);N.append(0)
   g=C[k];c.append(g);N[g]+=1;R[j]=g
  E1=[set()for d in D]
  for j,J0 in E.items():
   for k in J0:
    a,b=R[j],R[k]
    if a==b:raise ValueError("conflicting pinned classes")
    E1[a].add(b)
  self.Q=Q;self.cls=tuple(c);self.domain=tuple(D);self.count=tuple(N);self.neq=tuple(tuple(sorted(e))for e in E1);self.N=len(v)-1
  self.signature=(Q,self.cls,self.domain,self.neq)
 def contains(self,labels):
  labels=tuple(labels)
  if len(labels)!=len(self.cls):return False
  C={}
  for q,j in zip(labels,self.cls):
   if q not in self.domain[j]or j in C and C[j]!=q:return False
   C[j]=q
  return all(C[j]!=C[k]for j,e in enumerate(self.neq)for k in e)
 def resolved(self):return all(len(d)==1 for d in self.domain)
 def labels(self):
  if not self.resolved():raise ValueError("unresolved classes")
  return tuple(self.domain[j][0]for j in self.cls)
 def refines(self,other):
  """Sufficient syntactic refinement: every original
  equality survives and each new class domain is enclosed in every
  represented original domain. Does not test transition constraints."""
  if self.Q!=other.Q or self.N!=other.N:return False
  C={}
  for a,b in zip(self.cls,other.cls):
   if b in C and C[b]!=a or not set(self.domain[a])<=set(other.domain[b]):return False
   C[b]=a
  for j,e in enumerate(other.neq):
   for k in e:
    a,b=C[j],C[k]
    if a==b or b not in self.neq[a]and set(self.domain[a]).intersection(self.domain[b]):return False
  return True

def from_folded(T,F,Q,allowed=None):
 """Adapt the existing prefix-trie forced congruence. F is an
 already verified Folded (or None for contradiction). Domains map
 original F class IDs. Global pin/neq propagation first, then project
 to each actual independent reset tape. No topology learner here."""
 if F is None:raise ValueError("no completion")
 P=Partition(Q,F.partition,allowed,F.unequal)
 out=[]
 for v in T.paths:
  a=tuple(P.cls[i]for i in v);J=set(a)
  D={j:P.domain[j]for j in J}
  E=tuple((j,k)for j in J for k in P.neq[j]if j<k and k in J)
  out.append(Partition(Q,a,D,E))
 return tuple(out)

class Cohorts:
 """Multi-position/pinned classes use one weight. Unpinned singleton
 classes of the same possible-label domain share a *type histogram*
 (independent relaxed weights), never one weight across the whole cohort.
 Static scoring-only index; one largest cohort is complement of the
 other sparse rank indexes, avoiding an unnecessary full extra copy.
 """
 def __init__(self,X,P):
  if X.N!=P.N:raise ValueError("observed length")
  self.X=X;self.P=P;self.me=X.me;C={};self.meta=[];g=[];A=[]
  self.me.charge("partition_positions",len(P.cls))
  for j in P.cls[:-1]:
   d=P.domain[j];t=P.count[j]>1 or len(d)==1 or bool(P.neq[j]);k=(1,j)if t else (0,id(d))
   if k not in C:C[k]=len(C);self.meta.append((t,d,j if t else None));A.append([])
   z=C[k];A[z].append(len(g));g.append(z)
  self.g=tuple(g);self.pos=tuple(tuple(a)for a in A);self.G=len(A)
  self.first=tuple(sorted((a[0],i)for i,a in enumerate(A)))
  self.dom=max(range(self.G),key=lambda j:len(A[j]),default=-1)
  self.F=None
 def active(self,b):return tuple(j for p,j in self.first[:bisect_right(self.first,(b,self.G))])
 def estimate(self,i,K):
  X=self.X;d=X.B.bit_length();h=X.N-i;k=min(K,h);b=i-K
  direct=i*(1+2*d)
  n=bisect_right(self.first,(b,self.G));dom_active=self.dom>=0 and self.pos[self.dom][0]<=b
  # Upper structural comparison/visit proxy. All common exact ratio
  # rows/limbs omitted; same semantics, not a calibrated wall model.
  range_cost=n*(1+d)+min(i,K-1)*(1+2*d)
  if n:
   range_cost+=k*16*d
   range_cost+=k*(n*2*d*d+(4*d*d if dom_active else 0)+n+1)
  return direct,range_cost
 def choose(self,K):
  # One-use selector charges added range index prep upfront. Actual
  # measured resource can override route. No claim of full-cost optimum.
  self.me.charge("partition_route_plans",max(0,self.X.N-1))
  work=sum(max(0,a-b)for i in range(1,self.X.N)for a,b in (self.estimate(i,K),))
  prep=sum(len(a)for j,a in enumerate(self.pos)if j!=self.dom)*(1+self.X.B.bit_length())
  return work>prep
 def build(self):
  if self.F is not None:return
  F={};X=self.X
  for p,g in enumerate(self.g):
   if g==self.dom:continue
   j=X.rank[p]+1
   while j<=X.N:
    self.me.charge("partition_rank_records");F.setdefault((g,j),[]).append(p);j+=j&-j
  self.F=F
 def count(self,g,L,R,b):
  if g==self.dom or self.F is None:raise ValueError("indexed cohort")
  def f(j):
   z=0
   while j:
    self.me.charge("partition_rank_visits");z+=bisect_right(self.F.get((g,j),()),b);j-=j&-j
   return z
  return f(R)-f(L)

def payoff(h,d,m,F0,Vn):
 return F0[min(m,h-1)]+((d-h+1)*Vn if m>=h and d>=h else 0)

def cg(C,i,K,V,route):
 """Emit exact sufficient local (group,H,C) statistics; each tied
 group at most once, each singleton cohort separately by (D,m).
 Query-local forced equality later fixes W(q,q) for its donor class.
 """
 X=C.X;n=X.N;h=n-i;k=min(K,h);b=i-K;F0=[Z];A=defaultdict(lambda:[0,Z]);H=defaultdict(int)
 for l in range(1,min(K,h-1)+1):F0.append(F0[-1]+V[i+l])
 def actual(p):
  g=C.g[p];d=min(K,i-p);m=min(d,h,X.lcp(i,p))
  C.me.charge("partition_direct_donor_visits"if route=="direct"else"partition_recent_donor_visits")
  if C.meta[g][0]:
   a=A[g];a[0]+=d;a[1]+=payoff(h,d,m,F0,V[n])
  else:H[g,d,m]+=1
 if route=="direct":
  for p in range(i):actual(p)
 else:
  if C.F is None:raise ValueError("missing range prep")
  G=C.active(b)
  if G:
   M={g:[bisect_right(C.pos[g],b)]for g in G}
   for l in range(1,k+1):
    L,R=X.group(i,l);z=0
    for g in G:
     if g==C.dom:continue
     v=C.count(g,L,R,b);M[g].append(v);z+=v
    if C.dom in M:M[C.dom].append(X.count(L,R,0,b)-z)
   for g,M0 in M.items():
    if any(x<y or y<0 for x,y in zip(M0,M0[1:])):raise AssertionError("nested cohort counts")
    if C.meta[g][0]:
     a=A[g];a[0]+=K*M0[0];a[1]+=sum((M0[l]*V[i+l]for l in range(1,min(K,h-1)+1)),Z)
     if h<=K:a[1]+=M0[h]*(K-h+1)*V[n]
    else:
     M0.append(0)
     for j in range(k+1):
      z=M0[j]-M0[j+1]
      if z:H[g,K,j]+=z
  for p in range(max(0,b+1),i):actual(p)
 R=[(g,h,m)for g,(h,m)in A.items()]
 R.extend((g,d*z,z*payoff(h,d,m,F0,V[n]))for (g,d,m),z in H.items())
 if sum(H0 for g,H0,m in R)!=intervals(i,K):raise AssertionError("donor partition")
 return R

def bound(X,P,B,K,base,a,b,fee_bits=0,old=None,route="auto",details=False):
 """Whole raw upper for arbitrary certified position congruence
 and label domains. Physical code fee is caller's valid incremental
 lower bound for entire remaining menu. Caps unresolved, not reject."""
 if X.N!=P.N or P.Q!=B.Q or not uint(K)or K<1 or not uint(a)or a<1 or not uint(b)or not isinstance(fee_bits,int)or isinstance(fee_bits,bool)or route not in ("auto","direct","range"):raise ValueError("ABI")
 p=tuple(map(exact,base));n=X.N
 if len(p)!=n or any(not 0<v<=1 for v in p):raise ValueError("positive base")
 if old is not None:
  old=exact(old)
  if not 0<old<=1:raise ValueError("old raw")
 me=X.me;V=[Z]*(n+1);V[n]=O;g=F(a,a+b);c=F(b,a+b);trace=[]
 try:
  C=Cohorts(X,P)
  use_range=b and (route=="range"or route=="auto"and C.choose(K))
  if use_range:
   try:C.build()
   except Refused:
    if route=="range":raise
    use_range=False # actual direct fallback; attempted prep charged
  table={}
  for i in range(n-1,-1,-1):
   me.charge("partition_launches")
   if not i or not b:V[i]=p[i]*V[i+1];continue
   r="direct"
   if use_range:
    d0,r0=C.estimate(i,K)
    if route=="range"or r0<d0:r="range"
   me.charge("partition_route_"+r);A=cg(C,i,K,V,r);best=Z
   qi=C.g[i]
   for q in P.domain[P.cls[i]]:
    args=[]
    for j,H0,C0 in A:
     tied,D,cls=C.meta[j]
     if tied and j==qi:lo,hi=B.lo[q][q],B.hi[q][q]
     else:
      if tied and cls in P.neq[P.cls[i]]:D=tuple(s for s in D if s!=q)
      if not D:break
      k0=q,D
      if k0 not in table:
       me.charge("partition_domain_rows")
       table[k0]=(min(B.lo[q][s]for s in D),None if any(B.hi[q][s]is None for s in D)else max(B.hi[q][s]for s in D))
      lo,hi=table[k0]
     args.append((H0,C0,lo,hi))
    else:
     me.charge("partition_fractional_groups",len(args));best=max(best,fractional(args,me))
   V[i]=g*p[i]*V[i+1]+c*best
   if not 0<V[i]<=1:raise AssertionError("raw upper")
   if details:trace.append((i,len(A),r,best))
 except Refused as e:return dict(status="unresolved",upper=O,reason=str(e),counts=dict(me.count))
 z=V[0];fee=F(1<<fee_bits)if fee_bits>=0 else F(1,1<<(-fee_bits));paid=z/fee
 out=dict(status="exact_replay"if P.resolved()and B.fixed()else"certified_upper",upper=z,paid_upper=paid,excluded=old is not None and paid<=old,counts=dict(me.count),partition_groups=C.G)
 if details:out["trace"]=tuple(reversed(trace))
 return out
