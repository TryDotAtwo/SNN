"""Exact causal suffix-automaton COPY/context counts + clone-safe
PPM admission. Reference implementation, mutable raw prefix only.
"""
from latent_frame import *
from dataclasses import dataclass,field
from bisect import bisect_left
from collections import deque

@dataclass(slots=True)
class Token:
 l:int=0;r:int=0;p:int=0;size:int=1;count:int=0;height:int=1;own:int=0

class EulerAVL:
 """Deterministic implicit sequence AVL with stable token IDs and
 subtree-terminal sums. Only insertion; no arbitrary subtree moves."""
 def __init__(self,meter):
  self.me=meter;self.N=[Token(size=0,height=0)];self.root=0
 def _pull(self,x):
  n=self.N[x];a=self.N[n.l];b=self.N[n.r]
  n.size=1+a.size+b.size;n.count=n.own+a.count+b.count;n.height=1+max(a.height,b.height)
 def _right(self,x):
  self.me.charge("avl_rotations");X=self.N[x];y=X.l;Y=self.N[y];b=Y.r;p=X.p
  Y.r=x;Y.p=p;X.p=y;X.l=b
  if b:self.N[b].p=x
  self._pull(x);self._pull(y);return y
 def _left(self,x):
  self.me.charge("avl_rotations");X=self.N[x];y=X.r;Y=self.N[y];b=Y.l;p=X.p
  Y.l=x;Y.p=p;X.p=y;X.r=b
  if b:self.N[b].p=x
  self._pull(x);self._pull(y);return y
 def _bal(self,x):
  self._pull(x);X=self.N[x];a=self.N[X.l];b=self.N[X.r]
  if a.height>b.height+1:
   if self.N[a.r].height>self.N[a.l].height:X.l=self._left(X.l);self.N[X.l].p=x
   return self._right(x)
  if b.height>a.height+1:
   if self.N[b.l].height>self.N[b.r].height:X.r=self._right(X.r);self.N[X.r].p=x
   return self._left(x)
  return x
 def _ins(self,x,y,k,p):
  self.me.charge("avl_insert_visits")
  if not x:self.N[y].p=p;return y
  X=self.N[x];n=self.N[X.l].size
  if k<=n:X.l=self._ins(X.l,y,k,x)
  else:X.r=self._ins(X.r,y,k-n-1,x)
  z=self._bal(x);self.N[z].p=p;return z
 def insert(self,k,own):
  if not 0<=k<=self.N[self.root].size or own not in (0,1):raise ValueError("Euler insertion")
  self.me.charge("avl_tokens");y=len(self.N);self.N.append(Token(count=own,own=own));self.root=self._ins(self.root,y,k,0);return y
 def rank(self,x):
  if not 0<x<len(self.N):raise ValueError("token")
  z=self.N[self.N[x].l].size
  while self.N[x].p:
   self.me.charge("avl_rank_visits");p=self.N[x].p;P=self.N[p]
   if P.r==x:z+=1+self.N[P.l].size
   elif P.l!=x:raise AssertionError("AVL parent")
   x=p
  if x!=self.root:raise AssertionError("AVL root")
  return z
 def prefix(self,k):
  if not 0<=k<=self.N[self.root].size:raise ValueError("AVL prefix")
  z=0;x=self.root
  while x and k:
   self.me.charge("avl_prefix_visits");X=self.N[x];a=self.N[X.l]
   if k<=a.size:x=X.l
   else:z+=a.count+X.own;k-=a.size+1;x=X.r
  return z
 def interval(self,a,b):
  l=self.rank(a);r=self.rank(b)
  if l>r:raise AssertionError("Euler brackets")
  return l,r,self.prefix(r+1)-self.prefix(l)
 def verify(self):
  """Constructed control only: exact tree order, balance and sums."""
  def f(i,p):
   if not i:return 0,0,0
   X=self.N[i];assert X.p==p
   a,b,c=f(X.l,i);d,e,g=f(X.r,i)
   assert abs(c-g)<=1 and X.size==a+d+1 and X.count==b+e+X.own and X.height==1+max(c,g)
   return X.size,X.count,X.height
  return f(self.root,0)

@dataclass(slots=True)
class SAMState:
 length:int;link:int;end:int
 go:dict=field(default_factory=dict);left:dict=field(default_factory=dict)
 entry:int=0;exit:int=0;ctx:int=0;out:int=0

class SuffixSAM:
 """Online end-position classes, suffix-link Euler brackets. Every
 actual text-prefix cur contributes one terminal token, clones zero.
 Length-conditioned PPM flags migrate on clone (physical spelling).
 """
 def __init__(self,K,L,D,meter=None):
  if any(not isinstance(x,int)or isinstance(x,bool)for x in (K,L,D))or K<=0 or L<K or D<0 or L<D+1:raise ValueError("shape")
  self.K=K;self.L=L;self.D=D;self.me=Meter()if meter is None else meter
  self.raw=bytearray();self.tree=EulerAVL(self.me);self.S=[SAMState(0,-1,0)]
  self.me.charge("sam_states");self.S[0].entry=self.tree.insert(0,0);self.S[0].exit=self.tree.insert(1,0);self.S[0].ctx=1
  self.last=0;self.runs=();self.ends=();self.recent=deque();self.ranks=None;self.bounds={}
 def _child_key(self,v,p):
  i=self.S[v].end-self.S[p].length-1
  if not 0<=i<len(self.raw):raise AssertionError("left extension predecessor")
  return self.raw[i]
 def _add_left(self,p,v):
  c=self._child_key(v,p);A=self.S[p].left
  if c in A:raise AssertionError("duplicate left-context class")
  A[c]=v
 def _wrap(self,q,v,p):
  Q=self.S[q];V=self.S[v];P=self.S[p];a=self._child_key(q,p)
  if P.left.get(a)!=q:raise AssertionError("suffix-link child")
  P.left[a]=v;Q.link=v;self._add_left(v,q)
  # Existing q subtree remains contiguous and all existing relative
  # Euler order unchanged. Only the new clone's two brackets wrap.
  V.entry=self.tree.insert(self.tree.rank(Q.entry),0)
  V.exit=self.tree.insert(self.tree.rank(Q.exit)+1,0)
 def _leaf(self,v,p):
  V=self.S[v];V.link=p;self._add_left(p,v)
  V.entry=self.tree.insert(self.tree.rank(self.S[p].exit),1)
  V.exit=self.tree.insert(self.tree.rank(self.S[p].exit),0)
 def _new(self,l,p,e,go=None):
  self.me.charge("sam_states")
  if go:self.me.charge("sam_edges",len(go))
  v=len(self.S);self.S.append(SAMState(l,p,e,{}if go is None else go.copy()));return v
 def append(self,c):
  if not isinstance(c,int)or isinstance(c,bool)or not 0<=c<256:raise ValueError("byte")
  old=self.runs;e=len(self.raw)+1;self.raw.append(c);self.ranks=None;self.bounds.clear()
  cur=self._new(e,0,e);p=self.last;qc=None
  while p>=0 and c not in self.S[p].go:
   self.me.charge("sam_transition_steps");self.me.charge("sam_edges");self.S[p].go[c]=cur;p=self.S[p].link
  if p<0:link=0
  else:
   q=self.S[p].go[c]
   if self.S[p].length+1==self.S[q].length:link=q
   else:
    Q=self.S[q];l=self.S[p].length+1;a=Q.link;v=self._new(l,a,Q.end,Q.go);V=self.S[v]
    # The old class's lengths <=clone max move to clone; each
    # actual PPM admission flag follows its physical spelling.
    mask=(1<<(min(l,self.D+1)+1))-1
    V.ctx=Q.ctx&mask;V.out=Q.out&mask;Q.ctx&=~mask;Q.out&=~mask
    self._wrap(q,v,a);qc=(q,v,l);link=v
    while p>=0 and self.S[p].go.get(c)==q:
     self.me.charge("sam_redirect_steps");self.S[p].go[c]=v;p=self.S[p].link
    self.me.charge("sam_clones")
  self._leaf(cur,link);self.last=cur;self.recent.append((e,cur))
  while self.recent and self.recent[0][0]<=e-self.K:self.recent.popleft()
  # All bounded actual suffix lengths advance by one transition.
  # Correct the preappend class only if its represented physical
  # length moved across this append's single clone split.
  R=[]
  def add(lo,hi,v):
   if lo>hi:return
   if not v:raise AssertionError("suffix transition missing")
   if R and R[-1][2]==v and R[-1][1]+1==lo:R[-1]=(R[-1][0],hi,v)
   else:R.append((lo,hi,v))
  add(1,1,self.S[0].go[c])
  for lo,hi,q in old:
   hi=min(hi,self.L-1)
   if lo>hi:break
   self.me.charge("suffix_run_visits")
   if qc is not None and q==qc[0]and lo<=qc[2]:
    k=min(hi,qc[2]);add(lo+1,k+1,self.S[qc[1]].go.get(c,0));lo=k+1
   if lo<=hi:add(lo+1,hi+1,self.S[q].go.get(c,0))
  self.runs=tuple(R);self.ends=tuple(hi for lo,hi,v in R)
  if not R or R[-1][1]!=min(self.L,e):raise AssertionError("suffix run coverage")
 def suffix(self,l):
  if l==0:return 0
  if not 0<l<=len(self.raw):raise ValueError("suffix")
  if l>self.L:return self.find(self.raw[-l:])
  j=bisect_left(self.ends,l);v=self.runs[j][2]
  if not self.S[self.S[v].link].length<l<=self.S[v].length:raise AssertionError("suffix length class")
  return v
 def find(self,w):
  v=0
  for c in w:
   self.me.charge("sam_lookup_bytes");v=self.S[v].go.get(c,0)
   if not v:return 0
  return v
 def bound(self,v):
  if v in self.bounds:self.me.charge("endpos_cache_hits");return self.bounds[v]
  X=self.S[v];z=self.tree.interval(X.entry,X.exit);cap=self.me.limits.get("endpos_cache_records")
  if cap is None or self.me.count["endpos_cache_records"]<cap:
   self.me.charge("endpos_cache_records");self.bounds[v]=z
  return z
 def count(self,v):return self.bound(v)[2]
 def recent_ranks(self):
  if self.ranks is None:
   self.ranks=tuple((e,self.tree.rank(self.S[v].entry))for e,v in self.recent)
   self.me.charge("recent_rank_records",len(self.ranks))
  return self.ranks
 def snapshot(self,v,m,r):
  """Count ends e<=cut m and weighted eligible completion count
  sum_e min(K-r+1,m+1-e), requiring far>=current t-K."""
  t=len(self.raw)
  if not v:return (0,0)
  if not 1<=r<=self.K or not 0<=m<=t:raise ValueError("snapshot")
  far=max(0,m-(self.K-r))
  if far<max(0,t-self.K):raise Refused("snapshot older than recent exact correction")
  a,b,C=self.bound(v);nr=n=total=0;k=self.K-r+1
  for e,j in self.recent_ranks():
   self.me.charge("snapshot_recent_visits")
   if a<=j<=b:
    nr+=1
    if e<=m:n+=1;total+=min(k,m+1-e)
  old=C-nr
  if old<0:raise AssertionError("suffix-link terminal total")
  self.me.charge("sam_snapshots");return old+n,old*k+total
 def preceding(self,v,r):
  """Actual left extensions of physical substring length r in class
  v. If shorter than maxlen, all occurrences have same predecessor;
  else distinct predecessor classes are exactly suffix-link children."""
  if not v:return {}
  X=self.S[v]
  if not self.S[X.link].length<r<=X.length:raise ValueError("physical word length")
  if r<X.length:return {self.raw[X.end-r-1]:v}
  return X.left
 def all_base(self,age):
  t=len(self.raw)
  if age>=self.K or age>t:return {}
  q=self.suffix(age);return {c:self.snapshot(v,t-age,age+1)for c,v in self.S[q].go.items()}
 def all_context1(self,age):
  """Per actual preceding donor raw byte, then actual emitted next
  byte, exact disjoint COPY moments. Context missing at donor start0
  is excluded; query context missing also disables head."""
  t=len(self.raw)
  if age>=self.K or age>t or t-age<1:return {}
  q=self.suffix(age);R={}
  for c,v in self.S[q].go.items():
   A=self.preceding(v,age+1);R[c]={a:self.snapshot(u,t-age,age+1)for a,u in A.items()}
  return R
 def denom_context1(self):
  t=len(self.raw)
  if t<1:return {}
  return {c:self.snapshot(v,t-1,1)[1]for c,v in self.S[0].go.items()}
 def match_long(self,age,d,c):
  """Exact raw equality head of arbitrary admitted context depth
  (d>1 no explicit byte-class transform). Same original KAT law."""
  t=len(self.raw)
  if not d>0 or age>=self.K or age>t or t-age<d:return 0,0
  q=self.suffix(age+d);return self.snapshot(self.S[q].go.get(c,0),t-age,age+1)
 def denom_long(self,d):
  t=len(self.raw)
  if d<=0 or t<d:return 0
  return self.snapshot(self.suffix(d),t-1,1)[1]

def ppm_law(rows,y=None):
 """Actual PPM-C exclusion law, rows shortest to longest.
 Positive uniform unseen reserve, exact rational reference."""
 E=set();q=F(1);Z=[F(0)]*256
 for row in reversed(rows):
  A={c:n for c,n in row.items()if c not in E};n=sum(A.values());d=len(A)
  if not d:continue
  available=256-len(E)
  if y is not None:
   if y in A:return q*F(A[y],n+(0 if d==available else d))
  else:
   for c,v in A.items():Z[c]=q*F(v,n+(0 if d==available else d))
   if d==available:return tuple(Z)
  if d>=available:raise AssertionError("PPM exclusion")
  q*=F(d,n+d);E.update(A)
 if y is not None:
  if y in E:raise AssertionError("unseen target")
  return q/F(256-len(E))
 for c in range(256):
  if c not in E:Z[c]=q/F(256-len(E))
 assert sum(Z)==1;return tuple(Z)

class PlainPPM:
 """Independent actual logical cap reference, no endpos sharing."""
 def __init__(self,D,limit):
  if D<0 or limit<=2:raise ValueError("PPM shape")
  self.D=D;self.limit=limit;self.used=2;self.dropped=0;self.rows={b"":{}}
 def observe(self,raw,c):
  t=len(raw)
  for j in range(min(t,self.D)+1):
   k=bytes(raw[t-j:t])
   if k not in self.rows:
    if self.used+2>self.limit:self.dropped+=1;break
    self.rows[k]={};self.used+=2
   A=self.rows[k]
   if c in A:A[c]+=1
   elif self.used<self.limit:A[c]=1;self.used+=1
   else:self.dropped+=1
 def contexts(self,raw):
  P=[];t=len(raw)
  for j in range(min(t,self.D)+1):
   k=bytes(raw[t-j:t])
   if k not in self.rows:break
   P.append(self.rows[k])
  return P
 def law(self,raw,y=None):return ppm_law(self.contexts(raw),y)

class PPMIndex(SuffixSAM):
 """Existing original PPM logical arena admission exactly preserved
 by flags indexed physical substring length, not SAM state alone."""
 def __init__(self,K,L,D,limit,meter=None):
  if not isinstance(limit,int)or isinstance(limit,bool)or limit<=2:raise ValueError("PPM cap")
  super().__init__(K,L,D,meter);self.limit=limit;self.used=2;self.dropped=0
 def append(self,c):
  t=len(self.raw);P=[]
  for j in range(min(t,self.D)+1):
   v=self.suffix(j);V=self.S[v];ctx=1<<j;out=1<<(j+1)
   self.me.charge("ppm_admission_visits")
   if not V.ctx&ctx:
    if self.used+2>self.limit:self.dropped+=1;break
    V.ctx|=ctx;self.used+=2
   u=V.go.get(c,0)
   if not u or not self.S[u].out&out:
    if self.used<self.limit:
     # Monotone original arena cannot newly admit an outcome that
     # was omitted on earlier physical occurrence for lack of cap.
     if u:raise AssertionError("PPM first-outcome admission")
     self.used+=1;P.append(j+1)
    else:self.dropped+=1
  super().append(c)
  # Context flags set before append already migrated on clone.
  # Planned new OUT flags follow actual NEW physical suffix length.
  for l in P:
   v=self.suffix(l);self.S[v].out|=1<<l
 def contexts(self):
  R=[];t=len(self.raw)
  for j in range(min(t,self.D)+1):
   v=self.suffix(j);V=self.S[v]
   if not V.ctx&(1<<j):break
   A={}
   for c,u in V.go.items():
    self.me.charge("ppm_outcome_visits")
    if self.S[u].out&(1<<(j+1)):
     z=self.count(u)
     if not z:raise AssertionError("admitted outcome count")
     A[c]=z
   R.append(A)
  return R
 def law(self,y=None):return ppm_law(self.contexts(),y)

def intervals(t,K):
 q=min(t,K);return q*(2*t-q+1)//2

@dataclass(frozen=True)
class Head:
 """Actual per-launch raw equality depth, or directional d=1 byte
 class maps with missing class256. Unlisted byte default identity."""
 d:int
 ticket:int
 query:tuple=()
 donor:tuple=()
 def __post_init__(self):
  if not isinstance(self.d,int)or isinstance(self.d,bool)or self.d<=0 or not isinstance(self.ticket,int)or isinstance(self.ticket,bool)or self.ticket<0:raise ValueError("head")
  for A in (self.query,self.donor):
   if A!=tuple(sorted(A))or len(dict(A))!=len(A)or any(not isinstance(a,int)or isinstance(a,bool)or not isinstance(b,int)or isinstance(b,bool)or not 0<=a<256 or not 0<=b<=256 for a,b in A):raise ValueError("head map")
  if self.d!=1 and (self.query or self.donor):raise ValueError("explicit byte maps d=1")
 def q(self,c):return dict(self.query).get(c,c)
 def k(self,c):return dict(self.donor).get(c,c)

class Direct:
 """Exact raw replay count fallback; only actual prior prefix."""
 def __init__(self,raw,K,meter):self.raw=raw;self.K=K;self.me=meter
 def moments(self,age):
  t=len(self.raw);A={};C={}
  if age>=self.K or age>t:return A,C
  m=t-age;r=age+1;p=self.raw[m:t]
  for i in range(m-r+1):
   self.me.charge("direct_donor_visits")
   if self.raw[i:i+age]!=p:continue
   c=self.raw[i+age];z=min(self.K,m-i)-age;n0,z0=A.get(c,(0,0));A[c]=(n0+1,z0+z)
   if i and m:
    a=self.raw[i-1];B=C.setdefault(c,{});n0,z0=B.get(a,(0,0));B[a]=(n0+1,z0+z)
  return A,C
 def all_base(self,age):return self.moments(age)[0]
 def all_context1(self,age):return self.moments(age)[1]
 def denom_context1(self):
  t=len(self.raw);Z=defaultdict(int)
  for i in range(1,t):
   self.me.charge("direct_denom_visits");Z[self.raw[i-1]]+=min(self.K,t-i)
  return Z
 def match_long(self,age,d,c):
  t=len(self.raw);m=t-age;r=age+1
  if d<=0 or age>=self.K or age>t or m<d:return 0,0
  w=self.raw[m-d:t];n=z=0
  for i in range(d,m-r+1):
   self.me.charge("direct_donor_visits")
   if self.raw[i-d:i+age]==w and self.raw[i+age]==c:n+=1;z+=min(self.K,m-i)-age
  return n,z
 def denom_long(self,d):
  t=len(self.raw);z=0
  if d<=0 or t<d:return 0
  w=self.raw[t-d:t]
  for i in range(d,t):
   self.me.charge("direct_denom_visits")
   if self.raw[i-d:i]==w:z+=min(self.K,t-i)
  return z

class Memory:
 """Single-index exact PPM/COPY memory with explicit raw replay fallback
 on named index admission refusal. No approximate old donor eviction."""
 def __init__(self,K,D,limit,heads=(),meter=None,indexed=True):
  self.K=K;self.D=D;self.limit=limit;self.heads=tuple(heads);self.me=Meter()if meter is None else meter;self.failed=False;self.reason=None;self.P=None;self.plain=None
  if not isinstance(K,int)or isinstance(K,bool)or K<=0 or not isinstance(D,int)or isinstance(D,bool)or D<0 or not isinstance(limit,int)or isinstance(limit,bool)or limit<=2 or any(not isinstance(h,Head)for h in self.heads):raise ValueError("memory ABI")
  L=max(K,D+1,max((K+h.d for h in self.heads if h.d>1),default=0))
  self.raw=bytearray()
  if indexed:
   try:self.P=PPMIndex(K,L,D,limit,self.me);self.raw=self.P.raw
   except Refused as e:self.reason=str(e)
  if self.P is None:self.plain=PlainPPM(D,limit)
 def abandon(self):
  if self.P is None:return
  # Raw prefix valid even if the index update was partially refused.
  # Original logical PPM replay uses past only, actual replay charged.
  try:
   self.me.charge("index_fallbacks");self.me.charge("ppm_fallback_replay_bytes",len(self.raw));P=PlainPPM(self.D,self.limit);buf=bytearray()
   for c in self.raw:P.observe(buf,c);buf.append(c)
  except Refused:self.failed=True;raise
  self.P=None;self.plain=P
 def append(self,c):
  if self.failed:raise Refused("failed memory")
  if not isinstance(c,int)or isinstance(c,bool)or not 0<=c<256:raise ValueError("byte")
  if self.P is not None:
   t=len(self.raw)
   try:self.P.append(c);return
   except Refused as e:
    self.reason=str(e)
    # The observed byte appears exactly once in retained raw history.
    if len(self.raw)==t:self.raw.append(c)
    elif len(self.raw)!=t+1:raise AssertionError("append provenance")
    self.abandon();return
   except Exception:
    self.failed=True;raise
  self.plain.observe(self.raw,c);self.raw.append(c)
 def ppm(self,c=None):
  if self.failed:raise Refused("failed memory")
  return self.P.law(c)if self.P is not None else self.plain.law(self.raw,c)
 def logical(self):return (self.P.used,self.P.dropped)if self.P is not None else (self.plain.used,self.plain.dropped)
 def backend(self):
  if self.failed:raise Refused("failed memory")
  return self.P if self.P is not None else Direct(self.raw,self.K,self.me)
 def denom(self):
  t=len(self.raw);z=intervals(t,self.K);S=self.backend()
  if not t:return z
  A=None
  for h in self.heads:
   if not h.ticket or t<h.d:continue
   if h.d==1:
    y=h.q(self.raw[t-1])
    if y==256:continue
    if A is None:A=S.denom_context1()
    v=sum(w for a,w in A.items()if h.k(a)==y)
   else:v=S.denom_long(h.d)
   z+=h.ticket*v
  return z
 def weighted_all(self,age):
  t=len(self.raw);m=t-age
  if not isinstance(age,int)or isinstance(age,bool)or age<0:raise ValueError("copy age")
  if age>=self.K or age>t:return {}
  S=self.backend()
  if isinstance(S,Direct):A,C=S.moments(age)
  else:A=S.all_base(age);C=None
  Z={c:[n,v]for c,(n,v)in A.items()}
  for h in self.heads:
   if not h.ticket or m<h.d:continue
   if h.d==1:
    y=h.q(self.raw[m-1])
    if y==256:continue
    if C is None:C=S.all_context1(age)
    for c,R in C.items():
     n=sum(p[0]for a,p in R.items()if h.k(a)==y);v=sum(p[1]for a,p in R.items()if h.k(a)==y)
     if c not in A:raise AssertionError("context subset")
     if n>A[c][0]or v>A[c][1]:raise AssertionError("context subset")
     Z[c][0]+=h.ticket*n;Z[c][1]+=h.ticket*v
   else:
    for c in A:
     n,v=S.match_long(age,h.d,c)
     if n>A[c][0]or v>A[c][1]:raise AssertionError("context subset")
     Z[c][0]+=h.ticket*n;Z[c][1]+=h.ticket*v
  return {c:tuple(x)for c,x in Z.items()if x[1]}

class Observer:
 """Exact rational KAT/MKA weighted uniform interval renewal
 reference, same actual base PPM cap and raw source observation."""
 def __init__(self,M,a,b):
  if not isinstance(a,int)or isinstance(a,bool)or a<=0 or not isinstance(b,int)or isinstance(b,bool)or b<0:raise ValueError("gate")
  self.M=M;self.a=a;self.b=b;self.A=self.T=F(1);self.P={}
 def literal(self):
  return self.A*F(self.a,self.a+self.b)if self.M.raw and self.b else self.A
 def each(self):
  if self.M.raw and self.b and self.A:
   yield 0,self.A*F(self.b,self.a+self.b)/self.M.denom()
  yield from self.P.items()
 def weights(self):
  q=self.literal();Z=[q*p for p in self.M.ppm()]
  for age,v in self.each():
   for c,(n,z)in self.M.weighted_all(age).items():Z[c]+=v*z
  if sum(Z)!=self.T:raise AssertionError("raw prefix normalization")
  return tuple(p/self.T for p in Z)
 def observe(self,c):
  q=self.literal()*self.M.ppm(c);a=t=q;P={}
  for age,v in self.each():
   n,z=self.M.weighted_all(age).get(c,(0,0));a+=v*n;t+=v*z
   if z>n:P[age+1]=v
  if not 0<a<=t<=self.T:raise AssertionError("raw mass")
  p=t/self.T;self.M.append(c);self.A=a;self.T=t;self.P=P;return p
