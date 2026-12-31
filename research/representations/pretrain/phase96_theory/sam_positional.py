"""Sparse endpoint-key strata for general causal finite positional
donor kernels. Exact fiber certificate per queried physical word;
non-injective ambiguous key dynamics use actual raw replay fallback.
"""
from sam_causal import *
from types import MappingProxyType

class Key:
 def __init__(self,K,initial,default,events,weights):
  if not isinstance(K,int)or isinstance(K,bool)or K<=0 or not isinstance(initial,int)or isinstance(initial,bool)or not 0<=initial<K:raise ValueError("key shape")
  def row(a):
   x=tuple(a)
   if len(x)!=K or any(not isinstance(v,int)or isinstance(v,bool)or not 0<=v<K for v in x):raise ValueError("key transition")
   return x
  self.K=K;self.initial=initial;self.default=row(default);E={}
  for c,a in events.items():
   if not isinstance(c,int)or isinstance(c,bool)or not 0<=c<256:raise ValueError("byte")
   E[c]=row(a)
  self.events=MappingProxyType(E);W=tuple(tuple(map(exact,r))for r in weights)
  if len(W)!=K or any(len(r)!=K or any(x<1 for x in r)for r in W):raise ValueError("positive donor reserve")
  self.W=W;self.permutation=all(len(set(r))==K for r in (self.default,*E.values()))
  self.cp=self.pack()
 def delta(self,c):return self.events.get(c,self.default)
 def pack(self):
  def rat(v):return u(v.numerator)+u(v.denominator)
  return b"PKY1"+u(self.K)+u(self.initial)+b"".join(map(u,self.default))+u(len(self.events))+b"".join(u(c)+b"".join(map(u,a))for c,a in sorted(self.events.items()))+b"".join(rat(x)for r in self.W for x in r)
 @classmethod
 def read(cls,b):
  if b[:4]!=b"PKY1":raise ValueError("magic")
  i=4
  def take():
   nonlocal i
   x,i=get(b,i);return x
  K,z=take(),take();D=tuple(take()for _ in range(K));E={}
  for _ in range(take()):
   c=take()
   if c in E:raise ValueError("duplicate")
   E[c]=tuple(take()for _ in range(K))
  W=tuple(tuple(F(take(),take())for _ in range(K))for _ in range(K));Q=cls(K,z,D,E,W)
  if i!=len(b)or Q.cp!=b:raise ValueError("canonical key")
  return Q
 def fiber(self,word,q,starts,meter):
  """Exact endpoint weight iff all considered start states mapping to
  same endpoint share query's donor weight. Permutation sufficient;
  noninjective may pass for actual word/query, otherwise direct."""
  T={};w=self.W[q]
  for s in starts:
   z=s
   for c in word:meter.charge("key_fiber_steps");z=self.delta(c)[z]
   if z in T and T[z]!=w[s]:return None
   T[z]=w[s]
  return T

class OrderSet:
 """Sparse balanced ordered set of global terminal entry tokens.
 Their relative order never changes under global Euler insertions.
 Local AVL ranks found by comparing actual global AVL ranks.
 """
 def __init__(self,G,meter):
  self.G=G;self.me=meter;self.T=EulerAVL(meter);self.refs=[0]
 def prefix(self,key):
  v=self.T.root;z=0
  while v:
   self.me.charge("stratum_order_comparisons");n=self.T.N[v];rank=self.G.rank(self.refs[v])
   if rank<=key:z+=1+self.T.N[n.l].size;v=n.r
   else:v=n.l
  return z
 def insert(self,token):
  key=self.G.rank(token);k=self.prefix(key-1);v=self.T.insert(k,1)
  if v!=len(self.refs):raise AssertionError("stratum token alignment")
  self.refs.append(token);self.me.charge("stratum_terminal_records")
 def count(self,a,b):return self.prefix(b)-self.prefix(a-1)

class Positional:
 """A shared actual raw SAM plus one sparse terminal-order set per
 actually present endpoint key. No dense state×key histogram.
 Query key is actual causal key at launch, or a declared external row.
 """
 def __init__(self,K,L,D,limit,key,meter=None):
  if not isinstance(key,Key):raise ValueError("key model")
  self.key=key;self.me=Meter()if meter is None else meter;self.S=PPMIndex(K,L,D,limit,self.me);self.K=K
  self.z=key.initial;self.seen={self.z};self.recent=deque();self.strata={};self.failed=False
 def append(self,c):
  if self.failed:raise Refused("failed positional")
  try:
   self.S.append(c);e=len(self.S.raw);self.z=self.key.delta(c)[self.z];self.seen.add(self.z)
   if self.z not in self.strata:self.me.charge("stratum_sets");self.strata[self.z]=OrderSet(self.S.tree,self.me)
   self.strata[self.z].insert(self.S.S[self.S.last].entry)
   self.recent.append((e,self.z))
   while self.recent and self.recent[0][0]<=e-self.K:self.recent.popleft()
  except Exception:self.failed=True;raise
 def q_at(self,m):
  if not m:return self.key.initial
  for e,z in self.recent:
   if e==m:return z
  raise Refused("query launch outside recent key ring")
 def snapshot(self,v,m,r,root=False):
  if self.failed:raise Refused("failed positional")
  t=len(self.S.raw)
  if not v and not root:return {}
  if not 1<=r<=self.K or not 0<=m<=t or max(0,m-(self.K-r))<max(0,t-self.K):raise ValueError("causal cut")
  a,b,C=self.S.bound(v);k=self.K-r+1;Z={}
  for z,T in self.strata.items():
   n=T.count(a,b);self.me.charge("stratum_range_queries")
   if n:Z[z]=[n,0,0,0] # total, recent, eligible recent, completion sum
  if sum(x[0]for x in Z.values())!=C:raise AssertionError("stratum partition")
  R=dict(self.recent)
  for e,j in self.S.recent_ranks():
   self.me.charge("stratum_recent_visits")
   if a<=j<=b:
    x=Z[R[e]];x[1]+=1
    if e<=m:x[2]+=1;x[3]+=min(k,m+1-e)
  return {z:(a0-b0+n,(a0-b0)*k+w)for z,(a0,b0,n,w)in Z.items()if a0-b0+n}
 def denominator(self,q=None):
  t=len(self.S.raw)
  if not t:return F(0)
  q=self.z if q is None else q
  if not isinstance(q,int)or isinstance(q,bool)or not 0<=q<self.key.K:raise ValueError("query key")
  W=self.key.W[q];Z=self.snapshot(0,t-1,1,root=True)
  return W[self.key.initial]*min(self.K,t)+sum(W[z]*w for z,(n,w)in Z.items())
 def replay(self):
  self.me.charge("key_fallback_replay_bytes",len(self.S.raw));a=[self.key.initial]
  for c in self.S.raw:a.append(self.key.delta(c)[a[-1]])
  return a
 def moment(self,age,c,q=None):
  t=len(self.S.raw)
  if not isinstance(age,int)or isinstance(age,bool)or age<0 or not isinstance(c,int)or isinstance(c,bool)or not 0<=c<256:raise ValueError("query")
  if age>=self.K or age>t:return F(0),F(0)
  m=t-age;r=age+1;w=bytes(self.S.raw[m:t])+bytes((c,))
  v=self.S.S[self.S.suffix(age)].go.get(c,0)
  if not v:return F(0),F(0)
  q=self.q_at(m)if q is None else q
  if not isinstance(q,int)or isinstance(q,bool)or not 0<=q<self.key.K:raise ValueError("query key")
  T=self.key.fiber(w,q,self.seen,self.me)
  if T is None:
   self.me.charge("key_fiber_fallbacks");A=self.replay();n=z=F(0);W=self.key.W[q]
   for i in range(m-r+1):
    self.me.charge("key_direct_donor_visits")
    if self.S.raw[i:i+r]==w:a=W[A[i]];n+=a;z+=a*(min(self.K,m-i)-age)
   return n,z
  A=self.snapshot(v,m,r)
  if set(A)-set(T):raise AssertionError("actual start-state support")
  self.me.charge("key_fiber_success");return sum(T[k]*n for k,(n,w)in A.items()),sum(T[k]*w for k,(n,w)in A.items())
