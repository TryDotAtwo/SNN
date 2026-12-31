"""Exact incremental compressed CTW and outward bounded-mantissa
batch/online scorer. Known bit phase, BOS, no hidden padded context.
Reference Python, external finite lengths and doc resets."""
from ctw_core import *
import expert_odds_dyadic as dy
class Exact:
 def __init__(self):self.one=O;self.zero=Z;self.log=Counter()
 def exact(self,x):return F(x)
 def add(self,a,b):return a+b
 def mul(self,a,b):return a*b
 def div(self,a,b):return a/b
 def product(self,S):return prod(S,start=O)
 def chain(self,K,W,L):return Kchain(K,W,L)
class Bounded(dy.Arithmetic):
 def chain(self,K,W,L):
  if not L:return W
  # Avoid materializing 2^L-1 for a long compressed raw history.
  w=dy.Box(dy.D(1,-L),dy.D(1,-L))
  if L<=self.p:q=self.exact(1-F(1,1<<L))
  else:q=dy.Box(dy.D((1<<self.p)-1,-self.p),dy.O)
  return self.add(self.mul(K,q),self.mul(W,w))
def sumc(c,b):return (c[0]+(b==0),c[1]+(b==1))
@dataclass(frozen=True)
class Node:
 key:int
 depth:int
 c:tuple
 t:tuple
 ch:tuple
 K:object
 T:object
 W:object
class Adaptive:
 """Compressed persistent speculative update. Only actual teacher bit
 commits. Exact mode Fraction reference; positive interval mode
 underlying same law, no approximate posterior accepted as exact."""
 def __init__(self,D=None,*,precision=None,bitwork_cap=None):
  if D is not None and (type(D)!=int or D<0):raise ValueError("depth")
  self.D=D;self.A=Exact()if precision is None else Bounded(precision,bitwork_cap);self.roots=[self.empty()for _ in range(8)];self.log=Counter();self.reset()
 def empty(self):
  A=self.A;return Node(0,0,(0,0),(0,0),(None,None),A.one,A.one,A.one)
 def reset(self):self.h=0;self.n=0;self.phase=0;self.pending={}
 def W(self,d,c,t,ch,K,T):
  A=self.A
  if self.D is not None and d==self.D or not any(ch):return K
  x=T
  for k in ch:
   if k is not None:x=A.mul(x,A.chain(k.K,k.W,k.depth-d-1))
  return A.mul(A.add(K,x),A.exact(F(1,2)))
 def leaf(self,h,L,b):
  A=self.A;c=sumc((0,0),b);x=A.exact(F(1,2));return Node(h&((1<<L)-1),L,c,c,(None,None),x,x,x)
 def virtual(self,c,d):
  A=self.A;B=[None,None];B[c.key>>d&1]=c
  return Node(c.key&((1<<d)-1),d,c.c,(0,0),tuple(B),c.K,A.one,A.chain(c.K,c.W,c.depth-d))
 def update_local(self,N,b,branch=None,child=None):
  A=self.A;c=sumc(N.c,b);K=A.mul(N.K,A.exact(kt_prob(N.c,b)));t=N.t;T=N.T;ch=N.ch
  if branch is None:t=sumc(t,b);T=A.mul(T,A.exact(kt_prob(N.t,b)))
  else:
   ch=list(ch);ch[branch]=child;ch=tuple(ch)
  w=self.W(N.depth,c,t,ch,K,T);self.log["updated_nodes"]+=1
  return Node(N.key,N.depth,c,t,ch,K,T,w)
 def add(self,r,h,L,b):
  S=[];v=r
  while True:
   if L==v.depth:q=self.update_local(v,b);break
   a=h>>v.depth&1;k=v.ch[a]
   if k is None:q=self.update_local(v,b,a,self.leaf(h,L,b));break
   d=min(L,k.depth);x=(h^k.key)&((1<<d)-1);p=(x&-x).bit_length()-1 if x else d
   if p<k.depth:
    assert p>v.depth
    w=self.virtual(k,p)
    if L==p:w=self.update_local(w,b)
    else:w=self.update_local(w,b,h>>p&1,self.leaf(h,L,b))
    q=self.update_local(v,b,a,w);self.log["edge_splits"]+=1;break
   S.append((v,a));v=k
  for v,a in reversed(S):q=self.update_local(v,b,a,q)
  return q
 def predict_bit(self,b=1):
  if b not in(0,1):raise ValueError("bit")
  if b not in self.pending:self.pending[b]=self.add(self.roots[self.phase],self.h,self.n,b)
  return self.A.div(self.pending[b].W,self.roots[self.phase].W)
 def observe_bit(self,b):
  if b not in(0,1):raise ValueError("bit")
  if b not in self.pending:self.pending[b]=self.add(self.roots[self.phase],self.h,self.n,b)
  self.roots[self.phase]=self.pending[b];self.h=(self.h<<1)|b;self.n+=1
  if self.D is not None:self.h&=(1<<self.D)-1;self.n=min(self.n,self.D)
  self.phase=(self.phase+1)%8;self.pending={}
 def observe(self,x):
  for b in bits(bytes([x])):self.observe_bit(b)
 def evidence(self):return self.A.product(x.W for x in self.roots)
 def payload(self):
  Q=list(self.roots);n=0;k=0
  while Q:
   z=Q.pop();n+=1;k+=max(1,z.key.bit_length());Q.extend(x for x in z.ch if x is not None)
  return dict(nodes=n,representative_key_bits=k,history_bits=self.h.bit_length(),not_hard_RSS=True)

def batch_interval(A,D=None,p=48,bitwork_cap=None):
 """Exact CTW bounded-mantissa interval from compressed observed
 counts. KT via heavy-child start and light observations, cache
 identical count pairs; avoids enormous factorial/comb integers.
 At most N(1+log2 N) missing KT factors (laminar heavy-light)."""
 ar=Bounded(p,bitwork_cap);K={};T={};W={};cache={(0,0):ar.one};L=Counter()
 def get(c,base=(0,0),v=None):
  if c in cache:L["kt_cache_hits"]+=1;return cache[c]
  K0=ar.one if v is None else v;a,b=base
  for x in range(a,c[0]):K0=ar.mul(K0,ar.exact(F(2*x+1,2*(x+b+1))));L["kt_updates"]+=1
  a=c[0]
  for y in range(b,c[1]):K0=ar.mul(K0,ar.exact(F(2*y+1,2*(a+y+1))));L["kt_updates"]+=1
  cache[c]=K0;return K0
 for j in reversed(A.order()):
  c=A.counts(j);t=A.term(j);T[j]=get(t);Q=[(t,T[j])]
  for b in (0,1):
   k=A.child(j,b)
   if k>=0:Q.append((A.counts(k),K[k]))
  q,v=max(Q,key=lambda x:sum(x[0]));K[j]=get(c,q,v)
  if D is not None and A.depth[j]>=D or len(Q)==1:W[j]=K[j];continue
  s=T[j]
  for b in (0,1):
   k=A.child(j,b)
   if k>=0:s=ar.mul(s,ar.chain(K[k],W[k],A.edge_length(j,k)-1))
  W[j]=ar.mul(ar.add(K[j],s),ar.exact(F(1,2)))
 z=ar.product(W[j]for j in A.roots)
 L.update(ar.log);L["distinct_kt_counts"]=len(cache);L["precision"]=p;return z,dict(L)
