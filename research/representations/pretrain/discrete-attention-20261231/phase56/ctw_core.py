"""Phase-separated binary CTW over reversed raw bit histories, BOS
terminal bucket, compressed Patricia training trie. No corpus source
pointers in final frozen model (separate codec)."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import prod
from array import array
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
Z=F(0);O=F(1)
class Refuse(Exception):pass
def bits(data):
 for x in data:
  for i in range(7,-1,-1):yield (x>>i)&1
def kt_prob(c,b):return F(2*c[b]+1,2*(sum(c)+1))
@lru_cache(None)
def kt(c):
 a,b=c;n=a+b
 # Integer binomial identity: KT = C(2a,a) C(2b,b) /
 # (4^n C(n,a)). Ordered sequence probability, not count PMF.
 from math import comb
 return F(comb(2*a,a)*comb(2*b,b),(1<<(2*n))*comb(n,a))
def Kchain(K,W,L):
 if not L:return W
 return K+(W-K)/(1<<L)
class Arena:
 """Compact columns; representative edge tape only during training."""
 def __init__(self,tape=None,cap=None):
  self.tape=tape;self.cap=cap;self.depth=array("I");self.pos=array("I");self.ch0=array("i");self.ch1=array("i");self.t0=array("Q");self.t1=array("Q");self.c0=array("Q");self.c1=array("Q");self.roots=tuple(self.new(0,0)for _ in range(8));self.log=Counter()
 def new(self,d,p):
  if self.cap is not None and len(self.depth)>=self.cap:raise Refuse("training arena nodes")
  j=len(self.depth);self.depth.append(d);self.pos.append(p);self.ch0.append(-1);self.ch1.append(-1);self.t0.append(0);self.t1.append(0);self.c0.append(0);self.c1.append(0);return j
 def child(self,j,b):return(self.ch1 if b else self.ch0)[j]
 def setchild(self,j,b,k):(self.ch1 if b else self.ch0).__setitem__(j,k)
 def term(self,j):return self.t0[j],self.t1[j]
 def counts(self,j):return self.c0[j],self.c1[j]
 def addbit(self,j,b):
  if b:self.t1[j]+=1
  else:self.t0[j]+=1
 def order(self):
  S=list(self.roots);Q=array("I")
  while S:
   j=S.pop();Q.append(j)
   for b in (0,1):
    k=self.child(j,b)
    if k>=0:S.append(k)
  return Q
 def pool(self):
  for j in reversed(self.order()):
   a,b=self.term(j)
   for s in (0,1):
    k=self.child(j,s)
    if k>=0:a+=self.c0[k];b+=self.c1[k]
   self.c0[j]=a;self.c1[j]=b
  self.log["nodes"]=len(self.depth);self.log["column_payload_bytes"]=sum(len(x)*x.itemsize for x in (self.depth,self.pos,self.ch0,self.ch1,self.t0,self.t1,self.c0,self.c1))
 def edge_length(self,j,k):return self.depth[k]-self.depth[j]
 def label(self,j,k,b,L=None):
  n=self.edge_length(j,k)if L is None else L
  if n==1:return b,1
  if self.tape is None:raise AssertionError("full trie one step")
  # Actual raw context order most recent first, packed little-endian
  # bits. First branch identity implicit in frozen child flag.
  p=self.pos[k]+self.depth[j];x=0
  for i in range(n-1,-1,-1):x=(x<<1)|int(self.tape[p+i]-1)
  assert x&1==b
  return x,n
 def CTW(self,D=None):
  W={};K={};T={}
  for j in reversed(self.order()):
   p=kt(self.counts(j));t=kt(self.term(j));K[j]=p;T[j]=t
   if D is not None and self.depth[j]>=D:W[j]=p;continue
   for b in (0,1):
    k=self.child(j,b)
    if k>=0:t*=Kchain(K[k],W[k],self.edge_length(j,k)-1)
   W[j]=(p+t)/2
  return prod((W[q]for q in self.roots),start=O)

def rolling(docs,D,cap=None):
 """Exact bounded full context trie, compact columns, no expanded raw
 bit tape/storage pointer. Every node is ordinary one-bit edge."""
 A=Arena(cap=cap);m=(1<<D)-1;N=0
 for doc in docs:
  h=0;t=0
  for b in bits(doc):
   j=A.roots[t%8];L=min(D,t)
   for d in range(L):
    a=h>>d&1;k=A.child(j,a)
    if k<0:k=A.new(d+1,0);A.setchild(j,a,k)
    j=k
   A.addbit(j,b);h=((h<<1)|b)&m;t+=1;N+=1
 A.pool();A.log["raw_bits"]=N;A.log["builder"]="rolling";A.log["depth"]=D
 return A

def suffix_build(docs,D=None,cap=None,workspace_bytes=None):
 """Exact NumPy suffix-prefix rank doubling + vector LCP among phase
 subsequences. Finite reversed histories separated by code0 (bits1,2);
 LCP clipped to actual history/BOS and optional depth. No O(T^2) label
 materialization, no repeated full reversed-history keys."""
 import numpy as np
 N=8*sum(map(len,docs));n=N+len(docs)
 if not n or n>=2**32 or 2*N+8>=2**31:raise Refuse("32-bit arena ABI")
 H=max((max(0,8*len(d)-1) for d in docs),default=0)
 D=H if D is None else min(D,H)
 # Explicit payload bound incl worst rank passes & arrays, not NumPy
 # allocator/process overhead. Caller can use rolling fallback.
 stages=max(1,(max(1,D)-1).bit_length()+1)
 if workspace_bytes is not None and n*(56+4*stages)+min(2*N+8,context_node_bound(N,D))*52>workspace_bytes:raise Refuse("suffix payload upper")
 x=np.zeros(n,dtype=np.uint8);meta=np.full(n,255,dtype=np.uint8);lens=np.zeros(n,dtype=np.uint32);p=0
 for raw in docs:
  y=np.unpackbits(np.frombuffer(raw,dtype=np.uint8))[::-1];T=len(y)
  x[p:p+T]=y+1
  t=np.arange(T-1,-1,-1,dtype=np.uint32)
  lens[p+1:p+T+1]=np.minimum(t,D);meta[p+1:p+T+1]=((t&7)*2+y).astype(np.uint8);p+=T+1
 r=x.astype(np.uint32)+1;R=[r];k=1;order=None
 while k<max(1,D) and k<n:
  z=r.astype(np.uint64)<<32;z[:-k]|=r[k:]
  order=np.argsort(z,kind="stable");v=z[order]
  rr=np.empty(n,dtype=np.uint32);a=np.empty(n,dtype=np.bool_);a[0]=True;a[1:]=v[1:]!=v[:-1]
  rr[order]=np.cumsum(a,dtype=np.uint32);r=rr;R.append(r);k*=2
  del z,v,a
  if int(r.max())==n:break
 if order is None:order=np.argsort(r,kind="stable")
 A=Arena(x,cap);steps=0
 for phase in range(8):
  pp=order[(meta[order]<16)&(meta[order]//2==phase)];L=lens[pp];lc=np.zeros(len(pp),dtype=np.uint32)
  if len(pp)>1:
   a=pp[:-1];b=pp[1:];lim=np.minimum(L[:-1],L[1:]);z=np.zeros(len(a),dtype=np.int64)
   for i in range(len(R)-1,-1,-1):
    s=1<<i;j=np.flatnonzero(z+s<=lim)
    if len(j):
     t=j[R[i][a[j]+z[j]]==R[i][b[j]+z[j]]];z[t]+=s
    steps+=len(j)
   lc[1:]=z.astype(np.uint32)
  S=[A.roots[phase]];prev=None
  for p0,L0,l0 in zip(pp,L,lc):
   p0=int(p0);L0=int(L0);l0=int(l0);last=None
   while A.depth[S[-1]]>l0:last=S.pop()
   j=S[-1]
   if A.depth[j]<l0:
    if last is None:raise AssertionError("LCP")
    # replace previous rightmost edge with new actual branch node
    m=int(prev);k0=A.new(l0,m);a=int(x[m+A.depth[j]]-1)
    assert A.child(j,a)==last;A.setchild(j,a,k0);A.setchild(k0,int(x[m+l0]-1),last);S.append(k0);j=k0
   if A.depth[j]<L0:
    k0=A.new(L0,p0);a=int(x[p0+A.depth[j]]-1)
    assert A.child(j,a)==-1;A.setchild(j,a,k0);S.append(k0);j=k0
   A.addbit(j,int(meta[p0]&1));prev=p0
 A.pool();A.log["raw_bits"]=N;A.log["builder"]="suffix";A.log["depth"]=D;A.log["rank_stages"]=len(R);A.log["vector_lcp_tests"]=steps;A.log["rank_payload_bytes"]=sum(u.nbytes for u in R);A.log["tape_payload_bytes"]=x.nbytes
 return A
def context_node_bound(N,D):
 a=8+N*D
 if D+1>(a//8+1).bit_length():return a
 return min(8*((1<<(D+1))-1),a)
def resource_plan(docs,workspace_bytes,*,work_limit=None):
 """Choose maximum depth among admitted packed payload/work plans.
 Full suffix if feasible; bounded rolling otherwise; actual cap,
 never tune D to target performance. Named work models separate."""
 N=8*sum(map(len,docs));H=max((max(0,8*len(d)-1)for d in docs),default=0);n=N+len(docs)
 if type(workspace_bytes)!=int or workspace_bytes<0:raise ValueError("payload budget")
 def S(d):
  stages=max(1,(max(1,d)-1).bit_length()+1);B=n*(56+4*stages)+min(2*N+8,context_node_bound(N,d))*52
  return dict(builder="suffix",depth=d,workspace_upper=B,named_work=n*stages)
 def R(d):return dict(builder="rolling",depth=d,workspace_upper=52*context_node_bound(N,d),named_work=N*d,node_cap=context_node_bound(N,d))
 def ok(x):return x["workspace_upper"]<=workspace_bytes and(work_limit is None or x["named_work"]<=work_limit)
 def best(fn):
  if not ok(fn(0)):return None
  lo=0;hi=H+1
  while lo+1<hi:
   d=(lo+hi)//2
   if ok(fn(d)):lo=d
   else:hi=d
  return fn(lo)
 A=[x for x in (best(S),best(R))if x is not None]
 if not A:raise Refuse("minimum context payload")
 # Preserve exact deepest context menu; comparable logical payload
 # secondary. No assumption rank-sort and per-event step wall equal.
 return max(A,key=lambda x:(x["depth"],-x["workspace_upper"]))
def build(docs,workspace_bytes,*,work_limit=None):
 docs=tuple(docs);P=resource_plan(docs,workspace_bytes,work_limit=work_limit)
 # Explicit resource guarantee scoped to packed array payload estimates.
 if P["builder"]=="suffix":A=suffix_build(docs,P["depth"],workspace_bytes=workspace_bytes)
 else:A=rolling(docs,P["depth"],P["node_cap"])
 return A,P
