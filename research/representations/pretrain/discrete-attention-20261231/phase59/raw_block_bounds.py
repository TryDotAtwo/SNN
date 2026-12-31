"""Certified bitset count/entropy bounds for raw predicate partitions.
All floating ranks are unnecessary here; ticks are exact outward integers.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
from collections import Counter
from dataclasses import dataclass
from certified_log_accumulation import log2_bounds
from raw_block_codec import feature_wire,key_bytes,header,off
from time import perf_counter
from ctw_mdl import Refuse


def counts(M,Y):return tuple((M&y).bit_count()for y in Y)
def partition(A,M):
 z=[]
 for c in A:
  x=c&M;y=c^x
  if x:z.append(x)
  if y:z.append(y)
 return tuple(sorted(z))

def signatures(features,M,lookup):
 A={0:M}
 for i,f in enumerate(features):
  B={};m=lookup[f]
  for s,z in A.items():
   a=z&m;b=z^a
   if a:B[s|1<<i]=a
   if b:B[s]=b
  A=B
 return A

class Ticks:
 def __init__(self,Y,P,*,deadline=float('inf'),cache_cap=None):
  self.Y=tuple(Y);self.N=sum(y.bit_count()for y in Y);self.ALL=(1<<self.N)-1;self.P=tuple(P)
  if len(Y)!=len(P)or self.N<=0 or any(y<0 for y in Y)or any(Y[i]&Y[j]for i in range(len(Y))for j in range(i))or sum(Y)!=self.ALL or min(P)<=0:raise ValueError('label partition')
  self.p=(8*self.N).bit_length();self.S=1<<self.p;self.L=[0];self.U=[0]
  for i in range(1,self.N+1):
   if perf_counter()>=deadline:raise Refuse('exact log prep deadline')
   a,b=log2_bounds(i,self.p);self.L.append(i*a);self.U.append(i*b)
  l,h=log2_bounds(sum(P),self.p);self.BL=[];self.BU=[]
  for p in P:a,b=log2_bounds(p,self.p);self.BL.append(l-b);self.BU.append(h-a)
  self.base_loss=self.raw(counts(self.ALL,Y));self.log=Counter();self.cache={};self.cache_cap=cache_cap
 def raw(self,c):return sum(n*u for n,u in zip(c,self.BU))
 def loss_lo(self,c):return self.L[sum(c)]-sum(self.U[n]for n in c)
 def gain(self,c):
  # Max empirical log likelihood vs fixed base. Exact outward upper.
  return self.raw(c)-max(0,self.loss_lo(c))
 def entropy_gain(self,n,lo,hi):
  # Max n*binary entropy for integer t in [lo,hi]. Concave maximum at
  # nearest middle. Use directed table, clamp by n*1 exact.
  t=min(hi,max(lo,n//2));return min(n*self.S,self.U[n]-self.L[t]-self.L[n-t])
 def uppart(self,A,k):
  fee=8*self.S*(key_bytes(k)+1)
  return sum(max(0,self.gain(counts(m,self.Y))-fee)for m in A)
 def split_box(self,c,lo,hi,k,vertex_budget,charged=True):
  # Safe inexpensive information bound for all completions.
  key=tuple(c),lo,hi,key_bytes(k),charged
  if key in self.cache:self.log['box_cache_hits']+=1;return self.cache[key]
  n=sum(c);fee=8*self.S*(key_bytes(k)+1)if charged else 0;g=min(self.raw(c),self.gain(c)+self.entropy_gain(n,sum(lo),sum(hi)));upper=max(0,g-fee)
  V=[i for i,(a,b)in enumerate(zip(lo,hi))if a<b];N=1<<len(V)
  if vertex_budget is None or self.log['vertices']+N<=vertex_budget:
   z=0;t=list(lo)
   for b in product((0,1),repeat=len(V)):
    for j,i in enumerate(V):t[i]=hi[i]if b[j]else lo[i]
    u=tuple(c[i]-t[i]for i in range(len(c)));z=max(z,max(0,self.gain(t)-fee)+max(0,self.gain(u)-fee));self.log['vertices']+=1
   upper=min(upper,z)
   if self.cache_cap is None or len(self.cache)<self.cache_cap:self.cache[key]=upper
  else:self.log['cheap_box_only']+=1
  return upper

@dataclass
class Node:
 lo:int;hi:int;mask_all:int;mask_any:int;lower:tuple;upper:tuple;fee:int;left:object=None;right:object=None
class Index:
 def __init__(self,features,Y,ALL,deadline=float('inf')):
  # features list ((channel,bytes),mask). One shortest raw representative
  # per observed support; preserve actual raw semantics when decoding.
  D={}
  for f,m in features:
   if not 0<m<ALL:continue
   k=len(feature_wire(f));old=D.get(m)
   if old is None or (k,f)<(old[0],old[1]):D[m]=k,f
  A=[(counts(m,Y),k,f,m)for m,(k,f)in D.items()];A.sort(key=lambda a:(a[0],a[1],a[3],a[2]));self.A=tuple(A);self.lookup={f:m for c,k,f,m in A};self.Y=tuple(Y);self.ALL=ALL;self.nodes=0;self.deadline=deadline
  def make(lo,hi):
   if perf_counter()>=deadline:raise Refuse('feature index deadline')
   self.nodes+=1
   if hi-lo==1:
    c,k,f,m=A[lo];return Node(lo,hi,m,m,c,c,k)
   m=(lo+hi)//2;a=make(lo,m);b=make(m,hi);return Node(lo,hi,a.mask_all&b.mask_all,a.mask_any|b.mask_any,tuple(min(x,y)for x,y in zip(a.lower,b.lower)),tuple(max(x,y)for x,y in zip(a.upper,b.upper)),min(a.fee,b.fee),a,b)
  self.root=make(0,len(A))if A else None;self.min_fee=0 if not A else self.root.fee
 def bound(self,T,A,node,k,vertex_budget=None,charged=True):
  C=len(self.Y);Z=0
  for M in A:
   c=counts(M,self.Y);lo=[];hi=[]
   for j,y in enumerate(self.Y):
    # Exact Fréchet class counts + certain/possible bit mask envelope.
    l=max((M&y&node.mask_all).bit_count(),node.lower[j]-(y&~M).bit_count(),0);h=min((M&y&node.mask_any).bit_count(),node.upper[j],c[j]);assert l<=h;lo.append(l);hi.append(h)
   Z+=T.split_box(c,tuple(lo),tuple(hi),k,vertex_budget,charged)
  return Z
