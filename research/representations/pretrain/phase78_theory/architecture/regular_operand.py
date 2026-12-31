"""Proper weighted finite-state word operands, exact mask/edge
contractions with all-use occurrence numerators.
"""
from latent_frame import *
from collections import defaultdict,deque
from types import MappingProxyType

FULL=(1<<256)-1
ONE=F(1);ZERO=F(0)
def dot(a,b):return sum((x*y for x,y in zip(a,b)),ZERO)
def ratwire(x):return u(x.numerator)+u(x.denominator)
def invert(A,meter):
 n=len(A)
 M=[list(row)+[F(i==j)for j in range(n)]for i,row in enumerate(A)]
 for j in range(n):
  p=next((i for i in range(j,n)if M[i][j]),None)
  if p is None:raise ValueError("singular proper closure")
  M[j],M[p]=M[p],M[j];z=M[j][j];M[j]=[v/z for v in M[j]]
  for i in range(n):
   if i==j or not M[i][j]:continue
   z=M[i][j];meter.charge("closure_eliminations");M[i]=[a-z*b for a,b in zip(M[i],M[j])]
 return tuple(tuple(row[n:])for row in M)
def scc(adj,rev):
 n=len(adj);seen=set();out=[]
 for q in range(n):
  if q in seen:continue
  stack=[(q,False)]
  while stack:
   x,end=stack.pop()
   if end:out.append(x);continue
   if x in seen:continue
   seen.add(x);stack.append((x,True))
   for y in adj[x]:
    if y not in seen:stack.append((y,False))
 C=[];seen=set()
 for q in reversed(out):
  if q in seen:continue
  a=[];Q=[q];seen.add(q)
  while Q:
   x=Q.pop();a.append(x)
   for y in rev[x]:
    if y not in seen:seen.add(y);Q.append(y)
  C.append(tuple(sorted(a)))
 ix={q:i for i,S in enumerate(C)for q in S}
 if any(ix[x]>ix[y]for x in range(n)for y in adj[x]):raise AssertionError("SCC order")
 return tuple(C),ix

class Word:
 """Proper finite-state raw word source. At each state choose STOP or
 byte-labeled transition. Empty word allowed. All reachable states
 can reach positive STOP, exact a.s.-finite certificate.
 """
 def __setattr__(self,k,v):
  if getattr(self,"_sealed",False):raise AttributeError("immutable word source")
  object.__setattr__(self,k,v)
 def __init__(self,initial,stop,edges,meter=None):
  self.meter=Meter()if meter is None else meter
  a=tuple(map(exact,initial));s=tuple(map(exact,stop));K=len(a);E=defaultdict(F)
  if not K or len(s)!=K or min(a)<0 or sum(a)!=1 or min(s)<0:raise ValueError("initial/stop")
  r=list(s)
  for x,c,y,p in edges:
   p=exact(p)
   if any(not isinstance(v,int)or isinstance(v,bool)for v in (x,c,y))or not 0<=x<K or not 0<=y<K or not 0<=c<256 or p<0:raise ValueError("edge")
   if p:E[x,c,y]+=p;r[x]+=p
  if any(v!=1 for v in r):raise ValueError("proper rows")
  adj=[set()for _ in a];rev=[set()for _ in a]
  for x,c,y in E:adj[x].add(y);rev[y].add(x)
  R={i for i,v in enumerate(a)if v};Q=list(R)
  while Q:
   x=Q.pop()
   for y in adj[x]-R:R.add(y);Q.append(y)
  good={i for i,v in enumerate(s)if v};Q=list(good)
  while Q:
   x=Q.pop()
   for y in rev[x]-good:good.add(y);Q.append(y)
  if R-good:raise ValueError("nonterminating reachable word source")
  # Canonical reachable-only payload; actual counts use trimmed IDs.
  mp={q:i for i,q in enumerate(sorted(R))}
  self.K=len(mp);self.a=tuple(a[q]for q in sorted(R));self.s=tuple(s[q]for q in sorted(R))
  self.E=tuple(sorted((mp[x],c,mp[y],p)for (x,c,y),p in E.items()if x in R))
  T=[defaultdict(F)for _ in mp];B=[defaultdict(F)for _ in mp]
  for x,c,y,p in self.E:T[x][y]+=p;B[y][x]+=p
  self.T=tuple(MappingProxyType(dict(x))for x in T);self.B=tuple(MappingProxyType(dict(x))for x in B)
  self.C,self.cid=scc(self.T,self.B);self.inv={}
  self.cp=self.pack();self._sealed=True
 def pack(self):
  return b"RWS1"+u(self.K)+b"".join(ratwire(x)for x in self.a+self.s)+u(len(self.E))+b"".join(u(x)+u(c)+u(y)+ratwire(p)for x,c,y,p in self.E)
 @classmethod
 def read(cls,b,meter=None):
  if b[:4]!=b"RWS1":raise ValueError("magic")
  i=4
  def take():
   nonlocal i
   x,i=get(b,i);return x
  def rat():return F(take(),take())
  K=take();a=tuple(rat()for _ in range(K));s=tuple(rat()for _ in range(K));E=[]
  for _ in range(take()):E.append((take(),take(),take(),rat()))
  P=cls(a,s,E,meter)
  if i!=len(b)or P.pack()!=b:raise ValueError("canonical source")
  return P
 def _mask(self,m):
  if not isinstance(m,int)or isinstance(m,bool)or m<0 or m&~FULL:raise ValueError("byte mask")
 def forward(self,a,m=FULL):
  self._mask(m);z=[ZERO]*self.K
  if m==FULL:
   for x,v in enumerate(a):
    if not v:continue
    for y,p in self.T[x].items():self.meter.charge("word_edge_visits");z[y]+=v*p
  else:
   for x,c,y,p in self.E:
    self.meter.charge("word_edge_visits")
    if m&(1<<c):z[y]+=a[x]*p
  return tuple(z)
 def backward(self,b,m=FULL):
  self._mask(m);z=[ZERO]*self.K
  if m==FULL:
   for x,row in enumerate(self.T):
    for y,p in row.items():self.meter.charge("word_edge_visits");z[x]+=p*b[y]
  else:
   for x,c,y,p in self.E:
    self.meter.charge("word_edge_visits")
    if m&(1<<c):z[x]+=p*b[y]
  return tuple(z)
 def _inverse(self,i):
  if i not in self.inv:
   S=self.C[i]
   if len(S)==1:
    self.meter.charge("closure_scalar_solves");x=S[0];self.inv[i]=((ONE/(1-self.T[x].get(x,ZERO)),),)
   else:
    self.meter.charge("closure_cells",4*len(S)**2)
    M=tuple(tuple(F(x==y)-self.T[x].get(y,ZERO)for y in S)for x in S)
    self.inv[i]=invert(M,self.meter)
  return self.inv[i]
 def closure(self,b,left=False):
  """(I−T)^−1 b or b (I−T)^−1; solve only SCC blocks.
  Singleton/DAG automatic exact specialization, cached block inverse."""
  if len(b)!=self.K:raise ValueError("closure RHS")
  v=[ZERO]*self.K
  order=range(len(self.C))if left else range(len(self.C)-1,-1,-1)
  for i in order:
   S=self.C[i];M=self._inverse(i);rhs=[]
   for x in S:
    A=self.B[x]if left else self.T[x]
    z=b[x]+sum((p*v[y]for y,p in A.items()if self.cid[y]!=i),ZERO);rhs.append(z)
   for k,x in enumerate(S):
    v[x]=sum((rhs[j]*(M[j][k]if left else M[k][j])for j in range(len(S))),ZERO)
    self.meter.charge("closure_rhs_cells",len(S))
  if any(x<0 for x in v):raise AssertionError("negative closure")
  return tuple(v)
 def _forwards(self,a,masks):
  L=[a]
  for m in masks:L.append(self.forward(L[-1],m))
  return L
 def _backwards(self,b,masks):
  L=[None]*(len(masks)+1);L[-1]=b
  for i in range(len(masks)-1,-1,-1):L[i]=self.backward(L[i+1],masks[i])
  return L
 def _emit_counts(self,N,a,b,m):
  for x,c,y,p in self.E:
   self.meter.charge("word_credit_edges")
   if m&(1<<c):N["byte",x,c,y]+=a[x]*p*b[y]
 def _linear(self,masks,h,terminal,endstop,credit):
  masks=tuple(masks);d=len(masks)
  if len(h)!=d:raise ValueError("stop weights")
  L=self._forwards(self.a,masks);B=[None]*(d+1);B[-1]=terminal
  for i in range(d-1,-1,-1):
   v=self.backward(B[i+1],masks[i]);B[i]=tuple(x+h[i]*s for x,s in zip(v,self.s))
  z=dot(self.a,B[0])
  if not credit:return z,{}
  N=defaultdict(F)
  for x in range(self.K):N["initial",x]+=self.a[x]*B[0][x]
  for i,m in enumerate(masks):
   self._emit_counts(N,L[i],B[i+1],m)
   if h[i]:
    for x,p in enumerate(self.s):N["stop",x]+=L[i][x]*p*h[i]
  if endstop:
   for x,p in enumerate(self.s):N["stop",x]+=L[-1][x]*p*endstop
  return z,{k:v for k,v in N.items()if v}
 def fixed(self,masks,prefix=False,credit=False):
  masks=tuple(masks);return self._linear(masks,(ZERO,)*len(masks),(ONE,)*self.K if prefix else self.s,ZERO if prefix else ONE,credit)
 def prefix_length(self,masks,length_mask,credit=False):
  """Representative length min(actual,d), with d potential byte
  positions. Fictive unobserved tail positions have iid uniform
  auxiliary filler, not actual source emission/credit."""
  masks=tuple(masks);d=len(masks)
  if not isinstance(length_mask,int)or length_mask<0 or length_mask>> (d+1):raise ValueError("length mask")
  filler=[ONE]*(d+1)
  for i in range(d-1,-1,-1):
   self._mask(masks[i]);filler[i]=filler[i+1]*F(masks[i].bit_count(),256)
  h=tuple(filler[i]if length_mask&(1<<i)else ZERO for i in range(d))
  terminal=(F(bool(length_mask&(1<<d))),)*self.K
  return self._linear(masks,h,terminal,ZERO,credit)
 def long(self,head,tail,dummy=FULL,credit=False):
  """At least one arbitrary middle byte; fixed first/last edge masks.
  Unique split per actual complete word. Fictive dummy independent."""
  head=tuple(head);tail=tuple(tail);self._mask(dummy);f=F(dummy.bit_count(),256)
  L=self._forwards(self.a,head);a=L[-1];V=self._backwards(self.s,tail);b=V[0]
  A=self.closure(a,left=True);B=self.closure(b)
  m=tuple(x-y for x,y in zip(A,a));v=tuple(x-y for x,y in zip(B,b))
  if any(x<0 for x in m+v):raise AssertionError("positive middle")
  z=dot(m,b)
  if z!=dot(a,v):raise AssertionError("middle transpose")
  if not credit:return f*z,{}
  H=self._backwards(v,head);T=self._forwards(m,tail);N=defaultdict(F)
  for x in range(self.K):N["initial",x]+=self.a[x]*H[0][x];N["stop",x]+=T[-1][x]*self.s[x]
  for i,t in enumerate(head):self._emit_counts(N,L[i],H[i+1],t)
  for i,t in enumerate(tail):self._emit_counts(N,T[i],V[i+1],t)
  # T(I−T)^−1 = (I−T)^−1−I. Mark any actual middle
  # emission by F dT F; mandatory length≥1 already respected.
  self._emit_counts(N,A,B,FULL)
  return f*z,{k:f*v for k,v in N.items()if v and f}
 def long_interval(self,head,tail,steps,dummy=FULL):
  """Certified positive tail fallback, no truncation renormalization.
  Upper residual <= actual survival mass before omitted middle lengths."""
  if not isinstance(steps,int)or steps<0:raise ValueError("steps")
  self._mask(dummy);f=F(dummy.bit_count(),256)
  a=self._forwards(self.a,tuple(head))[-1];b=self._backwards(self.s,tuple(tail))[0]
  v=self.forward(a);z=ZERO
  for _ in range(steps):z+=dot(v,b);v=self.forward(v)
  return f*z,f*(z+sum(v))
