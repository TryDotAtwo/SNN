"""Canonical reversible phase factor of finite typed deterministic maps.
PST-like private state maps, actual public mode/event graph. No raw,
training, or assumed cyclic/abelian group.
"""
from dataclasses import dataclass
from collections import deque,defaultdict
from typed_native_quotient import u,blob,Reader

@dataclass(frozen=True)
class Edge:
 src:int
 dst:int
 mapping:tuple
 def __post_init__(self):object.__setattr__(self,'mapping',tuple(self.mapping))
class Graph:
 def __init__(self,sizes,edges):
  self.sizes=tuple(sizes);self.edges=tuple(edges);self.out=[[]for _ in self.sizes]
  if any(type(n)!=int or n<1 for n in self.sizes):raise ValueError('nonempty typed state fiber')
  for i,e in enumerate(self.edges):
   if type(e.src)!=int or type(e.dst)!=int or not 0<=e.src<len(self.sizes)or not 0<=e.dst<len(self.sizes)or len(e.mapping)!=self.sizes[e.src]or any(type(x)!=int or not 0<=x<self.sizes[e.dst]for x in e.mapping):raise ValueError('typed total state map')
   self.out[e.src].append(i)
 def direct_wire(self):
  """Reference direct map bank, not existing model's whole codec."""
  a=b'FDM1'+u(len(self.sizes))+b''.join(map(u,self.sizes))+u(len(self.edges))+b''.join(u(e.src)+u(e.dst)for e in self.edges)
  return a+pack_tables(tuple(e.mapping for e in self.edges))

def canonical(P):
 D={};R=[]
 for x in P:
  if x not in D:D[x]=len(D)
  R.append(D[x])
 return tuple(R)
def groups(P):
 if not P:return ()
 D=[[]for _ in range(max(P)+1)]
 for i,p in enumerate(P):D[p].append(i)
 return tuple(tuple(x)for x in D)

@dataclass
class Minimized:
 graph:Graph
 partition:tuple
 representatives:tuple
 colors:tuple

def observable_minimize(G,colors,charge=lambda n:None):
 """Exact typed deterministic behavior quotient over actual
 public mode edges, ALL needed observer ports supplied as colors.
 Guards affecting legality must be included in actual interface;
 private-dependent path correlation requires joint context graph.
 """
 C=tuple(tuple(x)for x in colors)
 if len(C)!=len(G.sizes)or any(len(x)!=n for x,n in zip(C,G.sizes)):raise ValueError('observer colors')
 P=tuple(canonical(x)for x in C)
 while True:
  Q=[]
  for s,n in enumerate(G.sizes):
   A=[]
   for x in range(n):
    charge(1+len(G.out[s]));A.append((P[s][x],tuple(P[G.edges[e].dst][G.edges[e].mapping[x]]for e in G.out[s])))
   Q.append(canonical(A))
  Q=tuple(Q)
  if Q==P:break
  P=Q
 B=tuple(tuple(x[0]for x in groups(p))for p in P)
 E=tuple(Edge(e.src,e.dst,tuple(P[e.dst][e.mapping[x]]for x in B[e.src]))for e in G.edges)
 return Minimized(Graph(tuple(map(len,B)),E),P,B,tuple(tuple(C[s][x]for x in B[s])for s in range(len(B))))

class UF:
 def __init__(self,n):self.P=list(range(n));self.W=[1]*n
 def find(self,x):
  while self.P[x]!=x:self.P[x]=self.P[self.P[x]];x=self.P[x]
  return x
 def union(self,x,y):
  a,b=self.find(x),self.find(y)
  if a==b:return False
  if self.W[a]<self.W[b]:a,b=b,a
  self.P[b]=a;self.W[a]+=self.W[b];return True

def maximal_factor(G,charge=lambda n:None):
 """Least fiber congruence enforcing every edge's induced map
 injective. All merges forced by forward/backward implications.
 In a strongly connected public component injections become
 permutations after actual phase labels. Arbitrary one-way
 edges may increase phase count.
 """
 U=tuple(UF(n)for n in G.sizes);merges=0;passes=0
 while True:
  changed=False;passes+=1
  for e in G.edges:
   A,B=U[e.src],U[e.dst];L={};R={}
   for x,y in enumerate(e.mapping):
    charge(1);a,b=A.find(x),B.find(y)
    if a in L and B.union(y,L[a]):changed=True;merges+=1
    else:L[a]=y
    # Refresh current roots after possible union, stale entries only
    # defer completion to next pass; every performed merge forced.
    a,b=A.find(x),B.find(y)
    if b in R and A.union(x,R[b]):changed=True;merges+=1
    else:R[b]=x
  if not changed:break
 P=tuple(canonical(U[s].find(i)for i in range(n))for s,n in enumerate(G.sizes))
 F=Factor(G,P);F.merges=merges;F.passes=passes;return F

class Factor:
 """Exact skew product, not independence assertion. Original
 labels retained for existing output rows/controller ABI."""
 def __init__(self,G,partition):
  self.G=G;self.P=tuple(tuple(p)for p in partition)
  if len(self.P)!=len(G.sizes)or any(len(p)!=n or canonical(p)!=p for p,n in zip(self.P,G.sizes)):raise ValueError('canonical partition')
  self.fibers=tuple(groups(p)for p in self.P);self.local=[]
  for n,F in zip(G.sizes,self.fibers):
   z=[0]*n
   for p,A in enumerate(F):
    for i,x in enumerate(A):z[x]=i
   self.local.append(tuple(z))
  self.local=tuple(self.local);self.phase_maps=[];self.fiber_maps=[]
  for e in G.edges:
   pmap=[];fm=[]
   for p,A in enumerate(self.fibers[e.src]):
    p0={self.P[e.dst][e.mapping[x]]for x in A}
    if len(p0)!=1:raise ValueError('forward congruence')
    pmap.append(next(iter(p0)));fm.append(tuple(self.local[e.dst][e.mapping[x]]for x in A))
   if len(set(pmap))!=len(pmap):raise ValueError('backward injectivity')
   self.phase_maps.append(tuple(pmap));self.fiber_maps.append(tuple(fm))
  self.phase_maps=tuple(self.phase_maps);self.fiber_maps=tuple(self.fiber_maps);self.merges=None;self.passes=None
 def encode(self,s,x):return s,self.P[s][x],self.local[s][x]
 def original(self,z):s,p,i=z;return s,self.fibers[s][p][i]
 def step(self,z,e):
  s,p,i=z;E=self.G.edges[e]
  if E.src!=s:raise ValueError('actual public transition')
  return E.dst,self.phase_maps[e][p],self.fiber_maps[e][p][i]
 def cannot_coalesce(self,z,w):
  """Distinct phase of same public mode cannot meet under any
  common unchanged legal edge word. Same phase not sufficient."""
  if z[0]!=w[0]:raise ValueError('need same public mode')
  return z[1]!=w[1]
 def local_bits(self,s,p):return (len(self.fibers[s][p])-1).bit_length()
 def wire(self):
  a=b'RPF1'+u(len(self.P))
  for p in self.P:a+=u(len(p))+u(max(p)+1)+b''.join(map(u,p))
  a+=u(len(self.G.edges))+b''.join(u(e.src)+u(e.dst)for e in self.G.edges)
  T=[]
  for a0,b in zip(self.phase_maps,self.fiber_maps):T.append(a0);T.extend(b)
  return a+pack_tables(T)
 @classmethod
 def read(cls,z):
  R=Reader(z)
  if R.raw(4)!=b'RPF1':raise ValueError('factor tag')
  P=[]
  for _ in range(R.uint()):
   n=R.uint();m=R.uint();p=tuple(R.uint()for _ in range(n))
   if not n or canonical(p)!=p or max(p)+1!=m:raise ValueError('partition')
   P.append(p)
  ab=tuple((R.uint(),R.uint())for _ in range(R.uint()));T=unpack_tables(R);F=tuple(groups(p)for p in P);i=0;E=[]
  for s,t in ab:
   if s>=len(P)or t>=len(P):raise ValueError('mode')
   A=T[i];i+=1
   if len(A)!=len(F[s])or len(set(A))!=len(A)or any(p>=len(F[t])for p in A):raise ValueError('phase map')
   V=[None]*len(P[s])
   for p,B in enumerate(F[s]):
    H=T[i];i+=1;C=F[t][A[p]]
    if len(H)!=len(B)or any(x>=len(C)for x in H):raise ValueError('fiber map')
    for x,j in zip(B,H):V[x]=C[j]
   E.append(Edge(s,t,tuple(V)))
  X=cls(Graph(tuple(map(len,P)),E),P)
  if i!=len(T)or R.i!=len(R.z)or X.wire()!=z:raise ValueError('canonical factor')
  return X

def table(T):return u(len(T))+b''.join(map(u,T))
def pack_tables(T):
 A=tuple(table(x)for x in T);D=tuple(sorted(set(A)));I={x:i for i,x in enumerate(D)}
 a=b'\0'+u(len(A))+b''.join(map(blob,A))
 b=b'\1'+u(len(D))+b''.join(map(blob,D))+u(len(A))+b''.join(u(I[x])for x in A)
 return min((a,b),key=lambda z:(len(z),z))
def unpack_tables(R):
 start=R.i;k=R.raw(1)[0]
 if k not in(0,1):raise ValueError('table mode')
 def read():
  r=Reader(R.blob());T=tuple(r.uint()for _ in range(r.uint()))
  if r.i!=len(r.z)or table(T)!=r.z:raise ValueError('table')
  return T
 D=tuple(read()for _ in range(R.uint()))if k else ();A=tuple(D[R.uint()]if k else read()for _ in range(R.uint()))
 if pack_tables(A)!=R.z[start:R.i]:raise ValueError('canonical table bank')
 return A

def path_consistency(F,start,initial,advance,charge=lambda n:None):
 """Does an exact additional position/action observer state depend
 only on reachable (public mode,phase)? advance(value,edgeID)
 is immutable pure canonical state with descended future semantics.
 One representative per phase; conflicts give two actual words.
 No assumption finite group order of advance needed.
 """
 s,x=start;z=F.encode(s,x);root=z[:2];V={root:initial};P={root:()};Q=deque((root,))
 while Q:
  v=Q.popleft();a=V[v];s,p=v
  for e in F.G.out[s]:
   charge(1);E=F.G.edges[e];w=(E.dst,F.phase_maps[e][p]);b=advance(a,e);path=P[v]+(e,)
   if w in V:
    if V[w]!=b:return dict(status='not-shared',phase=w,first_path=P[w],second_path=path,first_value=V[w],second_value=b)
   else:V[w]=b;P[w]=path;Q.append(w)
 return dict(status='shared',values=V,paths=P)

