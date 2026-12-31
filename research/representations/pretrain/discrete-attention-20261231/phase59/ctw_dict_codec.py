"""CTD1 actual proper-row dictionary codec.
Topology prefixes are self-delimiting eight phase roots. References
appear in preorder (main row, BOS row, child0,child1); encode their
ordered sequence as fixed-width indices or exact occupancy+multiset
enumeration, whichever is fewer actual bytes. No data pointers."""
from ctw_quant_joint import QModel
from ctw_quant_row import row_wire,read_row,normalize
from ctw_mdl import uv,vi,ul
from dataclasses import dataclass
from collections import Counter
from math import comb
from functools import lru_cache
REF=3
@dataclass(frozen=True)
class DNode:
 counts:object # int dictionary ref OR tuple positive reduced odds
 term:object=None
 children:tuple=()
class Fenwick:
 def __init__(self,c):
  self.n=len(c);self.t=[0]*(self.n+1)
  for i,v in enumerate(c):self.add(i,v)
 def add(self,i,v):
  i+=1
  while i<=self.n:self.t[i]+=v;i+=i&-i
 def prefix(self,i):
  v=0
  while i:v+=self.t[i];i-=i&-i
  return v
 def select(self,k):
  # kth remaining item, zero-based, cumulative exact counts
  if not 0<=k<self.prefix(self.n):raise ValueError("ordinal")
  j=0;b=1<<(self.n.bit_length()-1)
  while b:
   u=j+b
   if u<=self.n and self.t[u]<=k:k-=self.t[u];j=u
   b>>=1
  return j
def width(N):
 if N<=0:raise ValueError("cardinality")
 return (N-1).bit_length()
def nbytes(bits):return (bits+7)//8
def multinomial(m):
 z=1;s=0
 for c in m:
  if type(c)!=int or c<0:raise ValueError("occupancy")
  z*=comb(s+c,c);s+=c
 return z
def comp_rank(m):
 if not m or any(type(x)!=int or x<0 for x in m):raise ValueError("composition")
 r=s=0
 for j,x in enumerate(m[:-1],1):s+=x;r+=comb(s+j-1,j)
 return r
def comp_unrank(R,D,r):
 if D<1 or R<0 or not 0<=r<comb(R+D-1,D-1):raise ValueError("composition rank")
 if D==1:return (R,)
 k=D-1;n=R+k;V=[0]*k;h=n
 for i in range(k,0,-1):
  l=i-1;u=h
  while l+1<u:
   m=(l+u)//2
   if comb(m,i)<=r:l=m
   else:u=m
  V[i-1]=l;r-=comb(l,i);h=l
 assert not r
 return tuple([V[0]]+[b-a-1 for a,b in zip(V,V[1:])]+[n-1-V[-1]])
def sequence_rank(seq,m):
 C=list(m);F=Fenwick(C);n=sum(C);M=multinomial(C);r=0
 if len(seq)!=n:raise ValueError("sequence length")
 for i in seq:
  if type(i)!=int or not 0<=i<len(C) or C[i]<=0:raise ValueError("reference occupancy")
  x=F.prefix(i);a=M*x;assert a%n==0;r+=a//n
  a=M*C[i];assert a%n==0;M=a//n;C[i]-=1;F.add(i,-1);n-=1
 assert not n and M==1;return r
def sequence_unrank(m,r):
 C=list(m);F=Fenwick(C);n=sum(C);M=multinomial(C);V=[]
 if not 0<=r<M:raise ValueError("sequence rank")
 while n:
  i=F.select(r*n//M);x=F.prefix(i);a=M*x;assert a%n==0;r-=a//n
  a=M*C[i];assert a%n==0;M=a//n;assert 0<=r<M;C[i]-=1;F.add(i,-1);n-=1;V.append(i)
 return tuple(V)
def layout(m):
 """Exact fixed/enum byte prices, given active ordered occupancy.
 Weak compositions make occupancy cost monotone under deletion/merge."""
 D=len(m);R=sum(m)
 if not D or not R or any(c<=0 for c in m):raise ValueError("active occupancy")
 b=width(D);fixed=R*b
 c=width(comb(R+D-1,D-1));s=width(multinomial(m));enum=c+s
 mode=0 if nbytes(fixed)<=nbytes(enum)else 1
 return mode,nbytes(fixed if not mode else enum),fixed,c,s
def encode_tail(seq,m):
 mode,B,f,c,s=layout(tuple(m));D=len(m)
 if not mode:
  b=width(D);z=0
  for j,i in enumerate(seq):z|=i<<(b*j)
 else:z=comp_rank(m)|(sequence_rank(seq,m)<<c)
 return mode,z.to_bytes(B,"little")
def decode_tail(raw,R,D,mode):
 if D<=0 or R<D or mode not in(0,1):raise ValueError("tail shape")
 z=int.from_bytes(raw,"little")
 if not mode:
  b=width(D);bits=R*b
  if len(raw)!=nbytes(bits)or z>>bits:raise ValueError("tail padding/length")
  seq=tuple((z>>(b*i))&((1<<b)-1)for i in range(R))
  if any(i>=D for i in seq):raise ValueError("reference index")
  C=Counter(seq);m=tuple(C[i]for i in range(D))
 else:
  wc=width(comb(R+D-1,D-1));m=comp_unrank(R,D,z&((1<<wc)-1));ws=width(multinomial(m));bits=wc+ws
  if len(raw)!=nbytes(bits)or z>>bits:raise ValueError("tail padding/length")
  seq=sequence_unrank(m,z>>wc)
 if any(c<=0 for c in m)or layout(m)[:2]!=(mode,len(raw)):raise ValueError("noncanonical/unused dictionary")
 return seq,m
def nodes(roots):
 Q=list(reversed(roots))
 while Q:
  z=Q.pop();yield z
  Q.extend(v for b,k,n,v in reversed(z.children))
def map_roots(roots,fn):
 R={};Q=[(z,False)for z in reversed(roots)]
 while Q:
  z,t=Q.pop()
  if not t:
   Q.append((z,True));Q.extend((v,False)for b,k,n,v in z.children);continue
  R[id(z)]=DNode(fn(z.counts),None if z.term is None else fn(z.term),tuple((b,k,n,R[id(v)])for b,k,n,v in z.children))
 return tuple(R[id(z)]for z in roots)
def active(roots,E):
 U=set()
 for z in nodes(roots):
  for x in(z.counts,z.term):
   if type(x)==int:
    if not 0<=x<len(E):raise ValueError("reference")
    U.add(normalize(E[x]))
   elif x is not None:normalize(x)
 V=tuple(sorted(U));I={w:i for i,w in enumerate(V)}
 return map_roots(roots,lambda x:I[normalize(E[x])]if type(x)==int else normalize(x)),V
def topo_pack(roots):
 if len(roots)!=8:raise ValueError("phase roots")
 out=bytearray();refs=[];Q=[("node",z)for z in reversed(roots)]
 def row(x):
  if type(x)==int:refs.append(x);return REF,b""
  return row_wire(x)
 while Q:
  t,x=Q.pop()
  if t=="edge":
   b,k,n,v=x
   if not n or b not in(0,1)or k&1!=b or k>>n or (not v.children and v.term is None and n!=1):raise ValueError("edge")
   out+=uv(n)+(k>>1).to_bytes((n-1+7)//8,"little");Q.append(("node",v));continue
  B=[b for b,k,n,v in x.children]
  if B!=sorted(set(B))or any(b not in(0,1)for b in B):raise ValueError("branches")
  m,r=row(x.counts);f=m<<3|sum(1<<b for b in B);s=b""
  if x.term is not None:m,s=row(x.term);f|=4|(m<<5)
  out.append(f);out+=r+s
  for e in reversed(x.children):Q.append(("edge",e))
 return bytes(out),tuple(refs)
def price(E,linear_bytes,m):
 """Exact portable bytes with canonical unused-entry deletion.
 E unique normalized dictionary candidate values, m full occupancy."""
 if len(E)!=len(m)or any(c<0 for c in m):raise ValueError("occupancy")
 V=tuple((w,c)for w,c in zip(E,m)if c)
 if not V:return 4+linear_bytes
 U=tuple(c for w,c in V);return 4+ul(len(V))+1+sum(1+len(row_wire(w)[1])for w,c in V)+linear_bytes+layout(U)[1]
def pack(roots,E):
 if not roots:return b""
 R,V=active(roots,tuple(E));t,seq=topo_pack(R)
 if not seq:
  assert not V;return b"CTQ1"+t
 C=Counter(seq);m=tuple(C[i]for i in range(len(V)));mode,tail=encode_tail(seq,m);out=bytearray(b"CTD1"+uv(len(V))+bytes([mode]))
 for w in V:k,row=row_wire(w);out.append(k);out+=row
 out+=t+tail
 assert len(out)==price(V,len(t),m);return bytes(out)
def unpack(w):
 if not w:return (),(),(),0
 if w[:4]==b"CTQ1":
  M=QModel(w);return tuple(M.roots),(),(),M.maxdepth
 if w[:4]!=b"CTD1":raise ValueError("dictionary magic")
 D,i=vi(w,4)
 if not D or i>=len(w):raise ValueError("dictionary count")
 mode=w[i];i+=1;E=[]
 for _ in range(D):
  if i>=len(w):raise ValueError("entry")
  k=w[i];i+=1;x,i=read_row(w,i,k);E.append(x)
 if tuple(E)!=tuple(sorted(set(E))):raise ValueError("entry order/duplicate")
 R=[];r=0;depth=0
 def row(k):
  nonlocal r,i
  if k==REF:x=r;r+=1;return x
  x,i=read_row(w,i,k);return x
 def node(d):
  nonlocal i,depth
  if i>=len(w):raise ValueError("node")
  f=w[i];i+=1
  if f>127 or (not f&4 and f>>5):raise ValueError("node flags")
  x=row((f>>3)&3);t=row((f>>5)&3)if f&4 else None;depth=max(depth,d)
  return [x,t,[b for b in(0,1)if f>>b&1],[],d,None]
 for _ in range(8):
  Q=[node(0)]
  while Q:
   z=Q[-1]
   if z[2]:
    b=z[2].pop(0);n,i=vi(w,i);m=(n-1+7)//8
    if not n or i+m>len(w):raise ValueError("edge")
    k=int.from_bytes(w[i:i+m],"little");i+=m
    if k>>(n-1):raise ValueError("edge padding")
    x=node(z[4]+n);x[-1]=(b,(k<<1)|b,n);Q.append(x)
   else:
    a,t,_,C,d,e=Q.pop();x=DNode(a,t,tuple(C))
    if any(n!=1 and not v.children and v.term is None for b,k,n,v in C):raise ValueError("leaf edge")
    if Q:Q[-1][3].append((*e,x))
    else:R.append(x)
 seq,m=decode_tail(w[i:],r,D,mode)
 return map_roots(tuple(R),lambda x:seq[x]if type(x)==int else x),tuple(E),m,depth
class DictModel(QModel):
 """Actual shared dictionary references retained, not expanded ROM."""
 def __init__(self,wire):
  self.wire=bytes(wire);R,E,m,d=unpack(self.wire);self.E=E;self.occupancy=m
  self.roots=R or tuple(DNode((1,1))for _ in range(8));self.maxdepth=d;self.index();self.reset()
 def resolve(self,x):return self.E[x]if type(x)==int else x
 def context(self):
  z,t=self.route(self.h,self.n,self.phase);return 2*self.ids[id(z)]+int(t),self.resolve(z.term if t else z.counts)
 def locate(self,h,n,p):
  z,t=self.route(h,n,p);return self.resolve(z.term if t else z.counts)

