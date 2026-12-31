"""Portable variable-length raw-token transducer forest and causal field providers.
Opaque tokens, no Unicode algorithms/properties. Exact finite-map domains.
"""
import gzip,itertools,math,hashlib
from dataclasses import dataclass
from fractions import Fraction as F
def uv(n):
 if n<0:raise ValueError('varint')
 b=bytearray()
 while n>=128:b.append((n&127)|128);n>>=7
 b.append(n);return bytes(b)
def field(x):return uv(len(x))+x
class Reader:
 def __init__(self,w):self.w=w;self.i=0
 def get(self,n):
  x=self.w[self.i:self.i+n]
  if len(x)!=n:raise ValueError('truncated')
  self.i+=n;return x
 def u(self):
  n=0;s=0
  while True:
   x=self.get(1)[0];n|=(x&127)<<s
   if x<128:return n
   s+=7
 def field(self):return self.get(self.u())
def canonical(tokens):return b' '.join(tokens)
def lcp(a,b):
 n=min(len(a),len(b));i=0
 while i<n and a[i]==b[i]:i+=1
 return a[:i]
class Trie:
 # Shared acyclic onward residual-state arena across every map root.
 def __init__(self):self.states=[];self.ids={}
 def compile(self,M):
  root=[{},None]
  for x,y in sorted(M.items()):
   p=root
   for a in x:p=p[0].setdefault(a,[{},None])
   if p[1] is not None:raise ValueError('duplicate')
   p[1]=y
  def rec(p):
   f=p[1];children=[(a,*rec(z)) for a,z in sorted(p[0].items())]
   P=[q[1] for q in children]+([] if f is None else [f])
   b=P[0] if P else b''
   for x in P[1:]:b=lcp(b,x)
   z=(None if f is None else f[len(b):],tuple((a,q[len(b):],j) for a,q,j in children))
   i=self.ids.get(z)
   if i is None:i=len(self.states);self.states.append(z);self.ids[z]=i
   return b,i
  return rec(root)
 def raw(self,roots):
  b=bytearray(uv(len(self.states)))
  for f,C in self.states:
   b.extend(b'\0' if f is None else b'\1'+field(f));b.extend(uv(len(C)))
   for a,out,i in C:b.extend(bytes([a])+field(out)+uv(i))
  b.extend(uv(len(roots)))
  for p,i in roots:b.extend(field(p)+uv(i))
  return bytes(b)
class TreeMap:
 def __init__(self,S,p,r):self.S=S;self.p=p;self.r=r
 def get(self,x):
  q=self.r;out=[self.p]
  for a in x:
   z=self.S[q][1].get(a)
   if z is None:return None
   p,q=z;out.append(p)
  f=self.S[q][0]
  return None if f is None else b''.join(out+[f])
class DictMap:
 def __init__(self,M):self.M=M
 def get(self,x):return self.M.get(x)
def mapforest(M):
 T=Trie();roots=[T.compile(x) for x in M]
 return T.raw(roots),dict(states=len(T.states),roots=len(roots),edges=sum(len(x[1]) for x in T.states))
def mapliteral(M):
 return uv(len(M))+b''.join(uv(len(x))+b''.join(field(a)+field(b) for a,b in sorted(x.items())) for x in M)
def readforest(r):
 S=[]
 for i in range(r.u()):
  f=r.get(1)[0]
  if f>1:raise ValueError('terminal')
  out=r.field() if f else None;C={}
  for j in range(r.u()):
   a=r.get(1)[0];p=r.field();q=r.u()
   if a in C or q>=i:raise ValueError('transition')
   C[a]=(p,q)
  S.append((out,C))
 roots=[]
 for i in range(r.u()):
  p=r.field();q=r.u()
  if q>=len(S):raise ValueError('root')
  roots.append(TreeMap(S,p,q))
 return roots
def readliteral(r):
 M=[]
 for i in range(r.u()):
  C={}
  for j in range(r.u()):
   a=r.field();b=r.field()
   if a in C:raise ValueError('duplicate')
   C[a]=b
  M.append(DictMap(C))
 return M
@dataclass(frozen=True)
class Provider:
 # role target index; source earlier field index; kind raw copy0, token
 # expansion1, full canonical input lookup2, prior tuple lookup3,
 # positional token slice4. map/adapter index -1 means absent.
 role:int;source:int;kind:int;map:int=-1;adapter:int=-1;fallback:int=-1;mode:int=0;gate:int=1
 pre:bytes=b'';sep:bytes=b' ';post:bytes=b'';side:int=0;start:int=0;length:int=0
 def wire(self):
  return bytes([self.role,self.source,self.kind,self.mode,self.gate])+uv(self.map+1)+uv(self.adapter+1)+uv(self.fallback+1)+field(self.pre)+field(self.sep)+field(self.post)+bytes([self.side])+uv(self.start)+uv(self.length)
 @classmethod
 def load(cls,r):
  j,i,k,m,g=r.get(5);a,b,f=r.u()-1,r.u()-1,r.u()-1;p,s,q=r.field(),r.field(),r.field();v=r.get(1)[0];x,n=r.u(),r.u()
  if not 0<i+1<=j<=4 or not 0<g<256 or k>4 or m>2 or v>1 or f>=j:raise ValueError('provider')
  return cls(j,i,k,a,b,f,m,g,p,s,q,v,x,n)
def expand(tokens,M):
 out=[];used=False
 for x in tokens:
  v=M.get(x)
  if v is None:out.append(x)
  else:
   used=True
   if v:out.extend(v.split(b' '))
 return tuple(out),used
def phrase(tokens,M):
 # Longest-match deterministic sparse variable-length rewrite, arbitrary
 # learned phrase bytes; exact full input, no target knowledge.
 out=[];p=0;used=False
 while p<len(tokens):
  q=len(tokens)
  while q>p:
   y=M.get(canonical(tokens[p:q]))
   if y is not None:break
   q-=1
  if q==p:out.append(tokens[p]);p+=1
  else:
   used=True
   if y:out.extend(y.split(b' '))
   p=q
 return tuple(out),used
def predict(p,raw,M):
 if not 0<=p.source<len(raw) or len(raw)!=p.role:return None
 x=raw[p.source];X=tuple(x.split());used=True
 if p.kind==0:y=x
 elif p.kind==1:
  Y,used=expand(X,M[p.map]) if p.map>=0 else (X,False)
  if p.adapter>=0:
   Y,v=phrase(Y,M[p.adapter]);used|=v
  if any(not z or any(c in b' \t\r\n\f\v;' for c in z) for z in Y):return None
  y=p.pre+p.sep.join(Y)+p.post
 elif p.kind in (2,3):
  key=canonical(X) if p.kind==2 else b''.join(field(x) for x in raw)
  y=M[p.map].get(key);used=y is not None
  if y is None:y=x
 elif p.kind==4:
  Z=X[::-1] if p.side else X;Y=Z[p.start:p.start+p.length] if p.length else Z[p.start:]
  y=p.pre+p.sep.join(Y)+p.post
 else:raise ValueError('kind')
 if not used:
  if p.mode==1:return None
  if p.mode==2:
   if p.fallback<0:return None
   y=raw[p.fallback]
 if b';' in y or b'\r' in y or b'\n' in y:return None
 return y
def dedup(maps,providers):
 # Every identical map root used across roles stored once. Remove unused.
 keep=sorted({i for p in providers for i in (p.map,p.adapter) if i>=0})
 new=[];ids={};I={}
 for i in keep:
  v=tuple(sorted(maps[i].items()))
  if v not in ids:ids[v]=len(new);new.append(dict(v))
  I[i]=ids[v]
 from dataclasses import replace
 return new,[replace(p,map=I.get(p.map,-1),adapter=I.get(p.adapter,-1)) for p in providers]
def pack_precompiled(a,c,meta,maps,providers):
 b=uv(len(providers))+b''.join(p.wire() for p in sorted(providers,key=lambda p:p.role))
 raw=[b'UNR1L'+a+b,b'UNR1T'+c+b]
 choices=[x for x in raw]+[b'UZ1'+gzip.compress(x,mtime=0) for x in raw]
 w=min(choices,key=lambda x:(len(x),x))
 return w,dict(encoding=('gzip-' if w.startswith(b'UZ1') else 'raw-')+(gzip.decompress(w[3:])[4:5].decode() if w.startswith(b'UZ1') else w[4:5].decode()),
  wire_bytes=len(w),raw_literal_bytes=len(raw[0]),raw_forest_bytes=len(raw[1]),map_roots=len(maps),map_entries=[len(x) for x in maps],**meta)
def pack(maps,providers):
 if not providers:return b'',dict(encoding='off',wire_bytes=0)
 maps,providers=dedup(maps,providers)
 a=mapliteral(maps);c,meta=mapforest(maps)
 return pack_precompiled(a,c,meta,maps,providers)
class Model:
 def __init__(self,w):
  self.w=w;self.M=[];self.P={};self.decoded_bytes=0
  if not w:return
  if w.startswith(b'UZ1'):w=gzip.decompress(w[3:])
  self.decoded_bytes=len(w);r=Reader(w)
  if r.get(4)!=b'UNR1':raise ValueError('magic')
  c=r.get(1);self.M=readforest(r) if c==b'T' else readliteral(r) if c==b'L' else None
  if self.M is None:raise ValueError('codec')
  for i in range(r.u()):
   p=Provider.load(r)
   if p.role in self.P or any(j>=len(self.M) for j in (p.map,p.adapter)):raise ValueError('role/map')
   if p.kind in (2,3) and p.map<0:raise ValueError('lookup')
   self.P[p.role]=p
  if r.i!=len(w):raise ValueError('trailing')
 def mode(self,closed):
  p=self.P.get(len(closed))
  y=predict(p,closed,self.M) if p is not None else None
  return None if y is None else (y,p.gate)
 # Causal standalone law for reset raw record; first field grammar merely
 # generic nonempty whitespace-separated opaque tokens, not Unicode knowledge.
 def sites(self,x):
  C=[];p=0;out=[]
  for i,y in enumerate(x):
   if y!=59:continue
   C.append(x[p:i]);p=i+1
   if len(C)>4:break
   if not C[0].split() or b'#' in C[0] or b'\r' in C[0] or b'\n' in C[0]:break
   m=self.mode(tuple(C))
   if m is not None:out.append((p,m))
  return out
 def evidence(self,x,base):
  # A deterministic matching native atom stops at exactly the next ';';
  # it cannot strictly cross any later source site. Product local factors.
  z=F(1)
  for p,(y,g) in self.sites(x):
   a=F(g,256);y=y+b';';tail=x[p:];n=min(len(y),len(tail))
   if y[:n]!=tail[:n]:z*=1-a;continue
   q=F(1)
   for i in range(p,p+n):q*=F(base(x[:i],x[i]))
   z*=1-a+a/q
  return z
 def next_law(self,x,base):
  z=self.evidence(x,base);assert z>0
  q=tuple(F(base(x,y))*self.evidence(x+bytes([y]),base)/z for y in range(256))
  assert sum(q)==1
  return q
