"""Typed contextual coordinates for a learned native operation library.
Exact rational reference: arbitrary finite multilinear primitives,
typed reachable values, actual required observable ports. No raw.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import prod
from collections import defaultdict
from numbers import Rational
from positional_group_bits import Span,Meter,Refused,vec,mat,dot,mv,rm,mm,inv,ident,addvec,scalevec

def u(n):
 if type(n)!=int or n<0:raise ValueError('uint')
 b=bytearray()
 while n>=128:b.append((n&127)|128);n>>=7
 b.append(n);return bytes(b)
def blob(b):return u(len(b))+b
def wire_q(x):
 x=F(x);return bytes((x<0,))+u(abs(x.numerator))+u(x.denominator)
def wire_vector(v):
 """Actual dense vs sparse exact rational vector bytes; dimension
 externally known from type, no padding to global maximum."""
 v=vec(v);a=b'\0'+b''.join(map(wire_q,v));R=tuple((i,x)for i,x in enumerate(v)if x)
 b=b'\1'+u(len(R))+b''.join(u(i)+wire_q(x)for i,x in R)
 return min((a,b),key=lambda z:(len(z),z))
def lincomb(columns,z,dim):
 R=[F(0)]*dim
 for v,x in zip(columns,z):
  if x:
   for j,a in enumerate(v):R[j]+=x*a
 return tuple(R)
def units(d):return tuple(tuple(F(i==j)for i in range(d))for j in range(d))

@dataclass(frozen=True)
class Primitive:
 name:object
 inputs:tuple
 output:object
 terms:tuple # (output-coordinate, input coordinate tuple, rational coefficient)
 def __post_init__(self):
  I=tuple(self.inputs);D=defaultdict(F)
  for j,P,c in self.terms:
   P=tuple(P);c=F(c)
   if type(j)!=int or j<0 or len(P)!=len(I)or any(type(k)!=int or k<0 for k in P):raise ValueError('typed multilinear term')
   D[j,P]+=c
  object.__setattr__(self,'inputs',I)
  object.__setattr__(self,'terms',tuple((j,P,c)for(j,P),c in sorted(D.items())if c))
 def evaluate(self,X,dim,M=None):
  X=tuple(X)
  if len(X)!=len(self.inputs):raise ValueError('primitive arity')
  R=[F(0)]*dim
  for j,P,c in self.terms:
   if M is not None:M.charge(len(P)+1)
   v=c
   for x,k in zip(X,P):
    v*=x[k]
    if not v:break
   R[j]+=v
  return tuple(R)
 def contract(self,row,slot,siblings,dim,M=None):
  """Exact linear one-hole pullback; siblings fixed actual vectors
  at all other argument positions (None at hole)."""
  R=[F(0)]*dim
  for j,P,c in self.terms:
   if M is not None:M.charge(len(P)+1)
   v=c*row[j]
   for i,(x,k)in enumerate(zip(siblings,P)):
    if i!=slot:v*=x[k]
    if not v:break
   R[P[slot]]+=v
  return tuple(R)
 def body(self):
  return u(len(self.terms))+b''.join(u(j)+b''.join(map(u,P))+wire_q(c)for j,P,c in self.terms)
 def scalar_proxy(self):return len(self.terms)*(len(self.inputs)+1)

class Library:
 """Finite typed op menu. Every initial atom and observed linear
 port exact. For necessity, free independent typed term contexts;
 feedback deployment requires all actual ports/guards represented.
 """
 def __init__(self,dimensions,atoms,ports,operations):
  self.d=dict(dimensions)
  if any(type(d)!=int or d<0 for d in self.d.values()):raise ValueError('typed dimensions')
  self.B={s:tuple(map(vec,atoms.get(s,())))for s in self.d}
  self.O={s:tuple(map(vec,ports.get(s,())))for s in self.d}
  if any(len(x)!=self.d[s]for s in self.d for x in self.B[s]+self.O[s]):raise ValueError('typed atom/port shape')
  self.F={}
  for f in operations:
   if f.name in self.F or f.output not in self.d or any(s not in self.d for s in f.inputs):raise ValueError('typed op')
   if any(j>=self.d[f.output]or any(k>=self.d[s]for k,s in zip(P,f.inputs))for j,P,c in f.terms):raise ValueError('term coordinate')
   self.F[f.name]=f

def delta_tuples(old,new,first=False):
 """Disjoint first-new-index partition, avoids repeated old Cartesian
 tuples as actual reachable bases grow; zero arity evaluated once."""
 if not new:
  if first:yield ()
  return
 for i,(a,b)in enumerate(zip(old,new)):
  if a==b:continue
  ranges=tuple(range(old[j])if j<i else range(a,b)if j==i else range(new[j])for j in range(len(new)))
  yield from product(*ranges)

@dataclass(frozen=True)
class Coord:
 sort:object
 data:tuple
 def __post_init__(self):object.__setattr__(self,'data',vec(self.data))

class Compiled:
 """Exact contextual quotient; no semantic selection or training.
 R basis vectors and O full rows carry actual free-context witnesses.
 """
 def __init__(self,L,R,O,Ofull,M):
  self.L=L;self.R=R;self.O=O;self.full=Ofull;self.M=M;self.width={s:len(Ofull[s])for s in L.d};self.lift_columns={};self.reduced={}
  # Actual right inverse on reachable span of each quotient.
  for s in L.d:
   r=self.width[s];B=Span(r,M)
   for j,v in enumerate(R[s].v):B.add(self.project_raw(s,v),j)
   if len(B.v)!=r:raise AssertionError('observable row rank')
   C=[]
   for e in units(r):
    coeff=B.coeff(e);C.append(lincomb(tuple(R[s].v[j]for j in B.label),coeff,L.d[s]))
   self.lift_columns[s]=tuple(C)
 def project_raw(self,s,x):return tuple(dot(c,x)for c in self.full[s])
 def project(self,s,x,check=True):
  x=vec(x)
  if len(x)!=self.L.d[s]:raise ValueError('original typed value')
  if check:self.R[s].coeff(x) # actual reachable span required
  return Coord(s,self.project_raw(s,x))
 def lift(self,x):
  if len(x.data)!=self.width[x.sort]:raise ValueError('quotient type')
  return lincomb(self.lift_columns[x.sort],x.data,self.L.d[x.sort])
 def observe(self,s,x,row_index):
  if x.sort!=s:raise ValueError('port sort')
  r=self.L.O[s][row_index];return dot(r,self.lift(x))
 def lift_work(self,name):
  f=self.L.F[name]
  a=sum(sum(bool(x)for x in v)for s in f.inputs for v in self.lift_columns[s])
  b=sum(sum(bool(x)for x in v)for v in self.full[f.output])
  return f.scalar_proxy()+2*(a+b)
 def compile_op(self,name,max_terms=None,max_work=None):
  """Actual quotient tensor f~. Refusal retains exact lift route,
  not truncated terms. Named term cap, rational limb costs external."""
  if name in self.reduced:return self.reduced[name]
  f=self.L.F[name];M=Meter(max_work);out=self.width[f.output];T=[]
  for I in product(*(range(self.width[s])for s in f.inputs)):
   X=tuple(self.lift_columns[s][i]for s,i in zip(f.inputs,I))
   y=self.project_raw(f.output,f.evaluate(X,self.L.d[f.output],M))
   for j,v in enumerate(y):
    M.charge(1)
    if v:
     if max_terms is not None and len(T)>=max_terms:raise Refused('reduced term cap')
     T.append((j,I,v))
  g=Primitive(f.name,f.inputs,f.output,tuple(T));self.reduced[name]=g;return g
 def choose(self,name,reuses,extra_code_bytes,max_compile_work=None,max_terms=None):
  """Conservative named scalar-work selection after declared
  actual reuse count, no rate/probability guesses. Compile only if
  even best possible reduced evaluator can repay conservative named
  prep proxy; actual wire and operation counts determine commit.
  Caller may keep lift on measured backend mismatch."""
  if type(reuses)!=int or reuses<0 or type(extra_code_bytes)!=int or extra_code_bytes<0:raise ValueError('actual resource/reuse budget')
  f=self.L.F[name];old=self.lift_work(name);K=prod(self.width[s]for s in f.inputs)
  # This is a sufficient conservative *admission policy*, not
  # exclusion of valuable reduced code under different actual cost.
  prep=K*(f.scalar_proxy()+self.width[f.output]*self.L.d[f.output]+self.width[f.output])
  if reuses*old<=prep or max_compile_work is not None and prep>max_compile_work:return dict(route='lift',reason='named preflight not repaid')
  try:g=self.compile_op(name,max_terms,max_compile_work)
  except Refused:return dict(route='lift',reason='reduced compile unresolved')
  size=len(g.body());new=g.scalar_proxy()
  if size<=extra_code_bytes and prep+reuses*new<reuses*old:return dict(route='reduced',extra_bytes=size,named_prep=prep,named_run=new)
  # Do not force auxiliary retained code on lift selection. Prior
  # admitted cached op can be kept by caller's own budget.
  self.reduced.pop(name,None)
  return dict(route='lift',reason='actual reduced wire/work not dominant',candidate_bytes=size)
 def operate(self,name,args,route='auto'):
  f=self.L.F[name];args=tuple(args)
  if tuple(x.sort for x in args)!=f.inputs or any(len(x.data)!=self.width[x.sort]for x in args):raise ValueError('actual typed operands')
  g=self.reduced.get(name)
  if route=='reduced'and g is None:raise ValueError('compiled tensor absent')
  if g is not None and(route=='reduced'or route=='auto'and g.scalar_proxy()<=self.lift_work(name)):
   return Coord(f.output,g.evaluate(tuple(x.data for x in args),self.width[f.output]))
  if route not in('auto','lift'):raise ValueError('execution route')
  y=f.evaluate(tuple(self.lift(x)for x in args),self.L.d[f.output])
  return Coord(f.output,self.project_raw(f.output,y))
 def state_wire(self,x):
  if len(x.data)!=self.width[x.sort]:raise ValueError('state width')
  return wire_vector(x.data)

def contextual_compile(L,max_work=None):
 """Least reachable span and backward contextual row closure.
 Each actual basis column/row is a free typed term/context witness.
 Named cap refusal, no false certificate."""
 M=Meter(max_work);R={s:Span(d,M)for s,d in L.d.items()}
 for s,A in L.B.items():
  for i,x in enumerate(A):R[s].add(x,('atom',i))
 seen={};changed=True
 while changed:
  changed=False
  for name,f in L.F.items():
   new=tuple(len(R[s].v)for s in f.inputs);first=name not in seen;old=seen.get(name,(0,)*len(new))
   for I in delta_tuples(old,new,first):
    M.charge(1);X=tuple(R[s].v[j]for s,j in zip(f.inputs,I))
    y=f.evaluate(X,L.d[f.output],M)
    if R[f.output].add(y,('term',name,I)):changed=True
   seen[name]=new
 O={s:Span(len(R[s].v),M)for s in L.d};full={s:[]for s in L.d}
 def add(s,row,label):
  v=tuple(dot(row,x)for x in R[s].v);M.charge(L.d[s]*len(v))
  if O[s].add(v,label):full[s].append(tuple(row));return True
  return False
 for s,P in L.O.items():
  for i,row in enumerate(P):add(s,row,('port',i))
 seen={name:0 for name in L.F};changed=True
 while changed:
  changed=False
  for name,f in L.F.items():
   stop=len(full[f.output]);start=seen[name]
   for j in range(start,stop):
    row=full[f.output][j]
    for i,s in enumerate(f.inputs):
     domains=tuple(range(1)if k==i else range(len(R[t].v))for k,t in enumerate(f.inputs))
     for J in product(*domains):
      M.charge(1)
      X=tuple(None if k==i else R[t].v[b]for k,(t,b)in enumerate(zip(f.inputs,J)))
      q=f.contract(row,i,X,L.d[s],M)
      if add(s,q,('context',name,j,i,J)):changed=True
   seen[name]=stop
 return Compiled(L,R,O,{s:tuple(q)for s,q in full.items()},M)

class Reader:
 def __init__(self,z):self.z=bytes(z);self.i=0
 def raw(self,n):
  if n<0 or self.i+n>len(self.z):raise ValueError('truncated')
  a=self.z[self.i:self.i+n];self.i+=n;return a
 def uint(self):
  j=self.i;v=0;k=0
  while True:
   a=self.raw(1)[0];v|=(a&127)<<k;k+=7
   if a<128:break
  if self.z[j:self.i]!=u(v):raise ValueError('canonical uint')
  return v
 def blob(self):return self.raw(self.uint())
 def q(self):
  s=self.raw(1)[0];n=self.uint();d=self.uint()
  if s not in(0,1)or not d:raise ValueError('rational wire')
  x=F(-n if s else n,d)
  if wire_q(x)!=bytes((s,))+u(n)+u(d):raise ValueError('canonical rational')
  return x

def read_vector(z,dim):
 R=Reader(z);tag=R.raw(1)[0]
 if tag==0:v=tuple(R.q()for _ in range(dim))
 elif tag==1:
  a=[F(0)]*dim;old=-1
  for _ in range(R.uint()):
   j=R.uint();x=R.q()
   if not old<j<dim or not x:raise ValueError('sparse vector')
   a[j]=x;old=j
  v=tuple(a)
 else:raise ValueError('vector codec')
 if R.i!=len(R.z)or wire_vector(v)!=z:raise ValueError('canonical vector')
 return v

@dataclass(frozen=True)
class RuntimeSort:
 original:int
 width:int
 projection:tuple
 lifts:object
 atoms:tuple
 ports:tuple

class Executable:
 """Portable numerical component, indices are actual controller
 library order. Does not claim full raw language CP; surrounding
 controller/parser/memory/pending code still charged. Input
 project_raw assumes compiler-proven reachable type; atoms and
 pure operations are closed by construction."""
 def __init__(self,sorts,ops,routes):
  self.types=tuple(sorts);self.ops=tuple(ops);self.routes=tuple(routes)
  if len(self.ops)!=len(self.routes):raise ValueError('routes')
  for s in self.types:
   if min(s.original,s.width)<0 or s.width>s.original or len(s.projection)!=s.width or any(len(x)!=s.original for x in s.projection)or any(len(x)!=s.width for x in s.atoms+s.ports):raise ValueError('runtime sort')
   if s.lifts is not None:
    if len(s.lifts)!=s.width or any(len(x)!=s.original for x in s.lifts):raise ValueError('lift shape')
    if tuple(tuple(dot(r,c)for c in s.lifts)for r in s.projection)!=ident(s.width):raise ValueError('right inverse')
  for i,(f,k)in enumerate(zip(self.ops,self.routes)):
   if k not in(0,1)or f.name!=i or any(type(s)!=int or not 0<=s<len(self.types)for s in f.inputs+(f.output,)):raise ValueError('actual typed executable op')
   dims=tuple(self.types[s].width if k else self.types[s].original for s in f.inputs);out=self.types[f.output].width if k else self.types[f.output].original
   if not k and any(self.types[s].lifts is None for s in f.inputs):raise ValueError('missing lift block')
   if any(j>=out or any(a>=d for a,d in zip(P,dims))for j,P,c in f.terms):raise ValueError('runtime coordinate')
 def atom(self,s,i):return Coord(s,self.types[s].atoms[i])
 def project_raw(self,s,x):
  T=self.types[s];x=vec(x)
  if len(x)!=T.original:raise ValueError('typed input width')
  return Coord(s,tuple(dot(r,x)for r in T.projection))
 def port(self,x,j):
  T=self.types[x.sort]
  if len(x.data)!=T.width:raise ValueError('typed port width')
  return dot(T.ports[j],x.data)
 def operate(self,i,args):
  f=self.ops[i];args=tuple(args);k=self.routes[i]
  if tuple(x.sort for x in args)!=f.inputs or any(len(x.data)!=self.types[x.sort].width for x in args):raise ValueError('typed operands')
  if k:return Coord(f.output,f.evaluate(tuple(x.data for x in args),self.types[f.output].width))
  X=tuple(lincomb(self.types[x.sort].lifts,x.data,self.types[x.sort].original)for x in args)
  return self.project_raw(f.output,f.evaluate(X,self.types[f.output].original))
 def wire(self):
  A=b'TNC1'+u(len(self.types))
  def V(X):return b''.join(blob(wire_vector(x))for x in X)
  for s in self.types:
   A+=u(s.original)+u(s.width)+V(s.projection)+bytes((s.lifts is not None,))
   if s.lifts is not None:A+=V(s.lifts)
   A+=u(len(s.atoms))+V(s.atoms)+u(len(s.ports))+V(s.ports)
  A+=u(len(self.ops))
  for f,k in zip(self.ops,self.routes):
   A+=u(len(f.inputs))+b''.join(map(u,f.inputs))+u(f.output)+bytes((k,))+f.body()
  return A
 @classmethod
 def read(cls,z):
  R=Reader(z)
  if R.raw(4)!=b'TNC1':raise ValueError('typed numerical bank tag')
  A=[]
  def V(n,d):return tuple(read_vector(R.blob(),d)for _ in range(n))
  for _ in range(R.uint()):
   d=R.uint();w=R.uint();P=V(w,d);k=R.raw(1)[0]
   if k not in(0,1):raise ValueError('lift flag')
   L=V(w,d)if k else None;B=V(R.uint(),w);C=V(R.uint(),w)
   A.append(RuntimeSort(d,w,P,L,B,C))
  F0=[];K=[]
  for i in range(R.uint()):
   I=tuple(R.uint()for _ in range(R.uint()));o=R.uint();k=R.raw(1)[0];T=[]
   for _ in range(R.uint()):
    j=R.uint();P=tuple(R.uint()for _ in I);c=R.q();T.append((j,P,c))
   F0.append(Primitive(i,I,o,tuple(T)));K.append(k)
  X=cls(A,F0,K)
  if R.i!=len(R.z)or X.wire()!=z:raise ValueError('canonical typed numerical bank')
  return X
def export(C,routes=None):
 """Exact actual whole numerical bank price, shared lift blocks
 only when a selected operation requires them. labels' order is
 part of caller controller ABI, not text guesses."""
 S=tuple(C.L.d);I={s:i for i,s in enumerate(S)};F=tuple(C.L.F);R={}if routes is None else routes;K=[]
 for n in F:
  k=R.get(n,'reduced'if n in C.reduced else'lift')
  if k not in('lift','reduced')or k=='reduced'and n not in C.reduced:raise ValueError('selected op route')
  K.append(int(k=='reduced'))
 need={s for n,k in zip(F,K)if not k for s in C.L.F[n].inputs};A=[]
 for s in S:
  P=C.full[s];L=C.lift_columns[s];B=tuple(C.project_raw(s,x)for x in C.L.B[s]);O=tuple(tuple(dot(r,x)for x in L)for r in C.L.O[s])
  A.append(RuntimeSort(C.L.d[s],C.width[s],P,L if s in need else None,B,O))
 G=[]
 for i,(n,k)in enumerate(zip(F,K)):
  f=C.reduced[n]if k else C.L.F[n]
  G.append(Primitive(i,tuple(I[s]for s in f.inputs),I[f.output],f.terms))
 return Executable(A,G,K),S,F

def address(k):
 k=tuple(k)
 if any(type(x)!=bytes for x in k):raise ValueError('actual opaque key bytes')
 return k
def keywire(k):return u(len(k))+b''.join(map(blob,k))
def valwire(x):
 if type(x.sort)!=int or x.sort<0:raise ValueError('portable type ID')
 return u(x.sort)+blob(wire_vector(x.data))

class Store:
 """Immutable value semantics, exact key equality. Writes replace
 one key (not mutate aliases). Intern equal coordinates with
 actual reference counts; read/absent unaffected. True mutable
 alias identities require a distinct explicit effect model."""
 def __init__(self):self.D={};self.pool={};self.refs={}
 def get(self,k):return self.D.get(address(k))
 def delete(self,k):
  k=address(k);v=self.D.pop(k,None)
  if v is not None:
   n=self.refs[v]-1
   if n:self.refs[v]=n
   else:del self.refs[v];del self.pool[v]
 def put(self,k,x):
  k=address(k)
  if not isinstance(x,Coord):raise ValueError('typed immutable value')
  if self.D.get(k)==x:return
  self.delete(k);v=self.pool.setdefault(x,x);self.refs[v]=self.refs.get(v,0)+1;self.D[k]=v
 def wire(self):
  A=tuple(sorted(self.D.items()));D=tuple(sorted({valwire(v)for k,v in A}));I={v:i for i,v in enumerate(D)}
  a=b'TMS1\0'+u(len(A))+b''.join(keywire(k)+valwire(v)for k,v in A)
  b=b'TMS1\1'+u(len(D))+b''.join(D)+u(len(A))+b''.join(keywire(k)+u(I[valwire(v)])for k,v in A)
  return min((a,b),key=lambda z:(len(z),z))
 @classmethod
 def read(cls,z,widths):
  R=Reader(z)
  if R.raw(4)!=b'TMS1':raise ValueError('store tag')
  k=R.raw(1)[0]
  if k not in(0,1):raise ValueError('store mode')
  def V():
   s=R.uint()
   if s>=len(widths):raise ValueError('type ID')
   return Coord(s,read_vector(R.blob(),widths[s]))
  A=tuple(V()for _ in range(R.uint()))if k else ();X=cls()
  for _ in range(R.uint()):
   a=tuple(R.blob()for _ in range(R.uint()));v=A[R.uint()]if k else V()
   if a in X.D:raise ValueError('duplicate key')
   X.put(a,v)
  if R.i!=len(R.z)or X.wire()!=z:raise ValueError('canonical store')
  return X

class LazyFrame:
 """Same fixed quotient sort, uniformly applied invertible action.
 Store frame-normalized immutable values; all actual age reads
 exact, one global matrix update not per-live-key. Count frame
 and inverse storage plus actual per-read/write products."""
 def __init__(self,sort,actions,dimension):
  self.sort=sort;self.d=dimension;self.A=tuple(map(mat,actions))
  if any(len(a)!=dimension or any(len(r)!=dimension for r in a)for a in self.A):raise ValueError('actual frame dimensions')
  self.B=tuple(inv(a)for a in self.A);self.G=ident(dimension);self.H=self.G;self.S=Store();self.anchors={};self.advances=0
 def advance(self,s):
  self.G=mm(self.A[s],self.G);self.H=mm(self.H,self.B[s]);self.advances+=1
 def put(self,k,x):
  if x.sort!=self.sort or len(x.data)!=self.d:raise ValueError('frame value sort')
  self.S.put(k,Coord(self.sort,mv(self.H,x.data)))
 def delete(self,k):self.S.delete(k)
 def get(self,k):
  x=self.S.get(k)
  return None if x is None else Coord(self.sort,mv(self.G,x.data))
 def row(self,k,r):
  x=self.S.get(k)
  if x is None:return None
  a=tuple(dot(r,c)for c in zip(*self.G));return dot(a,x.data)
 def set_anchor(self,i,x):
  """Global positional/control value sharing same frame action.
  Anchor namespace distinct from actual raw key namespace."""
  if type(i)!=int or i<0 or x.sort!=self.sort or len(x.data)!=self.d:raise ValueError('typed anchor')
  self.anchors[i]=Coord(self.sort,mv(self.H,x.data))
 def get_anchor(self,i):
  x=self.anchors[i];return Coord(self.sort,mv(self.G,x.data))
 def semantic_snapshot(self):
  """Current observed map+anchor state, independent of storage
  gauge. Actual materialization work paid"""
  return tuple((k,self.get(k))for k in sorted(self.S.D)),tuple((i,self.get_anchor(i))for i in sorted(self.anchors))
 def rebase(self):
  """Exact common-frame gauge reset. Only valid when semantic
  consumers observe extensional values/anchors, not representation
  matrix G itself. O(live records+anchors) value transfers."""
  A,B=self.semantic_snapshot();S=Store()
  for k,x in A:S.put(k,x)
  self.S=S;self.anchors=dict(B);self.G=ident(self.d);self.H=self.G
 def frame_bytes(self):
  # Actual two-matrix and anchor code fields; store wire/type
  # header separately. No unpriced implicit inverse.
  a=sum(len(blob(wire_vector(r)))for A in(self.G,self.H)for r in A)
  return a+len(u(len(self.anchors)))+sum(len(u(i))+len(blob(wire_vector(x.data)))for i,x in self.anchors.items())

def pullback_coeff(stored_rows,reachable_columns,demand,transport):
 """Exact no-eager-read linear criterion for one saved basis
 at insertion and a later demanded row. Return coefficients
 on saved coordinates iff demand*transport factors on actual
 reachable span. No future-lookahead prediction: caller supplies
 actual legal map/demand or certifies whole future menu."""
 B=tuple(map(vec,reachable_columns));P=tuple(map(vec,stored_rows))
 d=len(B[0])if B else(len(P[0])if P else len(transport[0])if transport else 0)
 A=mat(transport);q=rm(vec(demand),A)
 if len(q)!=d or any(len(x)!=d for x in B+P):raise ValueError('pullback shapes')
 S=Span(len(B))
 for i,p in enumerate(P):S.add(tuple(dot(p,b)for b in B),i)
 v=tuple(dot(q,b)for b in B);r,c=S.reduce(v)
 if any(r):return None
 C=[F(0)]*len(P)
 for i,x in zip(S.label,c):C[i]=x
 return tuple(C)
def intertwiner(A,B,embedding,readback):
 """Exact proposed shared group-action carrier verification.
 Original role action A_s, common action B_s, injective E and
 left inverse L. No existence optimizer or free direct-sum gain."""
 A=tuple(map(mat,A));B=tuple(map(mat,B));E=mat(embedding);L=mat(readback)
 return len(A)==len(B) and mm(L,E)==ident(len(L)) and all(mm(E,a)==mm(b,E)for a,b in zip(A,B))

