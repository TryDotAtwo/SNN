"""NCP1: portable compositional causal raw-law graph.
The trusted registry is part of the decoder ABI, not supplied Python.
No raw data, training or architecture-specific dependency required by core.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from numbers import Rational
from collections import deque,defaultdict
from math import gcd
from functools import reduce
from itertools import product
# Same canonical integer/rational primitive codec as TNC1, independent
# so no numerical/position/hidden observer dependency is mandatory.
def u(n):
 if type(n)is not int or n<0:raise ValueError('uint')
 b=bytearray()
 while n>=128:b.append((n&127)|128);n>>=7
 b.append(n);return bytes(b)
def blob(b):return u(len(b))+b
def wire_q(x):
 x=F(x);return bytes((x<0,))+u(abs(x.numerator))+u(x.denominator)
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

LAW='law257';POSLAW='positive_byte_law257';NAT='nat';Q='rational';BYTES='bytes';BOOL='bool'
A=tuple(range(256));STOP=256
class Refused(RuntimeError):pass

def index(i,n):
 if type(i)is not int or not 0<=i<n:raise ValueError('index')
 return i
def q(x):
 if isinstance(x,bool) or not isinstance(x,Rational):raise ValueError('exact rational, not float')
 return F(x)
def law(x):
 x=tuple(map(q,x))
 if len(x)!=257 or min(x)<0 or sum(x)!=1:raise ValueError('proper byte/STOP law')
 return x
class Law:
 """Target-only proper-law view. Trusted primitive constructions
 prove normalization; arbitrary external dense sequences are validated.
 .full() is an optional faster materialization of the same exact law."""
 def __init__(self,target,full=None,positive=False):
  self._target=target;self._full=full;self.positive=bool(positive);self._memo={};self._dense=None
 def prob(self,i):
  index(i,257)
  if self._dense is not None:return self._dense[i]
  if i not in self._memo:
   p=q(self._target(i))
   if not 0<=p<=1 or self.positive and i!=STOP and not p:raise ValueError('actual target probability')
   self._memo[i]=p
  return self._memo[i]
 def dense(self):
  if self._dense is not None:return self._dense
  P=law(self._full()if self._full is not None else tuple(self.prob(i)for i in range(257)))
  if self.positive and min(P[:256])<=0 or any(P[i]!=v for i,v in self._memo.items()):raise ValueError('proper target/full interface')
  self._dense=P;self._memo.clear();return P
 @classmethod
 def checked(cls,x):
  P=law(x);return cls(P.__getitem__,lambda:P,min(P[:256])>0)
def accepts(a,b):return a==b or a==LAW and b==POSLAW
def vecints(x):
 x=tuple(x)
 if any(type(i)is not int or i<0 for i in x):raise ValueError('uint vector')
 return x
def readints(R):return tuple(R.uint()for _ in range(R.uint()))
def writeints(x):return u(len(x))+b''.join(map(u,x))
def finish(R,w):
 if R.i!=len(R.z)or R.z!=w:raise ValueError('noncanonical payload')
def weights(x):
 x=vecints(x)
 if not x or sum(x)<=0:raise ValueError('positive total tickets')
 d=reduce(gcd,x)
 return tuple(i//d for i in x)

def typed(tag,x,validators=None):
 if tag in(LAW,POSLAW):
  L=x if isinstance(x,Law)else Law.checked(x)
  if tag==POSLAW and not L.positive:raise ValueError('positive byte law required')
  return L
 if tag==NAT and type(x)is int and x>=0:return x
 if tag==Q:return q(x)
 if tag==BYTES and type(x)is bytes:return x
 if tag==BOOL and type(x)is bool:return x
 if validators and tag in validators:return validators[tag](x)
 raise ValueError('port value/schema')

@dataclass(frozen=True)
class Definition:
 kind:int
 payloads:tuple
 def __post_init__(self):
  if type(self.kind)is not int or self.kind<0:raise ValueError('kind')
  p=tuple(self.payloads)
  if any(type(x)is not bytes for x in p):raise ValueError('immutable payload')
  object.__setattr__(self,'payloads',p)
@dataclass(frozen=True)
class Node:
 definition:int
 old:tuple=()  # (node,early port), arbitrary causal old-state feedback
 ready:tuple=() # (node,prepared port), preceding node only
 def __post_init__(self):
  for k in ('old','ready'):
   x=tuple(map(vecints,getattr(self,k)))
   if any(len(a)!=2 for a in x):raise ValueError('port reference')
   object.__setattr__(self,k,x)
def refs_wire(R):return u(len(R))+b''.join(u(i)+u(j)for i,j in R)
def refs_read(R):return tuple((R.uint(),R.uint())for _ in range(R.uint()))

class Program:
 """Definitions are tied parameter IDs. Equal literal payload bytes
 can share storage without identifying different definitions. Nodes
 are state instance IDs. Repeated reference means same state/port.
 Unreferenced definitions disallowed: charge actual selected code."""
 def __init__(self,defs,nodes,root,abi=b''):
  self.defs=tuple(defs);self.nodes=tuple(nodes);self.root=tuple(root);self.abi=abi
  if type(abi)is not bytes:raise ValueError('versioned extension ABI identity')
  if not self.nodes or len(self.root)!=2:raise ValueError('root port')
  index(self.root[0],len(self.nodes))
  used=set()
  for k,N in enumerate(self.nodes):
   used.add(index(N.definition,len(self.defs)))
   for i,j in N.old:index(i,len(self.nodes))
   for i,j in N.ready:index(i,k)
  if used!=set(range(len(self.defs))):raise ValueError('unused definition')
 def replace(self,i,D):
  A=list(self.defs);A[index(i,len(A))]=D;return Program(A,self.nodes,self.root,self.abi)
 def _wire(self,shared):
  A=self.defs;V=tuple(sorted({x for D in A for x in D.payloads}));I={x:i for i,x in enumerate(V)}
  z=b'NCP1'+bytes((shared,))+blob(self.abi)
  if shared:z+=u(len(V))+b''.join(map(blob,V))
  z+=u(len(A))
  for D in A:
   z+=u(D.kind)+u(len(D.payloads))
   z+=b''.join(u(I[x])if shared else blob(x)for x in D.payloads)
  z+=u(len(self.nodes))
  for N in self.nodes:z+=u(N.definition)+refs_wire(N.old)+refs_wire(N.ready)
  return z+u(self.root[0])+u(self.root[1])
 def wire(self):
  return min((self._wire(0),self._wire(1)),key=lambda x:(len(x),x))
 @classmethod
 def read(cls,w):
  R=Reader(w)
  if R.raw(4)!=b'NCP1':raise ValueError('native CP')
  k=R.raw(1)[0]
  if k not in (0,1):raise ValueError('payload codec')
  abi=R.blob();V=tuple(R.blob()for _ in range(R.uint()))if k else ()
  D=[]
  for _ in range(R.uint()):
   kind=R.uint();p=tuple(V[index(R.uint(),len(V))]if k else R.blob()for _ in range(R.uint()));D.append(Definition(kind,p))
  N=tuple(Node(R.uint(),refs_read(R),refs_read(R))for _ in range(R.uint()))
  P=cls(D,N,(R.uint(),R.uint()),abi);finish(R,P.wire());return P
 def compile(self,registry=None,layouts=None,validators=None,abi=None):
  B=builtin_registry()
  if registry is None:
   if self.abi or validators or abi is not None:raise ValueError('matching extension ABI required')
  else:
   if not self.abi or abi!=self.abi or B.keys()&registry.keys():raise ValueError('versioned extension registry, no builtin reinterpretation')
   B.update(registry)
  return Compiled(self,B,layouts or {},validators or {})
 def prune(self,external_nodes=()):
  """Pure effect-free standalone dead-node removal. Explicitly retain
  nodes whose ports are external clients. Returns old->new live map."""
  live=set(external_nodes)|{self.root[0]};todo=list(live)
  for i in todo:index(i,len(self.nodes))
  while todo:
   i=todo.pop();N=self.nodes[i]
   for j,k in N.old+N.ready:
    if j not in live:live.add(j);todo.append(j)
  I={i:j for j,i in enumerate(sorted(live))};D=sorted({self.nodes[i].definition for i in live});J={i:j for j,i in enumerate(D)}
  N=tuple(Node(J[self.nodes[i].definition],tuple((I[j],k)for j,k in self.nodes[i].old),tuple((I[j],k)for j,k in self.nodes[i].ready))for i in sorted(live))
  return Program(tuple(self.defs[i]for i in D),N,(I[self.root[0]],self.root[1]),self.abi),I
 def merge_synchronized(self):
  """Structural synchronized quotient of instances of same *tied*
  definition. Does NOT equate different parameter IDs or random
  hidden identities. All nodes are deterministic posterior observers."""
  P=tuple(N.definition for N in self.nodes)
  while True:
   D={};V=[]
   for i,N in enumerate(self.nodes):
    r=(N.definition,P[i],tuple((P[j],k)for j,k in N.old),tuple((P[j],k)for j,k in N.ready))
    V.append(D.setdefault(r,len(D)))
   V=tuple(V)
   # Refinement includes previous class; no splits implies stable.
   if len(set(V))==len(set(P)):P=V;break
   P=V
  I={}
  for i,k in enumerate(P):I.setdefault(k,i)
  A=tuple(self.nodes[I[k]]for k in range(len(I)))
  B=tuple(Node(N.definition,tuple((P[j],k)for j,k in N.old),tuple((P[j],k)for j,k in N.ready))for N in A)
  return Program(self.defs,B,(P[self.root[0]],self.root[1]),self.abi),P

class Unit:
 """Trusted decoder-produced immutable semantic parameters.
 States and ports are immutable by contract; methods pure (caches
 semantically irrelevant). Fixed early/ready schemas. An exact
 root reader chooses no hidden outcome: a stochastic component
 stores its posterior or other exact sufficient observer as state.
 All updates must be total for globally admitted observed bytes,
 including histories impossible under a local inactive law."""
 old_in=();ready_in=();early_out=();ready_out=()
 def init(self):return ()
 def early(self,s):return ()
 def prepare(self,s,old,ready):return ()
 def advance(self,s,c,old,ready,out):return s

class Compiled:
 def __init__(self,P,registry,layouts,validators):
  self.P=P;self.registry=registry;self.validators=validators
  if any(type(i)is not int or not 0<=i<len(P.defs)for i in layouts):raise ValueError('layout ID')
  self.units=tuple(registry[D.kind](D.payloads,layouts.get(i,'default'))for i,D in enumerate(P.defs))
  self.U=tuple(self.units[N.definition]for N in P.nodes)
  for N,B in zip(P.nodes,self.U):
   oi=tuple(self.U[i].early_out[index(j,len(self.U[i].early_out))]for i,j in N.old)
   ri=tuple(self.U[i].ready_out[index(j,len(self.U[i].ready_out))]for i,j in N.ready)
   if len(oi)!=len(B.old_in)or len(ri)!=len(B.ready_in)or any(not accepts(a,b)for a,b in zip(B.old_in,oi))or any(not accepts(a,b)for a,b in zip(B.ready_in,ri)):raise ValueError('typed wiring')
  r,j=P.root
  if not accepts(LAW,self.U[r].ready_out[index(j,len(self.U[r].ready_out))]):raise ValueError('root is law')
 def init(self):return tuple(B.init()for B in self.U)
 def _ports(self,t,v):
  v=tuple(v)
  if len(t)!=len(v):raise ValueError('actual port arity')
  return tuple(typed(a,b,self.validators)for a,b in zip(t,v))
 def prepare(self,S):
  if len(S)!=len(self.U):raise ValueError('state arity')
  E=tuple(self._ports(B.early_out,B.early(s))for B,s in zip(self.U,S));P=[];I=[]
  for N,B,s in zip(self.P.nodes,self.U,S):
   o=tuple(E[i][j]for i,j in N.old);r=tuple(P[i][j]for i,j in N.ready)
   v=self._ports(B.ready_out,B.prepare(s,o,r));I.append((o,r));P.append(v)
  i,j=self.P.root
  return P[i][j],tuple(I),tuple(P),E
 def law(self,S):return self.prepare(S)[0].dense()
 def step(self,S,c):return self._step_prepared(S,c,self.prepare(S))
 def _step_prepared(self,S,c,prepared):
  # Internal prepared packet belongs to exact same state. On refusal
  # no semantic state committed. STOP is terminal, not a byte/update.
  index(c,257);L,I,P,E=prepared;p=L.prob(c)
  if not p:raise ValueError('globally impossible observation')
  if c==STOP:return None,p
  T=tuple(B.advance(s,c,*i,v)for B,s,i,v in zip(self.U,S,I,P))
  return T,p
 def reader(self):return Online(self)
class Online:
 def __init__(self,C):self.C=C;self.reset()
 def reset(self):self.state=self.C.init();self._pending=None
 def _prepared(self):
  if self.state is None:raise ValueError('stopped')
  if self._pending is None:self._pending=(self.state,self.C.prepare(self.state))
  if self._pending[0] is not self.state:raise ValueError('state changed outside reader; reset or migrate')
  return self._pending[1]
 def law(self):return self._prepared()[0].dense()
 def greedy(self):
  P=self.law();return min(range(257),key=lambda c:(-P[c],c))
 def observe(self,c):
  if self.state is None:raise ValueError('stopped')
  S,p=self.C._step_prepared(self.state,c,self._prepared());self.state=S;self._pending=None;return p

# Minimal portable primitives. An arbitrary joint filter can be one
# additional registered Unit; the graph never asserts latent independence.
IID=0;MIX=1;BAYES=2;FNG=3;PST=4;PST_FACTOR=5;TNC_REG=6;SQUARE=7;SUFFIX=8;MEMO_Q=9;TOKEN=10;SPX=11

class Iid(Unit):
 ready_out=(LAW,NAT)
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('IID payload/layout')
  R=Reader(p[0]);w=weights(readints(R));finish(R,writeints(w))
  if len(w)!=257:raise ValueError('IID tickets')
  self.L=Law.checked(tuple(F(x,sum(w))for x in w));self.ready_out=(POSLAW if self.L.positive else LAW,NAT)
 def prepare(self,s,o,r):return self.L,0
def iid(w):return Definition(IID,(writeints(weights(w)),))

class Mix(Unit):
 ready_out=(LAW,)
 def __init__(self,p,l,bayes=False):
  if len(p)!=1 or l!='default':raise ValueError('mix')
  R=Reader(p[0]);w=weights(readints(R));finish(R,writeints(w))
  self.P=tuple(F(x,sum(w))for x in w);self.ready_in=(LAW,)*len(w);self.bayes=bayes
 def init(self):return self.P if self.bayes else ()
 def _a(self,s):return s if self.bayes else self.P
 def prepare(self,s,o,r):
  a=self._a(s)
  if not a:return(Law(lambda i:F(i==STOP)),)
  return(Law(lambda i:sum(x*L.prob(i)for x,L in zip(a,r)if x)),)
 def advance(self,s,c,o,r,v):
  if not self.bayes:return s
  z=v[0].prob(c)
  return tuple(a*L.prob(c)/z if a else F(0)for a,L in zip(s,r))if z else()
def mix(w,persistent=False):return Definition(BAYES if persistent else MIX,(writeints(weights(w)),))

class Fng(Unit):
 ready_out=(POSLAW,NAT)
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('FNG')
  from frozen_context_native import ExactFrozen
  self.B=ExactFrozen(p[0])
 def init(self):return b''
 def prepare(self,s,o,r):
  k=self.B.leaf(s)
  return Law(lambda i:F(0)if i==STOP else self.B.probability(k,i),lambda:tuple(self.B.weights(k))+(F(0),),True),k
 def advance(self,s,c,o,r,v):
  D=self.B.D;return(s+bytes((c,)))[-D:]if D else b''

def pst_strip(M):
 from predictive_state_operations import Model
 return Model(b'',M.rows,M.ops,M.default,M.dispatch,M.mode)
def partition_wire(P):return writeints(P)
def pst_config(M):
 return b'PCF1'+bytes((M.mode,))+u(M.K)+b''.join(r.wire()for r in M.rows)+u(M.default)+u(len(M.dispatch))+b''.join(blob(g)+u(i)for g,i in sorted(M.dispatch.items()))
def pst_unconfig(w,F0):
 from predictive_state_operations import Model,Row
 # PST Row.read expects .uint/.raw, both available in Reader.
 R=Reader(w)
 if R.raw(4)!=b'PCF1':raise ValueError('PST config')
 mode=R.raw(1)[0];K=R.uint();rows=tuple(Row.read(R)for _ in range(K));d=R.uint();A=tuple((R.blob(),R.uint())for _ in range(R.uint()))
 if F0.G.sizes!=(K,)or any((e.src,e.dst)!=(0,0)for e in F0.G.edges):raise ValueError('PST phase bank types')
 M=Model(b'',rows,tuple(e.mapping for e in F0.G.edges),d,A,mode)
 if len(A)!=len(M.dispatch):raise ValueError('duplicate dispatch')
 finish(R,pst_config(M));return M

class Pst(Unit):
 ready_in=(LAW,NAT);ready_out=(LAW,)
 def __init__(self,p,l,factored=False):
  from predictive_state_operations import Model
  from reversible_phase_factor import Graph,Edge,Factor
  self.F=None
  if factored:
   if len(p)!=2:raise ValueError('factor payload')
   self.F=Factor.read(p[1]);self.M=pst_unconfig(p[0],self.F)
  else:
   if len(p)not in(1,2):raise ValueError('PST payload')
   self.M=Model.read(p[0])
   if self.M.base or self.M.wire()!=p[0]:raise ValueError('strip actual base dependency')
   if len(p)==2:
    R=Reader(p[1]);P=readints(R);finish(R,partition_wire(P))
    self.F=Factor(Graph((self.M.K,),tuple(Edge(0,0,f)for f in self.M.ops)),(P,))
  self.early_out=(NAT,NAT)if self.F is not None else(NAT,)
  if l=='default':l='factor'if factored else'direct'
  if l not in('direct','factor')or l=='factor'and self.F is None:raise ValueError('PST layout')
  self.layout=l
 def init(self):return self.F.encode(0,0)if self.layout=='factor'else 0
 def original(self,s):return self.F.original(s)[1]if self.layout=='factor'else s
 def early(self,s):
  x=self.original(s)
  return(x,self.F.P[0][x])if self.F is not None else(x,)
 def prepare(self,s,o,r):
  B,k=r;row=self.M.rows[self.original(s)];D=dict(row.extra);z=row.total
  return(Law(lambda i:(row.base*B.prob(i)+D.get(i,0))/z),)
 def advance(self,s,c,o,r,v):
  k=self.M.key(r[1],c);i=self.M.dispatch.get(self.M.owner(k),self.M.default)
  return self.F.step(s,i)if self.layout=='factor'else self.M.ops[i][s]
def pst_definition(M,F0=None,factored=False):
 M=pst_strip(M)
 if F0 is None:
  if factored:raise ValueError('factor required')
  return Definition(PST,(M.wire(),))
 if F0.G.sizes!=(M.K,)or tuple((e.src,e.dst,e.mapping)for e in F0.G.edges)!=tuple((0,0,f)for f in M.ops):raise ValueError('same actual maps')
 return Definition(PST_FACTOR,(pst_config(M),F0.wire()))if factored else Definition(PST,(M.wire(),partition_wire(F0.P[0])))
def from_pst(M,F0=None,factored=False):
 """Actual FNG-backed PST law, split only its explicit base blob.
 A neutral model can be represented by FNG alone. Compare full wire
 against old native PST1; wrapping need not save bytes."""
 B=Definition(FNG,(M.base,))
 if M.neutral()and F0 is None:return Program((B,),(Node(0),),(0,0))
 D=pst_definition(M,F0,factored)
 return Program((B,D),(Node(0),Node(1,(),((0,0),(0,1)))),(1,0))

# Generic typed numerical register dataflow using audited TNC1.
# Each branch is an acyclic expression circuit of any available
# operation arity, evaluates only old state and earlier temporaries.
@dataclass(frozen=True)
class Expr:
 opcode:int # 0 atom(type,atom), 1 apply(op, prior refs...)
 args:tuple
 def __post_init__(self):
  if self.opcode not in(0,1):raise ValueError('expr')
  object.__setattr__(self,'args',vecints(self.args))
@dataclass(frozen=True)
class Branch:
 phase:object # None wildcard or exact natural
 byte:object  # None wildcard or exact byte
 exprs:tuple
 outputs:tuple
 def __post_init__(self):
  if self.phase is not None and(type(self.phase)is not int or self.phase<0):raise ValueError('phase guard')
  if self.byte is not None:index(self.byte,256)
  object.__setattr__(self,'exprs',tuple(self.exprs))
  object.__setattr__(self,'outputs',vecints(self.outputs))
 def key(self):return(-1 if self.phase is None else self.phase,-1 if self.byte is None else self.byte)
class RegProgram:
 def __init__(self,init,ports,branches=(),phase=False):
  self.init=tuple(map(vecints,init));self.ports=tuple(map(vecints,ports));self.branches=tuple(sorted(branches,key=Branch.key));self.phase=bool(phase)
  if any(len(x)!=2 for x in self.init+self.ports)or len({b.key()for b in self.branches})!=len(self.branches)or any(b.phase is not None for b in self.branches)and not self.phase:raise ValueError('typed register program')
 def wire(self):
  z=b'RGP1'+bytes((self.phase,))+refs_wire(self.init)+refs_wire(self.ports)+u(len(self.branches))
  for b in self.branches:
   z+=u(0 if b.phase is None else b.phase+1)+u(0 if b.byte is None else b.byte+1)+u(len(b.exprs))
   for e in b.exprs:z+=bytes((e.opcode,))+writeints(e.args)
   z+=writeints(b.outputs)
  return z
 @classmethod
 def read(cls,w):
  R=Reader(w)
  if R.raw(4)!=b'RGP1':raise ValueError('reg program')
  k=R.raw(1)[0]
  if k not in(0,1):raise ValueError('phase flag')
  I=refs_read(R);O=refs_read(R);B=[]
  for _ in range(R.uint()):
   p=R.uint();c=R.uint();E=tuple(Expr(R.raw(1)[0],readints(R))for _ in range(R.uint()));B.append(Branch(None if not p else p-1,None if not c else c-1,E,readints(R)))
  X=cls(I,O,B,k);finish(R,X.wire());return X
class Registers(Unit):
 def __init__(self,p,l):
  if len(p)!=2 or l!='default':raise ValueError('typed registers')
  from typed_native_quotient import Executable
  self.B=Executable.read(p[0]);self.R=RegProgram.read(p[1]);self.old_in=(NAT,)if self.R.phase else();self.early_out=(Q,)*len(self.R.ports)
  self.initial=tuple(self.B.atom(index(t,len(self.B.types)),index(i,len(self.B.types[t].atoms)))for t,i in self.R.init)
  T=tuple(x.sort for x in self.initial)
  for i,j in self.R.ports:index(j,len(self.B.types[T[index(i,len(T))]].ports))
  self.branches={}
  for b in self.R.branches:
   V=list(T)
   for e in b.exprs:
    if e.opcode==0:
     if len(e.args)!=2:raise ValueError('atom args')
     t,i=e.args;index(i,len(self.B.types[index(t,len(self.B.types))].atoms));V.append(t)
    else:
     if not e.args:raise ValueError('operation args')
     f=self.B.ops[index(e.args[0],len(self.B.ops))]
     if tuple(V[index(i,len(V))]for i in e.args[1:])!=f.inputs:raise ValueError('operation input types')
     V.append(f.output)
   if tuple(V[index(i,len(V))]for i in b.outputs)!=T:raise ValueError('register output types')
   self.branches[b.phase,b.byte]=b
 def init(self):return self.initial
 def early(self,s):return tuple(self.B.port(s[i],j)for i,j in self.R.ports)
 def advance(self,s,c,o,r,v):
  p=o[0]if o else None;b=None
  for k in ((p,c),(p,None),(None,c),(None,None)):
   if k in self.branches:b=self.branches[k];break
  if b is None:return s
  V=list(s)
  for e in b.exprs:
   a=e.args;V.append(self.B.atom(*a)if e.opcode==0 else self.B.operate(a[0],tuple(V[i]for i in a[1:])))
  return tuple(V[i]for i in b.outputs)

class Square(Unit):
 """A proper positive base-relative head for arbitrary exact scalar
 ports, including signed ones. Not imposed on other heads."""
 ready_out=(LAW,)
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('square')
  R=Reader(p[0]);self.b=R.q();self.Y=tuple(R.blob());k=R.uint();finish(R,wire_q(self.b)+blob(bytes(self.Y))+u(k))
  if self.b<=0 or k>len(self.Y):raise ValueError('positive reserve/port counts')
  self.ready_in=(LAW,)+(Q,)*(len(self.Y)-k);self.old_in=(Q,)*k
 def prepare(self,s,o,r):
  V=o+r[1:];z=self.b+sum(x*x for x in V);D=defaultdict(F)
  for y,x in zip(self.Y,V):D[y]+=x*x
  return(Law(lambda i:(self.b*r[0].prob(i)+D.get(i,0))/z),)
def square(b,Y,old_count=None):
 Y=bytes(Y);k=len(Y)if old_count is None else old_count
 return Definition(SQUARE,(wire_q(q(b))+blob(Y)+u(k),))
class Suffix(Unit):
 early_out=(BYTES,)
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('suffix')
  R=Reader(p[0]);self.D=R.uint();finish(R,u(self.D))
 def init(self):return b''
 def early(self,s):return(s,)
 def advance(self,s,c,o,r,v):return(s+bytes((c,)))[-self.D:]if self.D else b''
class MemoQ(Unit):
 """Example typed content-addressed state primitive. One old key
 and value input, exact byte-trigger writes/deletes, no implicit
 aliasing. Immutable sorted map reference fallback; native store
 adapter can replace if same port/effect law."""
 old_in=(BYTES,Q);ready_out=(BOOL,Q)
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('memo')
  R=Reader(p[0]);self.d=R.q();self.W=frozenset(R.blob());self.X=frozenset(R.blob())
  if self.W&self.X:raise ValueError('distinct write/delete commands')
  finish(R,wire_q(self.d)+blob(bytes(sorted(self.W)))+blob(bytes(sorted(self.X))))
 def prepare(self,s,o,r):
  D=dict(s);k=o[0];return k in D,D.get(k,self.d)
 def advance(self,s,c,o,r,v):
  if c not in self.W and c not in self.X:return s
  D=dict(s);k,x=o
  if c in self.X:D.pop(k,None)
  else:D[k]=x
  return tuple(sorted(D.items()))
def memo(default,write,delete):return Definition(MEMO_Q,(wire_q(q(default))+blob(bytes(sorted(set(write))))+blob(bytes(sorted(set(delete)))),))

# Optional finite token emission law. All segmentation alternatives
# summed; no tokenizer path supplied, no lookahead. Empty word is STOP.
def token_rows(rows):
 A=[];n=len(rows)
 if not n:raise ValueError('token states')
 for R in rows:
  D=defaultdict(int)
  for w,s,t in R:
   if type(w)is not bytes or type(t)is not int or t<=0:raise ValueError('token arc')
   index(s,n)
   if not w and s:raise ValueError('STOP no destination')
   D[w,s]+=t
  if not D:raise ValueError('positive token row')
  g=reduce(gcd,D.values());A.append(tuple((w,s,t//g)for(w,s),t in sorted(D.items())))
 return tuple(A)
def token_wire(rows):return u(len(rows))+b''.join(u(len(R))+b''.join(blob(w)+u(s)+u(t)for w,s,t in R)for R in rows)
class Token(Unit):
 ready_out=(LAW,)
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('token')
  R=Reader(p[0]);B=tuple(tuple((R.blob(),R.uint(),R.uint())for _ in range(R.uint()))for _ in range(R.uint()));B=token_rows(B);finish(R,token_wire(B))
  self.R=tuple(tuple((w,s,F(t,sum(a[2]for a in rows)))for w,s,t in rows)for rows in B)
 def init(self):return((0,b'',F(1)),)
 def events(self,S):
  for s,w,p in S:
   if w:yield w[0],s,w[1:],p
   else:
    for v,t,a in self.R[s]:
     if v:yield v[0],t,v[1:],p*a
     else:yield STOP,0,b'',p*a
 def prepare(self,S,o,r):
  P=[F(0)]*257
  if not S:P[STOP]=F(1) # explicit impossible-local-history absorbing extension
  for c,s,w,p in self.events(S):P[c]+=p
  return(tuple(P),)
 def advance(self,S,c,o,r,v):
  z=v[0].prob(c)
  if not z:return() # not revived; fresh mixture may use explicit STOP extension
  D=defaultdict(F)
  for b,s,w,p in self.events(S):
   if b==c:D[s,w]+=p/z
  return tuple((s,w,p)for(s,w),p in sorted(D.items())if p)
def token(rows):return Definition(TOKEN,(token_wire(token_rows(rows)),))
class Spx(Unit):
 """Exact radius=1 whole hidden belief. Explicit shared FNG observer
 supplies positive base law and causal leaf. No per-slot independent
 redraw and no implicit approximation."""
 ready_in=(POSLAW,NAT);ready_out=(POSLAW,)
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('SPX')
  from stochastic_pst import Model
  self.M=Model.read(p[0])
  if self.M.base or self.M.wire()!=p[0]:raise ValueError('strip SPX base')
 def init(self):return self.M.reset()
 def prepare(self,s,o,r):
  b,A=self.M.emit(s);D=dict(A)
  return(Law(lambda i:b*r[0].prob(i)+D.get(i,0),positive=True),)
 def advance(self,s,c,o,r,v):
  Z=self.M.transfer(s,r[1],c,r[0].prob(c))
  if Z.prob!=v[0].prob(c):raise ArithmeticError('exact SPX posterior target')
  return Z.post
def spx_definition(M):
 from stochastic_pst import Model
 N=Model(pst_strip(M.inc),((a,s,A)for(a,s),A in M.over.items()),M.layout.sizes)
 return Definition(SPX,(N.wire(),))
def from_spx(M):
 B=Definition(FNG,(M.base,));D=spx_definition(M)
 return Program((B,D),(Node(0),Node(1,(),((0,0),(0,1)))),(1,0))

def builtin_registry():
 return{IID:Iid,MIX:Mix,BAYES:lambda p,l:Mix(p,l,True),FNG:Fng,PST:Pst,PST_FACTOR:lambda p,l:Pst(p,l,True),TNC_REG:Registers,SQUARE:Square,SUFFIX:Suffix,MEMO_Q:MemoQ,TOKEN:Token,SPX:Spx}


def pst_spx_bank(models,tickets,persistent=False):
 """A concrete general composed law over any number of PST/SPX
 observers with exactly the same frozen FNG. Shared base definition
 and single causal base state. Component parameters remain distinct.
 This is a NEW mixture law unless independently supplied same-law
 old mixture; mere shared base does not assert equal mixtures."""
 from stochastic_pst import Model as SP
 M=tuple(models);W=weights(tickets)
 if not M or len(W)!=len(M)or any(x.base!=M[0].base for x in M):raise ValueError('same actual frozen public model')
 D=[Definition(FNG,(M[0].base,))];N=[Node(0)]
 for x in M:
  i=len(D);D.append(spx_definition(x)if isinstance(x,SP)else pst_definition(x));N.append(Node(i,(),((0,0),(0,1))))
 D.append(mix(W,persistent));N.append(Node(len(D)-1,(),tuple((i,0)for i in range(1,len(N)))))
 return Program(D,N,(len(N)-1,0))

def map_pruned_state(S,I):
 """Actual old->new live indices from Program.prune."""
 A=[None]*len(I)
 for i,j in I.items():A[j]=S[i]
 return tuple(A)
def map_merged_state(S,P):
 A=[None]*len(set(P));set0=set()
 for x,k in zip(S,P):
  if k in set0 and A[k]!=x:raise ValueError('not synchronized source state')
  A[k]=x;set0.add(k)
 return tuple(A)
def convert_pst_layout(old,new,s):
 """Runtime migration for the SAME definition/map/phase semantics.
 No replay or raw history required. Does not make different learned
 operations or different phase partitions equivalent."""
 if not isinstance(old,Pst)or not isinstance(new,Pst)or old.M.wire()!=new.M.wire()or (None if old.F is None else old.F.P)!=(None if new.F is None else new.F.P):raise ValueError('same PST semantic interface')
 x=old.original(s);return new.F.encode(0,x)if new.layout=='factor'else x

@dataclass(frozen=True)
class Equivalence:
 status:str
 pairs:int
 witness:object=None
def finite_equivalence(C,D,max_pairs=None,max_work=None,initial=None):
 """Exact raw standalone equality on reachable finite joint states.
 For arbitrary computable/unbounded state may refuse or not
 terminate without cap. No raw test data. Counterexample is an
 actual legal byte prefix followed by differing outcome (STOP may
 be last). No assertion about unobserved external ports."""
 S,T=(C.init(),D.init())if initial is None else initial
 todo=deque([(S,T,b'')]);seen={(S,T)};n=0
 if max_pairs is not None and max_pairs<1:return Equivalence('unresolved',0)
 while todo:
  s,t,w=todo.popleft();L=C.law(s);R=D.law(t);n+=257
  if max_work is not None and n>max_work:return Equivalence('unresolved',len(seen))
  if L!=R:
   c=next(i for i in range(257)if L[i]!=R[i])
   return Equivalence('different',len(seen),(w,c,L[c],R[c]))
  for c in range(256):
   if not L[c]:continue
   if max_work is not None and n+1>max_work:return Equivalence('unresolved',len(seen))
   a,p=C.step(s,c);b,q0=D.step(t,c);n+=1
   if p!=L[c]or q0!=R[c]:raise ValueError('actual law/step contract')
   k=(a,b)
   if k not in seen:
    if max_pairs is not None and len(seen)>=max_pairs:return Equivalence('unresolved',len(seen))
    seen.add(k);todo.append((a,b,w+bytes((c,))))
 return Equivalence('equal',len(seen))

@dataclass(frozen=True)
class Interval:
 lo:object
 hi:object
 def __post_init__(self):
  a=q(self.lo);b=q(self.hi)
  if a<0 or b<a:raise ValueError('nonnegative ordered cost')
  object.__setattr__(self,'lo',a);object.__setattr__(self,'hi',b)
 def __add__(self,x):return Interval(self.lo+x.lo,self.hi+x.hi)
 def times(self,n):
  if type(n)is not int or n<0:raise ValueError('actual repetition count')
  return Interval(n*self.lo,n*self.hi)
 @classmethod
 def exact(cls,x):return cls(x,x)

@dataclass(frozen=True)
class Cost:
 """Actual full candidate wire and independently justified cost
 intervals of SAME named units for declared workload/scenario.
 Runtime dimensions may include prep, conversion, transfer, run,
 peak, persistent external storage, energy etc. For summed metrics
 caller supplies complete total; peaks are max, NOT sum."""
 cp:bytes
 metrics:tuple # sorted (unit name,Interval) pairs
 def __post_init__(self):
  if type(self.cp)is not bytes:raise ValueError('actual wire')
  A=tuple(sorted(self.metrics,key=lambda x:x[0]))
  if any(type(k)is not str or k=='cp_bytes'or not isinstance(v,Interval)for k,v in A)or len({k for k,v in A})!=len(A):raise ValueError('cost units')
  object.__setattr__(self,'metrics',A)
 def table(self):return dict(self.metrics,cp_bytes=Interval.exact(len(self.cp)))
def compare_cost(old,new,caps=(),required_weak=(),objective=None):
 """No hidden scalar conversion of bits into seconds or work into
 physical memory. caps upper bounds every feasible candidate;
 required_weak dimensions demand robust no-worse than incumbent.
 If objective None, require strict robust Pareto in at least one
 named dimension and weak in all. Otherwise require strict
 improvement in explicit objective, other uncapped dimensions
 are disclosed tradeoffs, not silently treated as equal."""
 A=old.table();B=new.table();C=dict(caps)
 if A.keys()!=B.keys()or any(k not in A for k in C)or any(k not in A for k in required_weak)or objective is not None and objective not in A:raise ValueError('matched complete cost units')
 if any(B[k].lo>q(v)for k,v in C.items()):return 'infeasible'
 if any(B[k].hi>q(v)for k,v in C.items()):return 'unresolved caps'
 K=tuple(A)if objective is None else tuple(required_weak)
 if any(B[k].hi>A[k].lo for k in K):return 'no robust dominance'
 if objective is None:return 'admit'if any(B[k].hi<A[k].lo for k in K)else'equal'
 return 'admit'if B[objective].hi<A[objective].lo else'no robust improvement'

def payoff(old_prep,new_prep,old_unit,new_unit,n):
 """Same end-to-end time unit, declared constant per-use interval
 envelopes valid for every use in this workload. Prep includes all
 conversion/build/load/transfer costs. Exact sufficient inequality
 even under completely unknown correlations. No per-use model
 assumed by selector otherwise."""
 return (new_prep+new_unit.times(n)).hi<(old_prep+old_unit.times(n)).lo
def guaranteed_break_even(old_prep,new_prep,old_unit,new_unit):
 """Smallest N from which strict gain is guaranteed for all n>=N
 by supplied interval envelopes; None if no eventual guarantee.
 Constant-rate envelopes must be actually justified."""
 d=old_unit.lo-new_unit.hi;c=new_prep.hi-old_prep.lo
 if d>0:return max(0,int(c//d)+1)
 if d==0 and c<0:return 0
 return None


def native_flatten(P):
 """Recognized exact standalone legacy collapse, not general
 semantic synthesis. Phase ports are not clients here. No need to
 pay graph header if native one-model format already sufficient."""
 if P.abi:return None
 if P.root==(0,0)and len(P.nodes)==1 and P.nodes[0]==Node(0)and len(P.defs)==1 and P.defs[0].kind==FNG:
  if len(P.defs[0].payloads)!=1:return None
  Fng(P.defs[0].payloads,'default')
  return P.defs[0].payloads[0]
 if len(P.nodes)!=2 or P.root!=(1,0)or P.nodes!=(Node(0),Node(1,(),((0,0),(0,1))))or len(P.defs)!=2 or P.defs[0].kind!=FNG or len(P.defs[0].payloads)!=1:return None
 base=P.defs[0].payloads[0];Fng((base,),'default');D=P.defs[1]
 from predictive_state_operations import Model as PM
 if D.kind in(PST,PST_FACTOR):
  B=Pst(D.payloads,'direct',D.kind==PST_FACTOR);m=B.M
  return PM(base,m.rows,m.ops,m.default,m.dispatch,m.mode).wire()
 if D.kind==SPX:
  from stochastic_pst import Model as SM
  B=Spx(D.payloads,'default');m=B.M;v=m.inc
  return SM(PM(base,v.rows,v.ops,v.default,v.dispatch,v.mode),((a,s,r)for(a,s),r in m.over.items()),m.layout.sizes).wire()
 return None

@dataclass(frozen=True)
class CodeChoice:
 cp:bytes
 program:Program
 route:str
 visited:int
 complete:bool
def choose_code(P,max_variants=None):
 """Exact standalone physical-code menu (NOT arbitrary semantic
 code minimum). Proven dead/synchronized-node transforms; direct
 versus factor definition codec; recognized native legacy fallback.
 Product menu shares literal payload dictionary across defs, so
 independent local byte minimization is not assumed sufficient.
 Unvisited codec product stays unresolved under named offer cap."""
 if max_variants is not None and(type(max_variants)is not int or max_variants<0):raise ValueError('actual variant cap')
 # Original graph always available; pruning/merging monotone in both
 # physical codecs. Source program must have valid trusted schemas.
 G,_=P.prune();G,_=G.merge_synchronized()
 if len(G.wire())>len(P.wire()):raise ArithmeticError('structural physical-code monotonicity')
 z=G.wire();best=CodeChoice(z,G,'graph',0,False);D=[]
 for d in G.defs:
  V=(d,)
  if d.kind in(PST,PST_FACTOR):
   B=Pst(d.payloads,'direct',d.kind==PST_FACTOR)
   if B.F is not None:V=tuple(dict.fromkeys((d,pst_definition(B.M,B.F,False),pst_definition(B.M,B.F,True))))
  D.append(V)
 def offer(P,z,route):
  nonlocal best
  if (len(z),z)<(len(best.cp),best.cp):best=CodeChoice(z,P,route,best.visited,False)
 n=0;done=True
 for d in product(*D):
  if max_variants is not None and n>=max_variants:done=False;break
  H=Program(d,G.nodes,G.root,G.abi);offer(H,H.wire(),'graph');n+=1
 # Native collapse invariant under the offered same-map factor
 # implementations. No optional raw history or extra semantic node.
 w=native_flatten(G)
 if w is not None:offer(G,w,'native')
 return CodeChoice(best.cp,best.program,best.route,n,done)

class LegacyReader:
 """Same byte/STOP-facing API for actual native FNG/PST/SPX CP.
 Native continuous tape has zero STOP. No hidden reset insertion."""
 def __init__(self,R):self.R=R
 def reset(self):return self.R.reset()
 def law(self):return tuple(self.R.law())+(F(0),)
 def greedy(self):return self.R.greedy()
 def observe(self,c):index(c,256);return self.R.observe(c)

def open_reader(cp,registry=None,layouts=None,validators=None,abi=None):
 if cp.startswith(b'NCP1'):return Program.read(cp).compile(registry,layouts,validators,abi).reader()
 if registry is not None or layouts or validators or abi is not None:raise ValueError('legacy decoder does not accept graph override')
 if cp.startswith(b'SPX1'):
  from stochastic_pst import Model,Reader as SR
  return LegacyReader(SR(Model.read(cp),radius=1))
 from predictive_state_operations import Model
 return LegacyReader(Model.read(cp).reader())


def select_costs(offers,incumbent=0,caps=(),required_weak=(),objective=None):
 """Caller supplies only certified same-law offers and complete
 matching scenario cost intervals (not guessed timings). Returns
 selected offer index and decision. With overlapping estimates,
 keeps known feasible incumbent; unknown is not a faster route.
 If incumbent not certainly feasible, use a certified feasible
 offer if one exists under the hard caps, without claiming speedup."""
 A=tuple(offers);index(incumbent,len(A));C=dict(caps)
 keys=A[incumbent].table().keys()
 if any(x.table().keys()!=keys for x in A)or any(k not in keys for k in C):raise ValueError('same cost contract')
 feasible=[i for i,o in enumerate(A)if all(o.table()[k].hi<=q(v)for k,v in C.items())]
 if not feasible:return None,'no certainly feasible offer; unresolved or infeasible'
 if incumbent not in feasible:
  # Hard feasibility precedes cost improvement. Explicit objective
  # if given; otherwise physical code lexicographic tie-break only,
  # not assertion of dominance among feasible tradeoffs.
  k=objective or 'cp_bytes'
  if k not in keys:raise ValueError('objective')
  return min(feasible,key=lambda i:(A[i].table()[k].hi,len(A[i].cp),i)),'certified feasibility, no dominance claim'
 best=incumbent
 for i in feasible:
  if compare_cost(A[best],A[i],caps,required_weak,objective)=='admit':best=i
 return best,'robust admitted'if best!=incumbent else'keep incumbent'

