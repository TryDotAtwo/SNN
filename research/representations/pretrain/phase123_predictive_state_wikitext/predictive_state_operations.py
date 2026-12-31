"""PST1: raw predictive-state operation synthesis reference.
No semantic grammar, output labels, externally known boundaries except
document reset. Public base is frozen source-trained FNG; private
unifilar predictive state and shared action maps learned by paid edits.
All score intervals use actual source target probabilities and directed
integer log ticks. Finite offered branches and caps are explicit.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from functools import reduce
from math import gcd
from time import perf_counter
from heapq import heappush,heappop
from reward_transducer_search import Reader as Codec,uv,blob
from morphology_raw_prequential import log_ticks,ln2_ticks
from frozen_context_native import ExactFrozen,NativeFrozen,Unresolved
from array import array
from pathlib import Path
import ctypes,resource

class Refused(RuntimeError):pass
class Work:
 def __init__(self,work,records,seconds):
  if min(work,records)<0 or seconds<=0:raise ValueError("declared source resources")
  self.cap=work;self.rc=records;self.end=perf_counter()+seconds;self.n=0;self.peak=0;self.stats=Counter()
 def charge(self,n=1,records=0,kind="work"):
  if n<0 or records<0:raise ValueError("named source work")
  if self.n+n>self.cap or records>self.rc or perf_counter()>self.end:raise Refused("source work/record/wall cap")
  self.n+=n;self.peak=max(self.peak,records);self.stats[kind]+=n
def ticks(x,b):
 x=F(x)
 if x<=0:raise ValueError("positive law")
 if x==1:return 0,0
 if x>1:return log_ticks(x,b)
 l,h=log_ticks(1/x,b);return -h,-l

@dataclass(frozen=True)
class Row:
 base:int=1
 extra:tuple=()
 def __post_init__(self):
  A=tuple(sorted(self.extra));b=self.base
  if type(b)is not int or b<1 or any(type(y)is not int or not 0<=y<256 or type(v)is not int or v<1 for y,v in A)or len({y for y,v in A})!=len(A):raise ValueError("proper positive reserve row")
  d=reduce(gcd,(v for y,v in A),b)
  object.__setattr__(self,"base",b//d);object.__setattr__(self,"extra",tuple((y,v//d)for y,v in A))
 @property
 def total(self):return self.base+sum(v for y,v in self.extra)
 def prob(self,p,y):return (self.base*p+dict(self.extra).get(y,0))/self.total
 def law(self,B):
  D=dict(self.extra);z=self.total;return tuple((self.base*p+D.get(y,0))/z for y,p in enumerate(B))
 def wire(self):return uv(self.base)+uv(len(self.extra))+b"".join(bytes([y])+uv(v)for y,v in self.extra)
 @classmethod
 def read(cls,R):return cls(R.uint(),tuple((R.raw(1)[0],R.uint())for _ in range(R.uint())))
 def vertex(self,y,a):
  a=F(a);n,d=a.numerator,a.denominator
  if not 0<=a<=1 or y is not None and a==1:raise ValueError("positive reserve vertex step")
  if y is not None and (type(y)is not int or not 0<=y<256):raise ValueError("vertex")
  B=self.base*(d-n);A={k:v*(d-n)for k,v in self.extra};z=self.total
  if y is None:B+=n*z
  elif n:A[y]=A.get(y,0)+n*z
  return Row(B,tuple((k,v)for k,v in A.items()if v))

def map_wire(f,old,work=None):
 K=len(f);
 if work is not None:work.charge(K*(1+len(old)**2),kind="map_code_menu")
 A=[b"\0"+b"".join(uv(v)for v in f)]
 E=tuple((i,v)for i,v in enumerate(f)if i!=v)
 A.append(b"\1"+uv(len(E))+b"".join(uv(i)+uv(v)for i,v in E))
 if len(set(f))==1:A.append(b"\2"+uv(f[0]))
 # Finite actual menu: composition of earlier executable maps.
 for i,a in enumerate(old):
  for j,b in enumerate(old):
   if all(b[a[k]]==f[k]for k in range(K)):A.append(b"\3"+uv(i)+uv(j))
 return min(A,key=lambda w:(len(w),w))
def map_read(w,K,old):
 R=Codec(w);t=R.raw(1)[0]
 if t==0:f=tuple(R.uint()for _ in range(K))
 elif t==1:
  A=list(range(K));n=R.uint()
  for _ in range(n):
   i,v=R.uint(),R.uint()
   if i>=K:raise ValueError("map override")
   A[i]=v
  f=tuple(A)
 elif t==2:f=(R.uint(),)*K
 elif t==3:
  a,b=old[R.uint()],old[R.uint()];f=tuple(b[a[k]]for k in range(K))
 else:raise ValueError("map tag")
 if R.i!=len(R.b)or any(not 0<=v<K for v in f)or map_wire(f,old)!=w:raise ValueError("canonical actual map")
 return f

class Model:
 def __init__(self,base,rows=(Row(),),ops=None,default=0,dispatch=(),mode=0):
  self.base=bytes(base);self.rows=tuple(rows);self.K=len(self.rows);self.ops=(tuple(range(self.K)),)if ops is None else tuple(map(tuple,ops));self.default=default
  self.dispatch=dict(dispatch);self.mode=mode
  if self.K<1 or mode not in (0,1)or not self.ops or len(set(self.ops))!=len(self.ops)or any(len(f)!=self.K or any(type(v)is not int or not 0<=v<self.K for v in f)for f in self.ops)or not 0<=default<len(self.ops)or any(type(g)is not bytes or not g or not 0<=r<len(self.ops)for g,r in self.dispatch.items()):raise ValueError("PST1 architecture")
 def key(self,leaf,c):return uv(leaf)+bytes([c])if self.mode==0 else bytes([c])+uv(leaf)
 def owner(self,key,extra=()):
  for n in range(len(key),0,-1):
   g=key[:n]
   if g in self.dispatch or g in extra:return g
  return b""
 def action(self,key):return self.ops[self.dispatch.get(self.owner(key),self.default)]
 def neutral(self):return self.K==1 and self.rows==(Row(),)and self.ops==((0,),)and self.default==0 and not self.dispatch
 def prefix(self,work=None):
  out=bytearray(b"PST1"+blob(self.base)+bytes([self.mode])+uv(self.K))
  for r in self.rows:out+=r.wire()
  out+=uv(len(self.ops))
  for i,f in enumerate(self.ops):out+=blob(map_wire(f,self.ops[:i],work))
  return bytes(out)
 def wire(self,work=None):
  if self.neutral():return self.base
  return self.prefix(work)+uv(self.default)+uv(len(self.dispatch))+b"".join(blob(g)+uv(r)for g,r in sorted(self.dispatch.items()))
 @classmethod
 def read(cls,w):
  if not w.startswith(b"PST1"):return cls(w)
  R=Codec(w);R.raw(4);base=R.word();mode=R.raw(1)[0];K=R.uint();rows=tuple(Row.read(R)for _ in range(K));O=[]
  for _ in range(R.uint()):O.append(map_read(R.word(),K,tuple(O)))
  d=R.uint();A=tuple((R.word(),R.uint())for _ in range(R.uint()));M=cls(base,rows,O,d,A,mode)
  if R.i!=len(R.b)or len(M.dispatch)!=len(A)or M.wire()!=w:raise ValueError("canonical PST1")
  return M
 def clone(self,u):
  if not 0<=u<self.K:raise ValueError("clone state")
  # Neutral lift before any dispatch edit; clone not reached by old states.
  O=tuple(f+(self.K if f[u]==u else f[u],)for f in self.ops)
  return Model(self.base,self.rows+(self.rows[u],),O,self.default,self.dispatch,self.mode)
 def row(self,s,r):
  A=list(self.rows);A[s]=r;return Model(self.base,A,self.ops,self.default,self.dispatch,self.mode)
 def bind(self,guards,f):
  f=tuple(f);A=dict(self.dispatch);O=self.ops
  if len(f)!=self.K or any(not 0<=v<self.K for v in f):raise ValueError("offered shared map")
  r=O.index(f)if f in O else len(O)
  if r==len(O):O+=f,
  d=self.default
  for g in guards:
   if g:A[g]=r
   else:d=r
  return Model(self.base,self.rows,O,d,A,self.mode)
 def lower_size(self,guards,work=None):
  # Fixed architecture skeleton, all old map records retained. Offers
  # only append a map or reuse; actual edited ref minimum one byte.
  G=set(guards);A=set(self.dispatch)|{g for g in G if g}
  if not G:raise ValueError("nonempty offered guard set")
  if self.neutral()and G=={b""}:return len(self.base)
  return len(self.prefix(work))+(1 if b""in G else len(uv(self.default)))+len(uv(len(A)))+sum(len(blob(g))+(1 if g in G else len(uv(self.dispatch[g])))for g in A)
 def identity_arm(self,compact=False):
  # Actual intervention: disable all state update maps/guards, reset0.
  # Learned rows retained except unreachable rows removed when compact.
  return Model(self.base,(self.rows[0],)if compact else self.rows,mode=self.mode)
 def reader(self):return Online(self)

class Online:
 def __init__(self,M):
  self.M=M;self.B=ExactFrozen(M.base);self.reset()
 def reset(self):self.h=b"";self.s=0
 def law(self):return self.M.rows[self.s].law(self.B.weights(self.B.leaf(self.h)))
 def greedy(self):
  q=self.law();return min(range(256),key=lambda c:(-q[c],c))
 def observe(self,c):
  l=self.B.leaf(self.h);p=self.M.rows[self.s].prob(self.B.probability(l,c),c)
  self.s=self.M.action(self.M.key(l,c))[self.s];D=self.B.D;self.h=(self.h+bytes([c]))[-D:]if D else b""
  return p

class CompactDoc:
 """Exact immutable view: one uint32 leaf per byte plus shared raw bytes.
 Indexing/iteration preserve the old public (leaf,byte) ABI without
 retained Python tuple/int objects. A slice is a generic exact fallback."""
 __slots__=('raw','leaf','a','b')
 def __init__(self,raw,leaf,a,b):
  self.raw=raw;self.leaf=leaf;self.a=a;self.b=b
 def __len__(self):return self.b-self.a
 def __iter__(self):
  for i in range(self.a,self.b):yield int(self.leaf[i]),self.raw[i]
 def __getitem__(self,i):
  if isinstance(i,slice):return tuple(self[j]for j in range(*i.indices(len(self))))
  if i<0:i+=len(self)
  if not 0<=i<len(self):raise IndexError(i)
  k=self.a+i;return int(self.leaf[k]),self.raw[k]

def compact_integer_row(n,upper=255):
 # State IDs (or directed score totals) are stored at actual proved width.
 # Unbounded values always have the exact Python integer fallback.
 for code,width in (('B',8),('H',16),('I',32),('Q',64)):
  if array(code).itemsize*8==width and upper<(1<<width):return array(code)
 return []

class Tape:
 """Immutable exact public source atoms, actual base target probability
 by (leaf,byte); root may compile native AC ledger instead of this
 bounded exact Python reference. No private state/key from future.
 """
 def __init__(self,base,docs,work,B=None):
  self.base=bytes(base);self.docs=tuple(D if isinstance(D,CompactDoc) else tuple(D) for D in docs);self.B=ExactFrozen(base)if B is None else B
  if self.B.cp!=self.base:raise ValueError("public base identity")
  self.P={};self.N=sum(map(len,self.docs))
  for D in self.docs:
   for l,c in D:
    work.charge(1,self.N+len(self.P),"source_atoms")
    if not 0<=l<len(self.B.rows)or not 0<=c<256:raise ValueError("actual causal base atom")
    if (l,c)not in self.P:
     self.P[l,c]=self.B.probability(l,c,deadline=work.end)
  work.charge(0,self.N+len(self.P),"public_tape")
 @classmethod
 def from_raw(cls,base,raw,offsets,work):
  O=tuple(offsets);B=ExactFrozen(base);N=len(raw)
  work.charge(0,2*N+len(O),"raw_source_named_preflight")
  if not O or O[0] or O[-1]!=N or any(a>b for a,b in zip(O,O[1:])):raise ValueError("raw offsets")
  leaf=None;native=None;obs=None;lib=Path('./libfrozen_context_native.so')
  soft,_=resource.getrlimit(resource.RLIMIT_AS)
  # Native AC returns the same frozen pre-byte leaf ID as ExactFrozen.
  # Actual declared AS and remaining wall time govern admission.
  if lib.is_file() and soft!=resource.RLIM_INFINITY and 4*N<soft and work.n+N<=work.cap and (2*max(1,N)).bit_length()<=55:
   try:
    work.charge(0,2*N+len(O),"compact_native_preflight")
    native=NativeFrozen(str(lib),base,soft,max(0,work.end-perf_counter()))
    obs=native.score(raw,max(0,work.end-perf_counter()),(2*max(1,N)).bit_length(),offsets=O,memory=soft,leaves=True)
    leaf=array('I')
    if leaf.itemsize!=4:raise Unresolved("actual native uint32 ABI")
    leaf.frombytes(ctypes.string_at(ctypes.addressof(obs.leaves),4*N))
    if len(leaf)!=N:raise ValueError("native leaf extent")
    work.charge(N,2*N+len(O),"raw_base_compile_native")
   except (Unresolved,OSError,MemoryError):
    leaf=None
   finally:
    if obs is not None:obs.close()
    if native is not None:native.close()
  if leaf is None:
   leaf=compact_integer_row(N,max(0,len(B.rows)-1))
   for a,b in zip(O,O[1:]):
    for i in range(a,b):
     work.charge(1,N,"raw_base_compile_reference");leaf.append(B.leaf(raw[max(a,i-B.D):i]))
  if len(leaf)!=N:raise ValueError("actual leaf extent")
  return cls(base,tuple(CompactDoc(raw,leaf,a,b)for a,b in zip(O,O[1:])),work,B)
 def keys(self,M):return tuple(tuple(M.key(l,c)for l,c in D)for D in self.docs)
 def trace(self,M,work):
  if M.base!=self.base:raise ValueError("same public base")
  A=[]
  for D in self.docs:
   s=0;Q=compact_integer_row(len(D),M.K-1)
   for l,c in D:
    work.charge(1,self.N+len(self.P),"incumbent_trace")
    Q.append(s);s=M.action(M.key(l,c))[s]
   A.append(Q if isinstance(Q,array) else tuple(Q))
  return tuple(A)
 def score(self,old,new,bits,work):
  if old.base!=self.base or new.base!=self.base:raise ValueError("same public model")
  lo=hi=0;C={}
  for D in self.docs:
   s=t=0
   for l,c in D:
    work.charge(1,self.N+len(self.P)+len(C),"direct_full_replay");k=(s,t,l,c);v=C.get(k)
    if v is None:
     p=self.P[l,c];v=ticks(new.rows[t].prob(p,c)/old.rows[s].prob(p,c),bits);C[k]=v
    lo+=v[0];hi+=v[1];s=old.action(old.key(l,c))[s];t=new.action(new.key(l,c))[t]
  return lo,hi
@dataclass(frozen=True)
class Block:
 dest:tuple;lo:tuple;hi:tuple
 @classmethod
 def identity(cls,K):return cls(tuple(range(K)),(0,)*K,(0,)*K)
 def then(self,B):
  if len(B.dest)!=len(self.dest):raise ValueError("same state interface")
  return Block(tuple(B.dest[j]for j in self.dest),tuple(a+B.lo[j]for a,j in zip(self.lo,self.dest)),tuple(a+B.hi[j]for a,j in zip(self.hi,self.dest)))
 def no_action(self):return Block(tuple(range(len(self.dest))),self.lo,self.hi)
 def upper(self):return max(self.hi)
@dataclass(frozen=True)
class Compiled:
 docs:tuple
 work:int
 route:str

def power(n):return 1<<(max(n,1)-1).bit_length()
def cover(P,a,b):
 L=[];R=[];a+=P;b+=P
 while a<b:
  if a&1:L.append(a);a+=1
  if b&1:b-=1;R.append(b)
  a//=2;b//=2
 return tuple(L+R[::-1])

class TransferBank:
 """Fixed readout/causal public atoms and fixed nonedited transitions.
 Segment summary monoid, all-state counterfactual relative weights from
 actual observed byte. Named direct vs cached tree promotion; not
 measured wall or physical allocator bound.
 """
 def __init__(self,tape,old,skel,bits,work,trace=None,external_records=0):
  if tape.base!=old.base or old.base!=skel.base:raise ValueError("same frozen public base")
  self.tape=tape;self.old=old;self.skel=skel;self.bits=bits;self.K=skel.K;self.W=work;self.external=external_records
  # Optional trace is a trusted internal result of Tape.trace(old) on
  # the identical immutable tape/model, never arbitrary caller labels.
  Q=tape.trace(old,work)if trace is None else trace
  if len(Q)!=len(tape.docs)or any(len(S)!=len(D)or any(not 0<=s<old.K for s in S)for S,D in zip(Q,tape.docs)):raise ValueError("actual incumbent trace extent")
  self.docs=[];self.post=defaultdict(dict);self.first=defaultdict(dict);self.cache={};self.keys=set();self.atom_for={};self.doc_keys=defaultdict(set);self.exit_cache={};self.tree=None;self.tree_blocked=False;self.rent=0;self.known=0
  for d,(D,S)in enumerate(zip(tape.docs,Q)):
   A=[]
   for i,((l,c),s)in enumerate(zip(D,S)):
    key=skel.key(l,c);k=(l,c,s);B=self.cache.get(k)
    work.charge(1,external_records+4*tape.N+len(tape.P)+len(self.cache)*(1+3*self.K)+len(self.keys),"transfer_signatures")
    if B is None:
     p=tape.P[l,c];a=old.rows[s].prob(p,c);V=[]
     for r in skel.rows:work.charge();V.append(ticks(r.prob(p,c)/a,bits))
     B=Block(skel.action(key),tuple(x[0]for x in V),tuple(x[1]for x in V));self.cache[k]=B
    A.append(B);self.post[key].setdefault(d,[]).append(i);self.keys.add(key);self.atom_for[key]=(l,c);self.doc_keys[d].add(key);self.first[key].setdefault(d,i)
   self.docs.append(tuple(A))
  self.docs=tuple(self.docs);S=defaultdict(list);n=0
  # One pass over actual key prefixes, not guard×all keys. A guard
  # affects key iff it is prefix at least as long as current owner.
  for k in self.keys:
   for i in range(len(skel.owner(k)),len(k)+1):
    n+=1;work.charge(1,external_records+4*tape.N+len(self.cache)*(1+3*self.K)+n,"guard_support_index");S[k[:i]].append(k)
  self.support={g:tuple(sorted(A))for g,A in S.items()}
  self.fixed=4*tape.N+len(tape.P)+len(self.cache)*(1+3*self.K)+4*len(self.keys)+3*sum(map(len,self.first.values()))+n+len(S)+len(self.docs)*3
  self.is_identity=all(B==Block.identity(self.K)for B in self.cache.values());self.hist_work=tuple(sum(2*len(self.post[k][d]).bit_length()+1 for k in self.doc_keys[d])for d in range(len(self.docs)))
  self.sizes=tuple(power(len(D))for D in self.docs);self.tree_records=sum(2*p for p in self.sizes)*(1+3*self.K)
  self.build_work=sum(p-1 for p in self.sizes)*self.K
  work.charge(0,self.fixed,"transfer_bank")
 def resident(self):return self.fixed+(self.tree_records if self.tree is not None else 0)
 def affected(self,guards):
  # Union of single guard supports for a common edited map.
  G=set()
  for g in set(guards):
   A=self.support.get(g,());self.W.charge(len(A),self.resident()+len(G)+len(A),"guard_support_union");G.update(A)
  return tuple(sorted(G))
 def positions(self,guards):
  Z=defaultdict(list);A=self.affected(guards);n=0
  for k in A:
   for d,L in self.post[k].items():
    n+=len(L);self.W.charge(len(L),self.resident()+n,"trigger_postings");Z[d].extend(L)
  for D in Z.values():D.sort()
  return Z
 def first_bound(self,guards,prepared=None):
  # Safe when only selected guards can initially alter old histories
  # (fixed rows, or neutral inaccessible clone newly edited).
  # Use maximum of per-state upper relative gain and 0 each later byte.
  if prepared is None:
   U=[]
   for D in self.docs:
    V=[0]*(len(D)+1)
    for i in range(len(D)-1,-1,-1):V[i]=V[i+1]+max(0,D[i].upper())
    U.append(tuple(V))
  else:U=prepared
  F0={}
  for k in self.affected(guards):
   for d,i in self.first[k].items():F0[d]=min(i,F0.get(d,i))
  return sum(U[d][i+1]for d,i in F0.items())
 def exits(self,u):
  # Actual nonself positions for clone's old parent. Optional caller
  # may use direct fallback where retained exit list does not fit.
  if u in self.exit_cache:return self.exit_cache[u]
  A=tuple(k for k in self.keys if self.skel.action(k)[u]!=u);n=sum(len(L)for k in A for L in self.post[k].values())
  if self.resident()+n>self.W.rc:self.exit_cache[u]=None;return None
  self.W.charge(n,self.resident()+n,"clone_exit_postings");Z=defaultdict(list)
  try:
   for k in A:
    for d,L in self.post[k].items():Z[d].extend(L)
   for L in Z.values():L.sort()
  except MemoryError:
   self.W.stats["clone_exit_allocation_refusal"]+=1;self.exit_cache[u]=None;return None
  # Named retained once, explicit; no eviction or uncharged cache.
  self.exit_cache[u]=Z;self.fixed+=n
  return Z
 def histogram(self,d,a,b):
  if a>b:raise ValueError("actual exposure range")
  H=Counter();n=b-a
  if n<=self.hist_work[d]:
   self.W.charge(n,kind="clone_hist_direct")
   for i in range(a,b):H[self.tape.docs[d][i]]+=1
  else:
   self.W.charge(self.hist_work[d],kind="clone_hist_postings")
   from bisect import bisect_left
   for k in self.doc_keys[d]:
    Q=self.post[k][d];z=bisect_left(Q,b)-bisect_left(Q,a)
    if z:H[self.atom_for[k]]+=z
  return H
 def ranges(self,Z):
  # Final block no edited action after it, including empty suffix.
  return tuple(tuple((a,p,True)for a,p in zip((0,)+tuple(i+1 for i in Z.get(d,())),tuple(Z.get(d,()))))+((Z[d][-1]+1 if Z.get(d)else 0,len(D),False),)for d,D in enumerate(self.docs))
 def _build(self):
  if self.fixed+self.tree_records>self.W.rc:raise Refused("named segment tree capacity")
  self.W.charge(self.build_work,self.fixed+self.tree_records,"segment_tree_build")
  O=[];I=Block.identity(self.K)
  for D,P in zip(self.docs,self.sizes):
   self.W.charge(0,self.fixed+self.tree_records,"segment_tree_doc")
   T=[I]*(2*P);T[P:P+len(D)]=D
   for j in range(P-1,0,-1):T[j]=T[j*2].then(T[j*2+1])
   O.append(tuple(T))
  self.tree=tuple(O);self.W.charge(0,self.fixed+self.tree_records,"segment_tree_ready")
 def compile(self,guards,route="auto"):
  Z=self.positions(guards);R=self.ranges(Z);I=Block.identity(self.K)
  if self.is_identity:
   J=sum(map(len,R));self.W.charge(J,self.resident()+J+sum(map(len,Z.values())),"identity_block_quotient")
   return Compiled(tuple(tuple(I for _ in A)for A in R),J,"identity")
  J=sum(map(len,R));temporary=J*self.K*3+sum(map(len,Z.values()))
  direct=sum(len(D)for D in self.docs)*self.K
  # Exact named K-lane composition tariff (identity final/no-action).
  cached=sum(len(cover(P,a,b))+int(terminal)for P,A in zip(self.sizes,R)for a,b,terminal in A)*self.K
  if route not in ("auto","direct","tree"):raise ValueError("transfer route")
  if route=="auto":
   excess=max(0,direct-cached)
   if self.tree is None and not self.tree_blocked and excess and self.rent+excess>=self.build_work and self.fixed+self.tree_records+temporary<=self.W.rc and self.W.n+self.build_work+cached<=self.W.cap:
    try:self._build()
    except MemoryError:
     # Candidate tree allocated only locally until publication. Exact
     # direct route remains, charged attempted work; no approximation.
     self.tree=None;self.tree_blocked=True;self.W.stats["segment_tree_allocation_refusal"]+=1
     self.W.charge(0,self.fixed,"segment_tree_direct_fallback")
   route="tree"if self.tree is not None and cached<direct else "direct"
   if route=="direct"and self.tree is None:self.rent+=excess
  elif route=="tree"and self.tree is None:self._build()
  n=direct if route=="direct"else cached
  retained=self.fixed+(self.tree_records if self.tree is not None else 0);J=sum(map(len,R))
  self.W.charge(n,retained+J*self.K*3+sum(map(len,Z.values())),"compile_"+route)
  out=[]
  for d,(D,A,P)in enumerate(zip(self.docs,R,self.sizes)):
   B=[]
   for a,b,terminal in A:
    z=I
    if route=="direct":
     for j in range(a,b):z=z.then(D[j])
    else:
     for j in cover(P,a,b):z=z.then(self.tree[d][j])
    if terminal:z=z.then(D[b].no_action())
    B.append(z)
   out.append(tuple(B))
  self.W.charge(0,retained+J*self.K*3,"compiled_blocks")
  return Compiled(tuple(out),n,route)

def replay_blocks(C,f,work,records=0):
 lo=hi=0
 for D in C.docs:
  s=0
  for j,B in enumerate(D):
   work.charge(1,records,"tied_exact_transfer")
   lo+=B.lo[s];hi+=B.hi[s]
   if j+1<len(D):s=f[B.dest[s]]
 return lo,hi

def upper_witness(C,domains,work,records=0):
 # Upper of independent per-occurrence choices from shared row domains.
 # Save argmax per state input for constructive consistency witness.
 K=len(domains);U=0;seen=[set()for _ in domains]
 for D in C.docs:
  V=D[-1].hi;A=[]
  groups=tuple(dict.fromkeys(domains))
  for B in reversed(D[:-1]):
   work.charge(K+sum(map(len,groups)),records+len(D)*K,"relaxed_backward")
   best={G:min(G,key=lambda v:(-V[v],v))for G in groups}
   choice=tuple(best[g]for g in domains);V=tuple(B.hi[s]+V[choice[B.dest[s]]]for s in range(K));A.append(choice)
  U+=V[0];s=0
  for B,p in zip(D[:-1],reversed(A)):
   q=B.dest[s];s=p[q];seen[q].add(s);work.charge(1,records+len(D)*K,"relaxed_witness")
 return U,tuple(tuple(sorted(v))for v in seen)

def search_compiled(C,M,cp,bits,guards,work,fixed,best_lower=0,cp_cap=None):
 """Finite arbitrary map S→S search. Actual source state fixed
 public trigger subset. Resource refusal yields unresolved upper,
 not claimed no improvement. One actual physical CP for each witness.
 """
 scale=1<<bits;K=M.K;J=sum(map(len,C.docs))
 lower_fee=8*scale*(M.lower_size(guards,work)-len(cp));best=best_lower;winner=None;pending=[];serial=0;tested=set();stats=Counter();unresolved=None;globalU=None
 def offer(f):
  nonlocal winner,best
  if f in tested:return
  work.charge(1,fixed+len(tested)*K+len(pending)*K*K,"physical_MAP_offer");tested.add(f)
  lo,hi=replay_blocks(C,f,work,fixed);N=M.bind(guards,f);z=N.wire(work);work.charge(0,fixed+len(z)+len(tested)*K,"actual_code")
  if cp_cap is not None and len(z)>cp_cap:stats["physical_code_refusal"]+=1;return
  fee=8*scale*(len(z)-len(cp));v=lo-fee;stats["exact_maps"]+=1
  if v>best:best=v;winner=(N,f,lo,hi,fee)
 def push(D):
  nonlocal serial,globalU
  u,W=upper_witness(C,D,work,fixed+len(pending)*K*K+len(tested)*K);u-=lower_fee
  if globalU is None:globalU=u
  if u<=best:stats["safe_pruned"]+=1;return
  serial+=1;work.charge(0,fixed+(len(pending)+1)*K*K+len(tested)*K,"frontier");heappush(pending,(-u,serial,D,W))
 D=tuple(tuple(range(K))for _ in range(K));status="complete finite offered map search"
 try:
  push(D)
  while pending:
   work.charge();nu,_,D,W=heappop(pending);u=-nu
   if u<=best:stats["safe_pruned"]+=1;continue
   stats["popped"]+=1
   conflict=[s for s,A in enumerate(W)if len(A)>1];free=[s for s,A in enumerate(D)if len(A)>1]
   if not conflict:
    f=tuple(A[0]if A else (s if s in D[s]else D[s][0])for s,A in enumerate(W));offer(f)
   if u<=best:continue
   if not free:
    f=tuple(A[0]for A in D);offer(f)
    # Leaf exact interval may overlap; upper from actual fee is tighter.
    z=M.bind(guards,f).wire(work)
    if cp_cap is not None and len(z)>cp_cap:continue
    lo,hi=replay_blocks(C,f,work,fixed);fee=8*scale*(len(z)-len(cp));v=hi-fee
    if v>best:unresolved=v if unresolved is None else max(unresolved,v)
    continue
   s=max(conflict,key=lambda j:(len(W[j]),-j))if conflict else min(free,key=lambda j:(len(D[j]),j))
   for v in D[s]:
    E=list(D);E[s]=(v,);push(tuple(E))
 except Refused as e:status="resource partial: "+str(e)
 u=best
 if pending:u=max(u,-pending[0][0])
 if unresolved is not None:u=max(u,unresolved)
 if status.startswith("resource"):
  # Includes a refused mid-branch or initial root upper evaluation.
  u=None if globalU is None else max(u,globalU)
 return winner,dict(status=status,lower=best,upper=u,stats=dict(stats),route=C.route,states=K,blocks=J,complete=status.startswith("complete")and u==best)

def search_maps(bank,guards,work,incumbent_cp=None,route="auto",best_lower=0,cp_cap=None):
 cp=bank.old.wire(work)if incumbent_cp is None else incumbent_cp;C=bank.compile(guards,route);K=bank.K;J=sum(map(len,C.docs))
 fixed=bank.fixed+(bank.tree_records if bank.tree is not None else 0)+J*K*3
 return search_compiled(C,bank.skel,cp,bank.bits,guards,work,fixed,best_lower,cp_cap)
def exposures(H,P,row,work):
 A=[]
 for (l,y),n in sorted(H.items()):
  work.charge();p=P[l,y];A.append((y,n,p,row.prob(p,y)))
 return tuple(A)
def directions(A,work):
 N=sum(n for y,n,p,q in A);G=defaultdict(F);b=F(0)
 for y,n,p,q in A:work.charge();G[y]+=F(n)/q;b+=n*p/q
 return tuple(sorted(((None,b-N),)+tuple((y,v-N)for y,v in G.items()),key=lambda z:(-z[1],-1 if z[0]is None else z[0])))
def line_derivative(A,y,a,work):
 D=F(0);a=F(a)
 for z,n,p,q in A:
  work.charge(1,kind="row_derivative");v=p if y is None else F(z==y);d=q+a*(v-q)
  if not d:return -1 # only alpha=1 at a forbidden zero support vertex
  D+=n*(v-q)/d
 return D
def line_neighbors(A,y,cap,work):
 """Raw concave line optimum candidate neighbors, denominator cap actual
 caller resource. Paid code may prefer other rationals; finite offered
 line candidates explicitly not a complete paid optimum.
 """
 if cap<1:raise ValueError("positive denominator cap")
 if line_derivative(A,y,F(0),work)<=0:return ()
 if line_derivative(A,y,F(1),work)>=0:return (F(1),)if y is None else ((F(cap-1,cap),)if cap>1 else ())
 L=F(0);R=F(1)
 while L.denominator+R.denominator<=cap:
  m=F(L.numerator+R.numerator,L.denominator+R.denominator);v=line_derivative(A,y,m,work)
  if not v:return (m,)
  a,b=(L,R)if v>0 else (R,L);k0=1;k1=(cap-a.denominator)//b.denominator
  def point(k):return F(a.numerator+k*b.numerator,a.denominator+k*b.denominator)
  # Accelerated Stern-Brocot: furthest same-side mediant chain under
  # actual denominator cap, exact monotone derivative sign.
  while k0<k1:
   k=(k0+k1+1)//2;z=line_derivative(A,y,point(k),work)
   if (z>=0 if v>0 else z<=0):k0=k
   else:k1=k-1
  if v>0:L=point(k0)
  else:R=point(k0)
 return tuple(a for a in dict.fromkeys((L,R))if a>0 and (a<1 or y is None))
def row_gain(A,row,y_alpha=None,bits=32,work=None):
 # A includes immutable base p and old exposure row q. Candidate actual
 # target probabilities, grouped by source atom/count.
 lo=hi=0
 for y,n,p,q in A:
  if work is not None:work.charge(1,kind="row_counterfactual_score")
  a,b=ticks(row.prob(p,y)/q,bits);lo+=n*a;hi+=n*b
 return lo,hi
def width_caps_for_row(r,row_byte_cap,work,source_count):
 # Actual physical ULEB row budget. For any resulting finite row in
 # this budget, its total Z' is <257*2^(7*bytes); a vertex step alpha
 # has reduced denominator <=Z' times an old nonzero ticket (base
 # for symbol addition, an extra for base addition). This is a
 # conservative finite width envelope, not a paid-complete line menu.
 if row_byte_cap is None or row_byte_cap<2:return
 largest=max((r.base,)+tuple(v for y,v in r.extra))
 W=(7*row_byte_cap+9+largest.bit_length()+6)//7
 # First source-resolution proposal uses actual observed count/old row
 # total widths; larger physically possible widths remain unresolved.
 W=min(W,(max(1,source_count,r.total).bit_length()+6)//7)
 for w in range(1,W+1):
  work.charge(w,kind="physical_denominator_width");yield (1<<(7*w))-1

def row_menu(H,P,start,caps,bits,work,row_byte_cap=None,chain=False):
 """Adaptive sparse mixture basis acquisition. Every positive vertex
 derivative inspected at each admitted physical width, raw-improving
 hypothetical row chain. Hypothetical exposures propose only; actual
 tied all-use score authority separate. Unoffered rates/joint rows
 unresolved. caps=None derives finite width envelope from actual CP.
 """
 seen={start};yield start
 r=start
 while H:
  A=exposures(H,P,r,work);G=tuple((y,v)for y,v in directions(A,work)if v>0);best=None
  if not G:break
  widths=width_caps_for_row(r,row_byte_cap,work,sum(H.values()))if caps is None else iter(caps)
  for D in widths:
   for y,v in G:
    for a in line_neighbors(A,y,D,work):
     q=r.vertex(y,a)
     if q in seen or row_byte_cap is not None and len(q.wire())>row_byte_cap:continue
     work.charge(1,kind="row_proposal");seen.add(q);lo,hi=row_gain(A,q,bits=bits,work=work)
     yield q
     if lo>0 and (best is None or (lo,-len(q.wire()))>best[:2]):best=(lo,-len(q.wire()),q)
  if best is None or not chain:break
  r=best[2]


class ClonePlan:
 """Exact one-clone specialization of generic neutral lifted transfer.
 Within a block, clone starts in parent u and persists until first
 FIXED nonself action, then exits forever until next edited trigger.
 Its residual readout exposure is an actual prefix of that block.
 Existing K state block transfers shared across every proposed row.
 """
 def __init__(self,bank,guards,C,u,work):
  self.bank=bank;self.C=C;self.u=u;self.skel=bank.skel.clone(u);self.guards=tuple(guards);self.K=self.skel.K
  Z=bank.positions(guards);R=bank.ranges(Z);E=bank.exits(u);self.H=[];self.dest=[];self.total=Counter();self.groups=defaultdict(Counter);self.records=0;self.retained_old=3*sum(map(len,C.docs))*bank.K
  for d,(D,A,blocks) in enumerate(zip(bank.tape.docs,R,C.docs)):
   Q=[];V=[]
   for j,((a,b,terminal),B)in enumerate(zip(A,blocks)):
    H=Counter();alive=True;stop=b+int(terminal)
    if E is not None:
     from bisect import bisect_left
     L=E.get(d,());work.charge(max(1,len(L).bit_length()),kind="clone_first_exit")
     i=bisect_left(L,a);exit=L[i]if i<len(L)and L[i]<b else None
     if exit is not None:alive=False;stop=exit+1
     H=bank.histogram(d,a,stop)
    else:
     for i in range(a,stop):
      work.charge(1,kind="clone_prefix_exposure");l,c=D[i];H[l,c]+=1
      # Trigger byte emitted BEFORE its edited action; defer that action.
      if i==b and terminal:break
      if bank.skel.action(bank.skel.key(l,c))[u]!=u:alive=False;break
    Q.append(H);V.append(self.K-1 if alive else B.dest[u]);self.records+=len(H)+1
    if j>0 and H: # only blocks after an edited trigger reachable via clone
     self.total.update(H);A0=exposures(H,bank.tape.P,self.skel.rows[-1],work);G=directions(A0,work)
     if G and G[0][1]>0:self.groups[G[0][0]].update(H)
    work.charge(0,bank.resident()+self.retained_old+self.records+len(self.total)+sum(map(len,self.groups.values())),"clone_exposure_records")
   self.H.append(tuple(Q));self.dest.append(tuple(V))
  self.H=tuple(self.H);self.dest=tuple(self.dest)
 def extend(self,row,work):
  C=[];cache={};u=self.u;P=self.bank.tape.P;old=self.skel.rows[-1];J0=sum(map(len,self.C.docs))
  work.charge(0,self.bank.resident()+self.retained_old+self.records+len(self.total)+sum(map(len,self.groups.values()))+3*J0*self.K,"clone_extended_blocks")
  for D,H,V in zip(self.C.docs,self.H,self.dest):
   A=[]
   for B,J,s in zip(D,H,V):
    lo=B.lo[u];hi=B.hi[u]
    for (l,c),n in J.items():
     work.charge(1,kind="clone_row_shared_delta");k=(l,c);r=cache.get(k)
     if r is None:r=ticks(row.prob(P[k],c)/old.prob(P[k],c),self.bank.bits);cache[k]=r
     lo+=n*r[0];hi+=n*r[1]
    A.append(Block(B.dest+(s,),B.lo+(lo,),B.hi+(hi,)))
   C.append(tuple(A))
  return Compiled(tuple(C),self.records,"clone_shared_"+self.C.route)
 def proposals(self,caps,work,row_byte_cap=None):
  seen=set();old=self.skel.rows[-1]
  for H in (self.total,)+tuple(self.groups[k]for k in sorted(self.groups,key=lambda y:-1 if y is None else y)):
   for r in row_menu(H,self.bank.tape.P,old,caps,self.bank.bits,work,row_byte_cap):
    if r not in seen:seen.add(r);yield r
  if old not in seen:yield old

def source_ceiling(tape,M,bits,work,trace):
 U=[];C={};total=0;ret=0
 for D,S in zip(tape.docs,trace):
  A=array("Q",[0])*(len(D)+1) if array("Q").itemsize==8 else [0]*(len(D)+1)
  for i in range(len(D)-1,-1,-1):
   l,c=D[i];k=(S[i],l,c);v=C.get(k)
   work.charge(1,tape.N+len(C)+ret+len(A),"source_oracle_ceiling")
   if v is None:v=log_ticks(1/M.rows[S[i]].prob(tape.P[l,c],c),bits)[1];C[k]=v
   z=A[i+1]+v
   if isinstance(A,array) and z>=(1<<64):A=list(A)
   A[i]=z
  U.append(A if isinstance(A,array) else tuple(A));ret+=len(A);total+=A[0]
 return total,tuple(U)

def guard_menu(bank,ceiling,work):
 """Every prefix of actual causal public event-key code, plus default.
 Safe first-deviation suffix oracle for one guarded edit. Distinct
 source-equivalent guards retained (different all-world behavior/code).
 """
 G=bank.support;A=[]
 for g in G:
  # Type-level support, never source-target matching for dispatch.
  F0={}
  for k in G[g]:
   for d,i in bank.first[k].items():
    work.charge(1,bank.fixed+len(G)+len(A),"guard_first_deviation");F0[d]=min(i,F0.get(d,i))
  if F0:
   U=sum(ceiling[d][i+1]for d,i in F0.items());A.append((U,g))
 return tuple(sorted(A,key=lambda z:(-z[0],len(z[1]),z[1])))

def acquire(tape,incumbent,work,denominator_caps=None,cp_cap=None,progress=None):
 """One strict actual source operation/row/state birth epoch. Actual
 causal guard menu from extant raw keys (both physical key orders on
 neutral base), existing maps and arbitrary tied map search, each old
 parent neutral clone+source-proposed readout rows, optional actual
 row refit. No fixed state count. Offered proposal family not exhaustive
 of all joint state/guard/row programs. Budget/time refusals explicit.
 """
 caps=None if denominator_caps is None else tuple(sorted(set(denominator_caps)))
 if caps is not None and (not caps or any(type(x)is not int or x<1 for x in caps)):raise ValueError("actual physical denominator cap menu")
 bits=(8*max(1,tape.N)).bit_length()+8;scale=1<<bits;cp=incumbent.wire(work)
 if cp_cap is not None and cp_cap<len(cp):raise Refused("incumbent outside hard CP cap; compaction/explicit fallback required")
 trace=tape.trace(incumbent,work);ceil,U=source_ceiling(tape,incumbent,bits,work,trace)
 # Absolute information ceiling, no head with cost >= old raw NLL can pay.
 cap=len(cp)+(max(0,ceil-1)//(8*scale));cap=min(cap,cp_cap)if cp_cap is not None else cap
 best=0;winner=None;tele=Counter();status="finite offered single-guard structures/rows searched; wider/joint offers unresolved";unresolved=None
 def accept(N,lo,hi,scope):
  nonlocal winner,best,unresolved
  z=N.wire(work);fee=8*scale*(len(z)-len(cp))
  if len(z)>cap:return
  if lo-fee<=best:
   if hi-fee>best:unresolved=hi-fee if unresolved is None else max(unresolved,hi-fee)
   return
  Q=Model.read(z);work.charge(0,len(z)+tape.N,"decode_actual_candidate")
  a,b=tape.score(incumbent,Q,bits,work)
  if b<lo or hi<a:raise AssertionError("compiled transfer/full chronological score disjoint")
  a=max(a,lo);b=min(b,hi)
  if a-fee>best:
   best=a-fee;winner=Q;tele["strict_incumbents"]+=1
   if progress:progress(Q,dict(scope=scope,raw_lo=a,raw_hi=b,fee=fee,paid_lo=best,bits=bits,_wire=z))
  elif b-fee>best:unresolved=b-fee if unresolved is None else max(unresolved,b-fee)
 def try_maps(C,M,G,fixed):
  nonlocal unresolved
  if M.lower_size(G,work)>cap:tele["absolute_code_ceiling"]+=1;return
  win,R=search_compiled(C,M,cp,bits,G,work,fixed,best,cap)
  tele["map_searches"]+=1;tele.update(R["stats"])
  if win:
   N,f,lo,hi,fee=win;accept(N,lo,hi,"tied state operation")
  if R["upper"] is None:unresolved=None
  elif R["upper"]>best:unresolved=R["upper"]if unresolved is None else max(unresolved,R["upper"])
  if R["status"].startswith("resource"):raise Refused(R["status"])
 def direct_rows():
  # Existing-state direct row edits on actual chronological exposures.
  H=[Counter()for _ in incumbent.rows]
  for D,S in zip(tape.docs,trace):
   for k,s in zip(D,S):work.charge(1,kind="actual_state_exposure");H[s][k]+=1
  for s,r in enumerate(incumbent.rows):
   if not H[s]:continue
   A=exposures(H[s],tape.P,r,work)
   # Nonneutral serialized skeleton except the one row's bytes.
   fixed_code=len(incumbent.prefix(work))+len(uv(incumbent.default))+len(uv(len(incumbent.dispatch)))+sum(len(blob(g))+len(uv(v))for g,v in incumbent.dispatch.items())-len(r.wire())
   row_cap=max(0,cap-fixed_code)
   for row in row_menu(H[s],tape.P,r,caps,bits,work,row_cap,chain=True):
    if row==r:continue
    N=incumbent.row(s,row);lo,hi=row_gain(A,row,bits=bits,work=work);accept(N,lo,hi,"actual state row")
 try:
  if not incumbent.neutral():direct_rows()
  # Source key ordering is a physical representation choice; neutral
  # one-state base has identical law for both, then actual CP decides.
  for mode in ((0,1)if incumbent.neutral()else (incumbent.mode,)):
   M=Model(incumbent.base,incumbent.rows,incumbent.ops,incumbent.default,incumbent.dispatch,mode)
   bank=TransferBank(tape,incumbent,M,bits,work,trace,external_records=sum(map(len,U)))
   G=guard_menu(bank,U,work);bank.fixed+=len(G);work.charge(0,bank.resident(),"retained_guard_menu")
   for upper,g in G:
    guards=(g,);fee=8*scale*(M.lower_size(guards,work)-len(cp))
    # All extant-state maps use fixed old rows. For clone births a
    # minimal positive row gives fee lower for any offered clone row.
    births=[]
    for u in range(M.K):
     S=M.clone(u).row(M.K,Row());n=S.lower_size(guards,work)
     if n<=cap and upper-8*scale*(n-len(cp))>best:births.append(u)
     else:tele["clone_oracle_pruned"]+=1
    old_offer=M.K>1 and M.lower_size(guards,work)<=cap and upper-fee>best
    if not old_offer and not births:continue
    C=bank.compile(guards);J=sum(map(len,C.docs));fixed=bank.fixed+(bank.tree_records if bank.tree is not None else 0)+3*J*M.K
    if old_offer:try_maps(C,M,guards,fixed)
    for u in births:
     P=ClonePlan(bank,guards,C,u,work)
     Smin=P.skel.row(M.K,Row());row_cap=max(0,cap-(Smin.lower_size(guards,work)-len(Row().wire())))
     for row in P.proposals(caps,work,row_cap):
      S=P.skel.row(M.K,row);n=S.lower_size(guards,work);f=8*scale*(n-len(cp))
      if n>cap or upper-f<=best:tele["row_map_oracle_pruned"]+=1;continue
      V=P.extend(row,work);try_maps(V,S,guards,bank.resident()+3*J*M.K+P.records+len(P.total)+sum(map(len,P.groups.values()))+3*J*S.K)
     del P
   del bank
  if incumbent.neutral():direct_rows()
 except Refused as e:status="resource partial: "+str(e)
 # All joint guard sets, arbitrary larger state births, unoffered row
 # rates etc remain unresolved absent explicit finite macro offers.
 return winner,dict(scope="one paid source epoch, no global architecture optimum",status=status,paid_lower=best,bits=bits,
  cp_cap=cap,raw_ceiling=ceil,global_paid_upper=ceil+8*len(cp)*scale,finite_offered_residual_upper=unresolved,work=work.n,peak_named=work.peak,stats=dict(tele),work_by_kind=dict(work.stats))

