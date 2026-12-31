"""Compact exact execution adapter for reusable_memory_kernel.Architecture.
Canonical column functions over full history x all-memory environment.
"""
import ctypes as C
from pathlib import Path
from dataclasses import dataclass
from fractions import Fraction as F
from collections import OrderedDict,Counter
from time import perf_counter
from math import gcd
from operator_syntax import put,field
from semantic_library_synthesis import Refuse
from reusable_memory_kernel import (BIT,WORD,Ins,Architecture,Program,signature_types,eval_local,checked_product,prefix_probability)
U=C.c_uint64;UI=C.c_uint32;Z=C.c_void_p
class Desc(C.Structure):
 _fields_=[("axis",U),("kind",U),("width",U),("count",U),("data",Z)]
class ColInfo(C.Structure):
 _fields_=[(k,U)for k in ("axis","width","count","bytes","maxlen","overflow")]+[("seconds",C.c_double)]
class RawPrep(C.Structure):
 _fields_=[(k,U)for k in ("docs","bytes","histories","states","named")]+[("seconds",C.c_double)]
class RawStats(C.Structure):
 _fields_=[(k,U)for k in ("cells","matches","gauge_bits","peak_limbs","named_upper","result_bits")]+[("seconds",C.c_double)]
assert tuple(map(C.sizeof,(Desc,ColInfo,RawPrep,RawStats)))==(40,56,48,56)

def fields(x):return {k:getattr(x,k)for k,t in x._fields_}
def axis_count(axis,H,M):return (1,H,M,H*M)[axis]
def full_index(axis,e,M):return e*M if axis==1 else e
def width_for(mx):return 1 if mx<256 else 2 if mx<65536 else 4 if mx<1<<32 else 8
def wordcode(w):
 if w is None:return 0
 if not w or len(w)>63:raise ValueError("packed word")
 z=1
 for b in w:
  if b not in (0,1):raise ValueError("binary word")
  z=(z<<1)|b
 return z
def decodeword(z):
 if not z:return None
 n=z.bit_length()-1
 return bytes((z>>j)&1 for j in range(n-1,-1,-1))
@dataclass(frozen=True)
class Column:
 kind:int
 axis:int
 H:int
 M:int
 width:int #0 bitset, otherwise little-endian code/id
 payload:bytes
 maxlen:int=0
 dictionary:tuple|None=None
 @property
 def count(self):return axis_count(self.axis,self.H,self.M)
 @property
 def native(self):return self.dictionary is None
 @property
 def named_bytes(self):return len(self.payload)+sum(len(w)for w in self.dictionary if w is not None)if self.dictionary is not None else len(self.payload)
 def __len__(self):return self.H*self.M
 def __getitem__(self,e):
  if not 0<=e<len(self):raise IndexError(e)
  i=0 if self.axis==0 else e//self.M if self.axis==1 else e%self.M if self.axis==2 else e
  if self.kind==BIT:return (self.payload[i>>3]>>(i&7))&1
  q=int.from_bytes(self.payload[i*self.width:(i+1)*self.width],"little")
  return decodeword(q)if self.dictionary is None else self.dictionary[q]
 def desc(self):
  if not self.native:raise ValueError("wide dictionary column")
  return Desc(self.axis,self.kind,self.width,self.count,C.cast(C.c_char_p(self.payload),Z))

def canonical(kind,axis,H,M,values):
 v=tuple(values);n=axis_count(axis,H,M)
 if len(v)!=n:raise ValueError("column shape")
 if all(x==v[0]for x in v):axis=0;v=v[:1]
 elif axis==3:
  if all(v[i]==v[(i//M)*M]for i in range(n)):axis=1;v=v[::M]
  elif all(v[i]==v[i%M]for i in range(n)):axis=2;v=v[:M]
 if kind==BIT:
  z=bytearray((len(v)+7)//8)
  for i,x in enumerate(v):
   if x not in (0,1):raise ValueError("bit value")
   if x:z[i>>3]|=1<<(i&7)
  return Column(kind,axis,H,M,0,bytes(z))
 if any(x is not None and (not isinstance(x,bytes)or not x or any(b not in (0,1)for b in x))for x in v):raise ValueError("word ABI")
 mx=max((len(x)for x in v if x is not None),default=0)
 if mx<=63:
  z=tuple(map(wordcode,v));w=width_for(max(z,default=0));return Column(kind,axis,H,M,w,b"".join(x.to_bytes(w,"little")for x in z),mx)
 d=tuple(sorted(set(v),key=lambda x:(x is not None,x or b"")));at={x:i for i,x in enumerate(d)};w=width_for(len(d)-1)
 return Column(kind,axis,H,M,w,b"".join(at[x].to_bytes(w,"little")for x in v),mx,d)

class Native:
 def __init__(self,lib):
  self.lib=C.CDLL(str(Path(lib).resolve()))
  for name,ret,args in (
   ("ms_eval",C.c_int,[U,Z,U,U,U,U,Z,U,C.c_double,Z]),
   ("ms_raw_prepare",Z,[Z,U,Z,U,Z,Z,Z,Z,U,U,U,C.c_double,Z,Z]),
   ("ms_raw_free",None,[Z]),("ms_raw_score",Z,[Z,Z,Z,U,U,U,U,U,U,C.c_double,Z,Z]),
   ("ms_raw_result_free",None,[Z]),("ms_raw_result_size",C.c_int,[Z,Z,Z]),
   ("ms_raw_result_export",C.c_int,[Z,Z,U,Z,U])):
   f=getattr(self.lib,name);f.restype=ret;f.argtypes=args
 def eval(self,I,children,H,M,Wcap,memory,seconds):
  axis=0
  for x in children:axis|=x.axis
  n=axis_count(axis,H,M);kind=BIT if I.tag==4 else WORD
  if max(H,M,Wcap,n)>=1<<64:raise Refuse("native column width")
  size=(n+7)//8 if kind==BIT else n*8
  if size>memory:raise Refuse("native column temporary cap")
  out=(C.c_uint8*size)()if kind==BIT else (U*n)()
  d=(Desc*len(children))(*(x.desc()for x in children));info=ColInfo()
  rc=self.lib.ms_eval(I.tag,d,len(d),H,M,Wcap,out,size,seconds,C.byref(info))
  if rc:raise Refuse("native column evaluation")
  if info.overflow:return None,fields(info)
  z=C.string_at(C.addressof(out),info.bytes)
  return Column(kind,info.axis,H,M,info.width,z,info.maxlen),fields(info)

class HistoryTrie:
 """Fixed lexicographic observed-prefix IDs, no bytes copy per history or
 full history×memory tuple materialization. Base called only once/history.
 """
 def __init__(self,docs,base):
  self.parent=[0];self.bit=[0];self.depth=[0];self.child=[[None,None]];self.onset=[False];self.docs=[];self.base_cache={}
  for w,n in docs:
   if not isinstance(w,bytes)or any(x not in(0,1)for x in w)or type(n)!=int or n<=0:raise ValueError("binary docs")
   u=0;path=[];p=[];prod=F(1)
   for i,y in enumerate(w):
    self.onset[u]=True;path.append(u)
    if u not in self.base_cache:
     B=tuple(F(base(w[:i],b))for b in (0,1))
     if min(B)<=0 or sum(B)!=1:raise ValueError("proper binary base")
     self.base_cache[u]=B
    q=self.base_cache[u][y];p.append(q);prod*=q
    v=self.child[u][y]
    if v is None:
     v=len(self.parent);self.child[u][y]=v;self.parent.append(u);self.bit.append(y);self.depth.append(self.depth[u]+1);self.child.append([None,None]);self.onset.append(False)
    u=v
   self.docs.append((w,n,tuple(path),tuple(p),prod))
  self.id=[-1]*len(self.parent);self.nodes=[];todo=[0]
  while todo:
   u=todo.pop()
   if self.onset[u]:self.id[u]=len(self.nodes);self.nodes.append(u)
   for v in reversed(self.child[u]):
    if v is not None:todo.append(v)
  self.H=len(self.nodes)
  self.maxpast=max((self.depth[u]for u in self.nodes),default=0)
  self.docs=tuple((w,n,tuple(self.id[u]for u in path),p,prod)for w,n,path,p,prod in self.docs)
 def past(self,arg):
  z=[0]*self.H;path=[];todo=[(0,False)]
  while todo:
   u,done=todo.pop()
   if done:
    if u:path.pop()
    continue
   if u:path.append(self.bit[u])
   if self.id[u]>=0:z[self.id[u]]=path[-arg]if len(path)>=arg else 0
   todo.append((u,True))
   for v in reversed(self.child[u]):
    if v is not None:todo.append((v,False))
  return z

class Env:
 def __init__(self,H,M):self.H=H;self.M=M
 def __len__(self):return self.H*self.M

class Raw:
 def __init__(self,N,history,M,memory,seconds):
  self.N=N;self.h=None;off=[0];raw=bytearray();h=[];a=[];b=[];mult=[]
  for w,n,path,p,prod in history.docs:
   raw+=w;off.append(len(raw));h.extend(path);a.extend(x.numerator for x in p);b.extend(x.denominator for x in p);mult.append(n)
  if any(not 0<x<1<<64 for x in a+b+mult)or history.H>=1<<32 or M>=1<<63:raise Refuse("native observed base/state width")
  A=(U*len(a))(*a);B=(U*len(b))(*b);Q=(U*len(mult))(*mult);O=(U*len(off))(*off);H=(UI*len(h))(*h);s=RawPrep();rc=C.c_int()
  self.h=N.lib.ms_raw_prepare(C.c_char_p(bytes(raw)),len(raw),O,len(mult),H,A,B,Q,history.H,M,memory,seconds,C.byref(s),C.byref(rc))
  if not self.h:raise Refuse("native raw prep")
  self.stats=fields(s)
 def close(self):
  if self.h:self.N.lib.ms_raw_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass
 def score(self,R,gate,memory,bit_cap,seconds):
  w=R[0][1];bits=[x[1]for x in R[1:]];d=w.desc();D=(Desc*len(bits))(*(x.desc()for x in bits));s=RawStats();rc=C.c_int()
  a,b=gate
  if a+b>=1<<64 or bit_cap is not None and not 0<bit_cap<1<<64:raise Refuse("native gate/bit cap width")
  z=self.N.lib.ms_raw_score(self.h,C.byref(d),D,len(bits),a,b,w.maxlen,memory,bit_cap or 0,seconds,C.byref(s),C.byref(rc))
  if not z:raise Refuse("native exact raw chart")
  try:
   n=U();d=U()
   if self.N.lib.ms_raw_result_size(z,C.byref(n),C.byref(d)):raise Refuse("native raw export")
   a=(C.c_uint8*n.value)();b=(C.c_uint8*d.value)()
   if self.N.lib.ms_raw_result_export(z,a,len(a),b,len(b)):raise Refuse("native raw export")
   return F(int.from_bytes(bytes(a),"little"),int.from_bytes(bytes(b),"little")),fields(s)
  finally:self.N.lib.ms_raw_result_free(z)

class CompactArchitecture(Architecture):
 """Same actual MEM1 grammar/program/score interface, not a new learner.
 Full E signatures canonical compact columns. Native width/cap refusal
 retains exact Python route when admitted, never guessed None.
 """
 def __init__(self,base_cp,docs,base,s,W,gates,*,lib,value_cap=None,bit_cap=None,
              native_memory,column_memory,cache_records=0,cache_bytes=0,deadline=None,
              force_python=False,python_cells_cap=None):
  self.base_cp=base_cp;self.docs=tuple(docs);self.base=base;self.s=s;self.W=W;self.gates=tuple(gates);self.output_types=(WORD,)+(BIT,)*s;self.bit_cap=bit_cap
  if s<0 or W<1 or not self.gates or any(min(a,b)<1 or gcd(a,b)!=1 for a,b in self.gates):raise ValueError("architecture")
  self.M=1<<s;self.history=HistoryTrie(self.docs,base);self.H=self.history.H;self.maxpast=self.history.maxpast
  if not self.H:raise Refuse("empty environment")
  if value_cap is not None and self.H*self.M>value_cap:raise Refuse("all-state environment cap")
  self.E=Env(self.H,self.M);self.native_memory=native_memory;self.column_memory=column_memory;self.deadline=deadline
  self.cache_records=cache_records;self.cache_bytes=cache_bytes;self.cache=OrderedDict();self.cache_payload=0
  self.stats=Counter();self.force_python=force_python;self.python_cells_cap=python_cells_cap
  self.N=None if force_python else Native(lib);self.raw_native=None
  if self.N is not None:
   try:self.raw_native=Raw(self.N,self.history,self.M,native_memory,self.remaining())
   except Refuse:self.stats["raw_prep_refused"]+=1
 def remaining(self):
  if self.deadline is None:return -1
  z=self.deadline-perf_counter()
  if z<=0:raise Refuse("semantic deadline")
  return z
 def close(self):
  if self.raw_native:self.raw_native.close();self.raw_native=None
 def _leaf(self,I,t):
  if I.tag in (0,1):return canonical(BIT,0,self.H,self.M,[I.tag])
  if I.tag==8:return canonical(WORD,0,self.H,self.M,[None])
  if I.tag==2:return canonical(BIT,1,self.H,self.M,self.history.past(I.arg))
  if I.tag==3:return canonical(BIT,2,self.H,self.M,[(m>>I.arg)&1 for m in range(self.M)])
  raise AssertionError("leaf")
 def evaluate(self,I,V):
  t=signature_types(I,[x[0]for x in V],self.s,self.W);A=tuple(V[j][1]for j in I.refs);key=(I.tag,I.arg,A)
  hit=self.cache.get(key)
  if hit is not None:self.cache.move_to_end(key);self.stats["eval_cache_hits"]+=1;return t,hit
  self.remaining()
  if not A:z=self._leaf(I,t)
  elif I.tag==7 and A[0].axis==0:z=A[1]if A[0][0]else A[2]
  else:
   axis=0
   for x in A:axis|=x.axis
   n=axis_count(axis,self.H,self.M);z=None
   # Exact fixed-width eligibility. Overwide possibility falls to general
   # bytes evaluator, not unavailable; no target word cap guessed.
   eligible=all(x.native for x in A)and (I.tag!=6 or self.W<=63 or sum(x.maxlen for x in A)<=63)
   if self.N is not None and eligible and n>1:
    try:
     z,meta=self.N.eval(I,A,self.H,self.M,self.W,self.column_memory,self.remaining());self.stats["native_eval_calls"]+=1;self.stats["native_eval_seconds"]+=meta["seconds"]
    except Refuse:self.stats["native_eval_refused"]+=1
   if z is None:
    if self.python_cells_cap is not None and n>self.python_cells_cap:raise Refuse("generic column cells")
    J=Ins(I.tag,I.arg,tuple(range(len(A))));Y=[]
    for e in range(n):
     ee=full_index(axis,e,self.M);Y.append(eval_local(J,[x[ee]for x in A],b"",0,self.W))
    z=canonical(t,axis,self.H,self.M,Y);self.stats["generic_eval_calls"]+=1
  self.stats["column_cells"]+=z.count;self.stats["column_bytes"]+=z.named_bytes;self.stats["axis_"+str(z.axis)]+=1
  if self.cache_records>0 and self.cache_bytes>0:
   fee=z.named_bytes+sum(x.named_bytes for x in A)
   if fee<=self.cache_bytes:
    while self.cache and (len(self.cache)>=self.cache_records or self.cache_payload+fee>self.cache_bytes):
     k,v=self.cache.popitem(last=False);self.cache_payload-=v.named_bytes+sum(x.named_bytes for x in k[2]);self.stats["cache_evictions"]+=1
    self.cache[key]=z;self.cache_payload+=fee
  return t,z
 def raw(self,R,gate):
  if self.raw_native is not None and all(x[1].native for x in R):
   try:
    v,d=self.raw_native.score(R,gate,self.native_memory,self.bit_cap,self.remaining());self.stats["native_raw_calls"]+=1;self.stats["native_raw_seconds"]+=d["seconds"];self.stats["native_raw_cells"]+=d["cells"];self.stats["native_raw_named_peak"]=max(self.stats["native_raw_named_peak"],d["named_upper"]);return v
   except Refuse:self.stats["native_raw_refused"]+=1
  # Exact general bytes/arbitrary rational route. Same absolute law, no
  # approximation or target-answer data. Caller cap may refuse.
  V=R[0][1];U0=[x[1]for x in R[1:]];g=F(gate[1],sum(gate));Q=[]
  for w,n,path,p,prod in self.history.docs:
   if self.python_cells_cap is not None and (len(w)+1)*self.M>self.python_cells_cap:raise Refuse("generic raw cells")
   A=[[F(1)]*self.M for _ in range(len(w)+1)]
   for i in range(len(w)-1,-1,-1):
    self.remaining()
    for m in range(self.M):
     e=path[i]*self.M+m;u=V[e];old=p[i]*A[i+1][m]
     if u is None:A[i][m]=old;continue
     k=min(len(u),len(w)-i);v=F(0)
     if w[i:i+k]==u[:k]:
      j=i+k;nx=sum(x[e]<<l for l,x in enumerate(U0));v=A[j][nx]if j<len(w)else F(1)
     A[i][m]=(1-g)*old+g*v
   Q.append((A[0][0]/prod,n))
  self.stats["generic_raw_calls"]+=1
  return checked_product(Q,self.bit_cap)
 def replay(self,X):
  M=Program.read(X.wire(),self.base_cp)
  return checked_product(((prefix_probability(M,w,self.base)/prod,n)for w,n,path,p,prod in self.history.docs),self.bit_cap)
