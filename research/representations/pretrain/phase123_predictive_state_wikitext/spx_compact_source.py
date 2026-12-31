"""Compact SPX source admission over the actual PST Tape/Postings ABI.
No retained per-byte action, state, loss or tuple records.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from heapq import merge
from bisect import bisect_right
from array import array
import sys,os,resource
from stochastic_pst import Model,Refused,ticks
from reciprocal_scaled import ceil_log2
from spx_return_graph import I,Z,mul,positive

def width(n):return max(1,(max(0,n).bit_length()+7)//8)
def headroom():
 soft,_=resource.getrlimit(resource.RLIMIT_AS)
 if soft==resource.RLIM_INFINITY:return None
 try:
  with open("/proc/self/statm","r")as f:v=int(f.read().split()[0])*os.sysconf("SC_PAGE_SIZE")
  return max(0,soft-v)
 except (OSError,ValueError,IndexError):return None

class Memory:
 """Exact named buffer payload and measured direct container sizes.
 The OS RLIMIT_AS is independent hard authority. Not a proof of total
 Python allocator/RSS/temporary Fraction usage.
 """
 def __init__(self,extra):
  if type(extra)is not int or extra<0:raise ValueError("declared extra bytes")
  self.cap=extra;self.used=0;self.peak=0;self.kinds={};self.allocs=0
 def room(self):
  h=headroom();r=max(0,self.cap-self.used)
  return r if h is None else min(h,r)
 def retain(self,n,kind):
  if n<0 or n>self.cap-self.used:raise Refused("named physical storage cap")
  self.used+=n;self.peak=max(self.used,self.peak);self.kinds[kind]=self.kinds.get(kind,0)+n
 def release(self,n,kind):
  if n<0 or n>self.kinds.get(kind,0):raise ArithmeticError("physical charge")
  self.kinds[kind]-=n;self.used-=n
 def buffer(self,n,kind):
  if type(n)is not int or n<0:raise ValueError("buffer bytes")
  # CPython bytearray payload, actual empty-object overhead and terminal
  # byte. Actual allocated size checked again. OS cap still governs.
  z=n+sys.getsizeof(bytearray())+int(n>0)
  if z>self.room():raise Refused("physical buffer pre-admission")
  try:b=bytearray(n)
  except MemoryError as e:raise Refused("physical buffer allocation")from e
  k=sys.getsizeof(b);self.retain(k,kind);self.allocs+=1
  return Buffer(self,b,k,kind)
 def replace(self,kind,n):
  old=self.kinds.get(kind,0)
  if n>old:self.retain(n-old,kind)
  elif n<old:self.release(old-n,kind)

class Buffer:
 def __init__(self,M,b,n,kind):self.M=M;self.b=b;self.n=n;self.kind=kind
 def close(self):
  if self.b is not None:self.b=None;self.M.release(self.n,self.kind)
 def __enter__(self):return self.b
 def __exit__(self,*e):self.close()

def index_bytes(D):
 # Direct named object sizes, conservatively count referenced integers
 # even if Python interns them. Does not cover interpreter/allocator.
 n=sys.getsizeof(D)
 for k,v in D.items():
  n+=sys.getsizeof(k)+sys.getsizeof(v)
  if isinstance(k,tuple):n+=sum(sys.getsizeof(x)for x in k)
  if isinstance(v,tuple):n+=sum(sys.getsizeof(x)for x in v)
 return n

@dataclass(frozen=True)
class Reuse:
 """Existing TRUSTED actual deterministic packed trace/ceiling and
 optional public atom postings. No new trace or source body copy.
 """
 tape:object
 old_wire:bytes
 bits:int
 postings:object=None
 trace:object=None
 ceiling:object=None
 total:int|None=None
 def check(self,S):
  if self.tape is not S.tape or self.old_wire!=S.old_wire or self.bits!=S.bits:raise ValueError("reuse identity")
  P=self.postings
  if P is not None and (P.T is not S.tape or P.O[-1]!=S.tape.N):raise ValueError("actual posting bank")
  if self.trace is not None:
   if not S.det or len(self.trace)!=len(S.tape.docs)or any(len(a)!=len(D)for a,D in zip(self.trace,S.tape.docs)):raise ValueError("actual deterministic trace shape")
  if self.ceiling is not None:
   if self.trace is None or len(self.ceiling)!=len(S.tape.docs)or any(len(a)!=len(D)+1 or a[-1]!=0 for a,D in zip(self.ceiling,S.tape.docs)):raise ValueError("actual suffix receipt shape")
   if self.total!=sum(a[0]for a in self.ceiling):raise ValueError("actual total ceiling")

class CompactSource:
 def __init__(self,tape,old,bits,work,memory,reuse=None):
  self.tape=tape;self.old=Model.wrap(old);self.bits=bits;self.W=work;self.M=memory
  if tape.base!=self.old.base or type(bits)is not int or bits<0:raise ValueError("source ABI")
  self.old_wire=self.old.wire();self.inc_wire=self.old.inc.wire();self.det=not any(len(A)>1 for A in self.old.over.values())
  self.reuse=reuse
  if reuse is not None:reuse.check(self)
  self.postings=None if reuse is None else reuse.postings;self.trace=None if reuse is None else reuse.trace;self.ceiling=None if reuse is None else reuse.ceiling
  self.actions=None;self.nll_bank=None;self.aw=width(len(self.old.inc.ops)-1);self.nw=0;self.index={};self.bound={};self.records=0
  # Global safe uniform reserve/base ceiling if an actual stronger
  # existing suffix receipt isn't available. No per-byte log cache.
  self.alpha=min(F(r.base,r.total)for r in self.old.inc.rows)
  self.beta=min(tape.P.values(),default=F(1))
  if not 0<self.alpha<=1 or not 0<self.beta<=1:raise ValueError("positive source reserve")
  self.uniform=ticks(1/(self.alpha*self.beta),bits)[1]
  self.reserve=ticks(1/self.alpha,bits)[1]
  self.prep_named()
  try:
   self._action_table()
   self._base_ceiling_bank()
   self._index()
   # The suffix ceiling bank is preparation-only; don't charge it
   # against later rolling buffers after its useful work is complete.
   if self.nll_bank is not None:self.nll_bank.close();self.nll_bank=None
  except BaseException:
   self.close();raise
 def prep_named(self):
  # Common CP may be identical by value; count both retained refs
  # conservatively. Existing Tape/trace/postings memory is external
  # resident state, reflected in process AS headroom.
  self.M.replace("source_cp",sys.getsizeof(self.old_wire)+sys.getsizeof(self.inc_wire))
 def _action_table(self):
  P=self.postings
  if P is None:return
  try:B=self.M.buffer(len(P.atoms)*self.aw,"action_table")
  except Refused:return
  try:
   for i,(l,c) in enumerate(P.atoms):
    a=self.old.action_id(l,c);j=i*self.aw;B.b[j:j+self.aw]=a.to_bytes(self.aw,"little")
    self.W.charge(1,kind="spx_packed_atom_action")
   self.actions=B
  except BaseException:B.close();raise
 def _base_ceiling_bank(self):
  if self.ceiling is not None or self.postings is None:return
  P=self.postings;self.nw=width(self.uniform)
  try:B=self.M.buffer(len(P.atoms)*self.nw,"atom_nll_ceiling")
  except Refused:return
  try:
   for i,k in enumerate(P.atoms):
    v=ticks(1/self.tape.P[k],self.bits)[1]+self.reserve
    # Two directed components can exceed the uniform single log
    # rounding by a few ticks. Use the independently valid minimum.
    v=min(v,self.uniform);j=i*self.nw;B.b[j:j+self.nw]=v.to_bytes(self.nw,"little")
    self.W.charge(1,kind="spx_packed_atom_ceiling")
   self.nll_bank=B
  except BaseException:B.close();raise
 def action(self,l,c):
  if self.actions is None:return self.old.action_id(l,c)
  i=self.postings.ids[l,c]*self.aw
  return int.from_bytes(self.actions.b[i:i+self.aw],"little")
 def byte_ceiling(self,k):
  if self.nll_bank is None:return self.uniform
  i=self.postings.ids[k]*self.nw
  return int.from_bytes(self.nll_bank.b[i:i+self.nw],"little")
 def _index(self):
  nll=0;named_entries=0
  for d,D in enumerate(self.tape.docs):
   first={};prefix=0;support={0};tr=None if self.trace is None else self.trace[d];U=None if self.ceiling is None else self.ceiling[d]
   for i,k in enumerate(D):
    l,c=k;a=self.action(l,c)
    if U is None:prefix+=self.byte_ceiling(k)
    if i+1==len(D):
     self.W.charge(1,self.records+len(first),"spx_stream_first_final");continue # final transition integrates
    S=(int(tr[i]),)if tr is not None else support
    for s in S:
     key=(a,s)
     if key not in first:first[key]=int(U[i+1])if U is not None else prefix
    if tr is None:
     support={j for s in support for j,w in self.old.row(a,s)}
    self.W.charge(1+len(S),self.records+len(first),"spx_stream_first_effect")
   total=int(U[0])if U is not None else prefix;nll+=total
   # per-document first map only; no Python per-event lists
   self.M.replace("doc_first",index_bytes(first))
   for key,z in first.items():
    a=self.index.get(key);b=self.bound.get(key);x=(a or 0)+1;y=(b or 0)+(z if U is not None else total-z)
    if a is None:named_entries+=2*(sys.getsizeof(key)+sum(sys.getsizeof(v)for v in key))
    else:named_entries-=sys.getsizeof(a)+sys.getsizeof(b)
    named_entries+=sys.getsizeof(x)+sys.getsizeof(y);self.index[key]=x;self.bound[key]=y
   self.M.replace("source_index",sys.getsizeof(self.index)+sys.getsizeof(self.bound)+named_entries)
   self.M.replace("doc_first",0);self.records=2*len(self.index);self.W.charge(0,self.records,"spx_stream_index")
  self.nll=nll
 def effects(self,keys):return Effects(self,keys)
 def wire_cap(self):return len(self.old_wire)+self.nll//(8*(1<<self.bits))
 def receipt_bytes(self,R):
  n=sys.getsizeof(R)+sys.getsizeof(R.__dict__)+sys.getsizeof(R.rows)+sys.getsizeof(R.origin)
  for A in R.rows:n+=sys.getsizeof(A)+sum(sys.getsizeof(x)+sum(sys.getsizeof(v)for v in x)for x in A)
  n+=sum(sys.getsizeof(v)for v in (R.size,R.raw_lo,R.raw_hi,R.paid_lo,R.paid_hi,R.exact))
  return n
 def close(self):
  if self.actions is not None:self.actions.close();self.actions=None
  if self.nll_bank is not None:self.nll_bank.close();self.nll_bank=None
  self.index.clear();self.bound.clear();self.old_wire=b"";self.inc_wire=b""
  for k in ("source_cp","source_index","doc_first"):self.M.replace(k,0)
 def drop_action_cache(self):
  if self.actions is not None:self.actions.close();self.actions=None;return True
  return False

class Effects:
 """Lazy per-domain actual earliest old-reachable occurrence, optional
 packed retained (doc,position,state). Joint upper sums safe individual
 suffix bounds, not falsely exact joint first suffix.
 """
 def __init__(self,S,keys):
  self.S=S;self.keys=tuple(sorted(set(keys)));self.keyset=set(self.keys)
  self.upper=min(S.nll,sum(S.bound.get(k,0)for k in self.keys));self.count_bound=min(len(S.tape.docs),sum(S.index.get(k,0)for k in self.keys))
  self.count=None;self.buffer=None;self.route="lazy";self.wd=width(len(S.tape.docs)-1)
  self.wi=width(max((len(D)for D in S.tape.docs),default=0));self.ws=width(S.old.K-1);self.stride=self.wd+self.wi+self.ws
 def __len__(self):return self.count_bound if self.count is None else self.count
 def __bool__(self):return len(self)>0
 def _direct(self):
  S=self.S
  for d,D in enumerate(S.tape.docs):
   tr=None if S.trace is None else S.trace[d];support={0}
   for i in range(max(0,len(D)-1)):
    l,c=D[i];a=S.action(l,c);Q=(int(tr[i]),)if tr is not None else support
    hit=[s for s in Q if (a,s)in self.keyset];S.W.charge(1+len(Q),S.records,"spx_lazy_first_source")
    if hit:
     yield d,i,(hit[0]if S.det else 0);break
    if tr is None:support={j for s in Q for j,w in S.old.row(a,s)}
 def _posts(self):
  S=self.S;P=S.postings
  if P is None or S.trace is None:return None
  aa={a for a,s in self.keys};m=n=0
  for i,(l,c) in enumerate(P.atoms):
   S.W.charge(1,kind="spx_reuse_posting_scope")
   if S.action(l,c)in aa:m+=1;n+=len(P.post[i])
  cost=n*max(1,m.bit_length())+m
  if cost>S.tape.N and m!=len(P.atoms):return None
  # All-atom route needs no merge heap. Selective merge has O(m)
  # actual array references/iterators; admit before materializing.
  if m==len(P.atoms):
   R=range(S.tape.N);charge=0
  else:
   # Named reference + iterator/heap scratch envelope. Actual
   # Python allocation remains OS governed. If it won't fit,
   # the same source scan supplies first effects.
   import struct
   ptr=struct.calcsize("P");unit=4*ptr+sys.getsizeof(iter(array("I")))+sys.getsizeof((0,0,0,0))
   charge=m*unit+sys.getsizeof([])
   if charge>S.M.room():return None
   S.M.retain(charge,"posting_merge_scratch")
   try:
    A=[]
    for i,(l,c) in enumerate(P.atoms):
     S.W.charge(1,kind="spx_reuse_posting_select")
     if S.action(l,c)in aa:A.append(P.post[i])
    R=merge(*A);S.W.charge(cost,kind="spx_reuse_posting_merge")
   except BaseException:S.M.release(charge,"posting_merge_scratch");raise
  def out():
   last=-1
   try:
    for p in R:
     d=bisect_right(P.O,p)-1
     S.W.charge(1,kind="spx_reuse_posting_filter")
     if d==last:continue
     i=p-P.O[d];D=S.tape.docs[d]
     if i+1>=len(D):continue
     l,c=D[i];s=int(S.trace[d][i])
     if (S.action(l,c),s)in self.keyset:last=d;yield d,i,s
   finally:
    if charge:S.M.release(charge,"posting_merge_scratch")
  return out()
 def fresh(self):
  P=self._posts()
  if P is not None:self.route="packed-existing-postings";return P
  self.route="streamed-source";return self._direct()
 def records(self):
  if self.buffer is None:yield from self.fresh();return
  b=self.buffer.b
  for z in range(self.count):
   i=z*self.stride;j=i+self.wd;k=j+self.wi
   yield int.from_bytes(b[i:j],"little"),int.from_bytes(b[j:k],"little"),int.from_bytes(b[k:k+self.ws],"little")
 def materialize(self):
  if self.buffer is not None:return True
  try:B=self.S.M.buffer(self.count_bound*self.stride,"effect_records")
  except Refused:return False
  try:
   n=0
   for d,i,s in self.fresh():
    if n>=self.count_bound:raise ArithmeticError("first-effect bound")
    a=n*self.stride;b=a+self.wd;c=b+self.wi
    B.b[a:b]=d.to_bytes(self.wd,"little");B.b[b:c]=i.to_bytes(self.wi,"little");B.b[c:c+self.ws]=s.to_bytes(self.ws,"little");n+=1
   if len(self.keys)==1 and n!=self.count_bound:raise ArithmeticError("first-effect reuse identity")
   self.count=n;self.buffer=B;self.route+=":materialized";return True
  except BaseException:B.close();raise
 def close(self):
  if self.buffer is not None:self.buffer.close();self.buffer=None

