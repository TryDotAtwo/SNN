"""Exact context-weighted COPY FIT scorer; caller owns causal keys/data."""
import ctypes as C
from pathlib import Path
from semantic_shared_renewal_io import Prepared,Score,S,R,U,I,Z,structure,Unresolved
UI=C.c_uint32
NIL=(1<<32)-1

class RankStats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","levels","maximum","named","named_peak")]+[("seconds",C.c_double)]
class IndexStats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","d","available","groups","pair_groups","sweep_groups","pair_visits","sweep_queries","sweep_insertions",
 "positive_rows","positive_records","runs","strict_rows","den_positive","named","named_peak")]+[("seconds",C.c_double)]
class Offer(C.Structure):
 _fields_=[("u",U),("a",U),("b",U),("fee",I)]
class BatchStats(C.Structure):
 _fields_=[(k,U)for k in ("candidates","positions","uniform_records","context_runs","pair_runs","products","propagations","wide_ratios","named")]+[("seconds",C.c_double)]
class Upper(C.Structure):
 _fields_=[("raw_upper",S),("relative_paid_upper",S)]+[(k,U)for k in ("pair_runs","terms","wide_ratios","named")]+[("seconds",C.c_double)]
assert tuple(map(C.sizeof,(RankStats,IndexStats,Offer,BatchStats,Upper)))==(48,136,32,80,72)

def u64(x):
 if type(x)is not int or not 0<=x<1<<64:raise ValueError("native u64")
 return x
def fee(x):
 if type(x)is not int or not -(1<<63)<=x<1<<63:raise ValueError("actual byte fee")
 return x
def gate(a,b):
 if not u64(a)or u64(a)+u64(b)>=1<<64:raise ValueError("positive old reserve")
 return a,b
def cap(x):
 if not u64(x):raise ValueError("positive cap")
 return x

class RankBank:
 def __init__(self,prepared,lib,max_depth,memory,seconds):
  if not prepared.h:raise ValueError("closed SIO")
  self.prepared=prepared;self.lib=C.CDLL(str(Path(lib).resolve()));self.h=None
  for k,r,a in (
   ("sio_context_ranks",Z,[Z,U,U,C.c_double,Z,Z]),("sio_context_ranks_free",None,[Z]),
   ("sio_context_index",Z,[Z,U,Z,U,U,C.c_double,C.c_int,Z,Z]),("sio_context_index_free",None,[Z]),
   ("sio_context_row",C.c_int,[Z,U,U,Z]),("sio_context_score",C.c_int,[Z,Z,U,U,C.c_double,Z,Z]),
   ("sio_context_upper",C.c_int,[Z,U,U,C.c_int,U,U,I,U,C.c_double,Z])):
   f=getattr(self.lib,k);f.restype=r;f.argtypes=a
  if hasattr(self.lib,"sio_context_index_dual"):
   f=self.lib.sio_context_index_dual;f.restype=Z;f.argtypes=[Z,Z,Z,U,U,C.c_double,C.c_int,Z,Z]
  out=RankStats();rc=C.c_int()
  self.h=self.lib.sio_context_ranks(prepared.h,u64(max_depth),cap(memory),seconds,C.byref(out),C.byref(rc))
  if not self.h:raise Unresolved(("context rank bank",rc.value))
  self.plan=structure(out);self.indices=0;self.index_named=0;self.aux_named=0
 def close(self):
  if self.indices or self.aux_named:raise ValueError("close context indices/posterior buffers first")
  if self.h:self.lib.sio_context_ranks_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass
 def context(self,d,memory,seconds,route="auto"):
  if not u64(d):raise ValueError("positive context depth")
  return ContextIndex(self,d,None,memory,seconds,route)
 def context_keys(self,keys,memory,seconds,route="auto"):
  """Exact key ID at each launch, computed from prefix only.
  NIL=UINT32MAX explicitly unavailable; equal available IDs share donors.
  Caller freezes feature/codec provenance, not inferred from the IDs.
  """
  return ContextIndex(self,0,tuple(keys),memory,seconds,route)
 def context_dual(self,donor_keys,query_keys,memory,seconds,route="auto"):
  """Distinct causal donor-key and query-key maps, both evaluated at
  starts. Equality uses common caller-declared exact ID domain."""
  if not hasattr(self.lib,"sio_context_index_dual"):raise Unresolved("dual native backend not available")
  return ContextIndex(self,0,tuple(donor_keys),memory,seconds,route,tuple(query_keys))

class ContextIndex:
 def __init__(self,bank,d,keys,memory,seconds,route,query_keys=None):
  if not bank.h or not bank.prepared.h:raise ValueError("closed rank/SIO bank")
  self.bank=bank;self.h=None;self.lib=bank.lib;self.held=False;self.users=0
  available=cap(memory)-bank.plan["named"]-bank.index_named-bank.aux_named
  if available<=0:raise Unresolved("combined rank/index cap")
  if keys is None:p=None;n=0
  else:
   if len(keys)!=bank.plan["bytes"]or any(type(v)is not int or not 0<=v<=NIL for v in keys):raise ValueError("causal key IDs")
   p=(UI*len(keys))(*keys);n=len(keys)
  r={"auto":0,"pair":1,"sweep":2}[route];s=IndexStats();rc=C.c_int()
  if query_keys is None:self.h=self.lib.sio_context_index(bank.h,d,p,n,available,seconds,r,C.byref(s),C.byref(rc))
  else:
   if len(query_keys)!=bank.plan["bytes"]or any(type(v)is not int or not 0<=v<=NIL for v in query_keys):raise ValueError("causal query key IDs")
   q=(UI*len(query_keys))(*query_keys)
   self.h=self.lib.sio_context_index_dual(bank.h,p,q,n,available,seconds,r,C.byref(s),C.byref(rc))
  if not self.h:raise Unresolved(("context index",rc.value))
  self.plan=structure(s);bank.indices+=1;bank.index_named+=self.plan["named"];self.held=True
 def close(self):
  if self.users:raise ValueError("context index is held by a posterior")
  if self.h:self.lib.sio_context_index_free(self.h);self.h=None
  if self.held:self.bank.indices-=1;self.bank.index_named-=self.plan["named"];self.held=False
 def __del__(self):
  try:self.close()
  except Exception:pass
 def row(self,i,l):
  if not self.h or not self.bank.prepared.h:raise Unresolved("closed")
  a=(U*3)()
  if self.lib.sio_context_row(self.h,u64(i),u64(l),a):raise Unresolved("context row")
  return tuple(map(int,a)) # D_context, complete count_context, strict-final count_context
 def remaining(self,memory):
  n=cap(memory)-self.bank.plan["named"]-self.bank.index_named-self.bank.aux_named
  if n<=0:raise Unresolved("combined rank/index/score cap")
  return n
 def score(self,offers,memory,seconds):
  if not self.h or not self.bank.prepared.h:raise Unresolved("closed")
  x=[]
  for u,a,b,f in offers:x.append(Offer(u64(u),*gate(a,b),fee(f)))
  if not x:raise ValueError("nonempty candidate menu")
  A=(Offer*len(x))(*x);Q=(Score*len(x))();s=BatchStats()
  rc=self.lib.sio_context_score(self.h,A,len(x),self.remaining(memory),seconds,Q,C.byref(s))
  if rc:raise Unresolved(("context batch score",rc))
  return tuple(structure(q)for q in Q),structure(s)
 def upper(self,lo,hi,a,b,minfee,memory,seconds):
  """Adaptive per-boundary whole-row endpoint maximum, safe for all
  globally tied u in [lo,hi] or [lo,∞] with this fixed old gate. minfee is actual lower byte price.
  """
  if not self.h or not self.bank.prepared.h:raise Unresolved("closed")
  z=Upper();infinite=hi is None
  rc=self.lib.sio_context_upper(self.h,u64(lo),0 if infinite else u64(hi),int(infinite),*gate(a,b),fee(minfee),self.remaining(memory),seconds,C.byref(z))
  if rc:raise Unresolved(("context upper",rc))
  return structure(z)
