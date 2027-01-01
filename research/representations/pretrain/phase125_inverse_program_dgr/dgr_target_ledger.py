"""One-call actual DGR1/DPR1 directed source target interval ledger.
No raw file loader. Immutable caller bytes and actual canonical CP;
direct native 32B R32 packet, optional uint64 cumulative NLL upper.
Explicit partial/refusal; no Python per-byte observer calls.
"""
import ctypes as C,resource,os,sys,math
from time import perf_counter
from semantic_shared_renewal_io import U,Z,R,structure,Unresolved
from dgr_online import NativeDGRReplay
from frozen_context_native import u
from predictive_state_operations import Refused

class LedgerStats(C.Structure):
 _fields_=[(k,U)for k in ("requested","capacity","docs_requested","targets_written","committed","docs_done",
 "reason","prefix_bits","prefix_rows","prefix_reason","external_bytes","named_limit","resident_start","resident_end",
 "base_named_start","base_named_end","cache_evicted","log_evals")]+[(k,C.c_double)for k in ("seconds","observe_seconds","log_seconds","validation_seconds")]
assert C.sizeof(R)==32 and C.sizeof(U)==8 and C.sizeof(LedgerStats)==176

def _extent():
 try:
  with open("/proc/self/statm","r")as f:v=int(f.read().split()[0])
  return v*os.sysconf("SC_PAGE_SIZE")
 except (OSError,ValueError,IndexError)as e:raise Unresolved("actual process AS extent unavailable")from e

def _hard_cap(physical_limit,physical):
 # The caller's actual hard AS must already be installed (root CLI
 # owns process limits). Do not modify it or invent an RSS allowance.
 soft,_=resource.getrlimit(resource.RLIMIT_AS)
 if soft in (-1,resource.RLIM_INFINITY):raise Unresolved("install actual hard process RLIMIT_AS before DGR ledger")
 if type(soft)is not int or soft<=0:raise Unresolved("actual finite process AS cap")
 limit=physical_limit
 if physical is not None and getattr(physical,"scope",None)=="as":
  limit=physical.cap if limit is None else min(limit,physical.cap)
 if limit is not None:
  if type(limit)is not int or limit<=0:raise ValueError("actual requested physical AS limit")
  if soft>limit:raise Unresolved("actual hard AS exceeds declared physical cap")
 return soft
def _head(cap,physical=None,extra=0):
 if physical is not None:physical.admit(extra)
 extent=_extent()
 if extent+extra>cap:raise Unresolved("actual process AS preadmission")
 return cap-extent,extent
def _remain(end):
 q=end-perf_counter()
 if q<=0:raise Unresolved("actual DGR target deadline")
 return q
def _frames(raw,O):
 if type(raw)is not bytes:raise ValueError("actual immutable raw bytes; no hidden copied tape")
 O=tuple(O)
 if not O or any(type(x)is not int for x in O)or O[0]or O[-1]!=len(raw)or any(a>b for a,b in zip(O,O[1:])):raise ValueError("actual complete document offsets")
 return O
def _external(N,docs,bits):
 # Exact caller packet extent as native ABI (raw is already held).
 return N+8*(docs+1)+32*N+(8*(N+1)if bits else 0)+C.sizeof(LedgerStats)

class Ledger:
 """Actual fixed-source certificate. .targets/.upper_prefix are
 read-only views of valid initialized packed extent, no copies.
 Complete callers MUST check require_complete; partial rows remain
 inspectable, never silently accepted as complete training input.
 """
 def __init__(self,cp,raw,O,requested_bits):
  self.cp=cp;self.raw=raw;self.offsets=O;self.N=len(raw);self.bits=requested_bits
  self._array=None;self._prefix=None;self.written=0;self.prefix_rows=0;self.prefix_initialized=False
  self.targets_complete=False;self.prefix_complete=False;self.complete=False;self.receipt={}
 @property
 def nbytes(self):return 32*self.written
 @property
 def capacity_bytes(self):return 0 if self._array is None else C.sizeof(self._array)
 @property
 def targets(self):
  if self._array is None:return memoryview(b"")
  return memoryview(self._array).cast("B")[:self.nbytes].toreadonly()
 @property
 def upper_prefix(self):
  if self._prefix is None or not self.prefix_initialized:return memoryview(b"").cast("Q")
  return memoryview(self._prefix).cast("B")[:8*(self.prefix_rows+1)].cast("Q").toreadonly()
 @property
 def prefix_nbytes(self):return 8*(self.prefix_rows+1)if self._prefix is not None and self.prefix_initialized else 0
 def pair(self,i):
  if type(i)is not int or not 0<=i<self.written or self._array is None:raise IndexError("valid initialized DGR target row")
  return self._array[i].pair()
 def flat(self,i):
  (m,e),(n,f)=self.pair(i);return m,e,n,f
 def upper(self,d,a,b):
  if any(type(x)is not int for x in (d,a,b))or not 0<=d<len(self.offsets)-1 or not 0<=a<=b<=self.offsets[d+1]-self.offsets[d]:raise ValueError("actual doc interval")
  x=self.offsets[d]+a;y=self.offsets[d]+b
  if self._prefix is None or not self.prefix_initialized or y>self.prefix_rows:raise Unresolved("valid native NLL upper prefix unavailable")
  return int(self._prefix[y])-int(self._prefix[x])
 @property
 def raw_upper(self):
  if not self.prefix_complete or self._prefix is None:raise Unresolved("complete directed NLL upper prefix unavailable")
  return int(self._prefix[self.N])
 def require_complete(self,prefix=None):
  # Default requires every originally requested output.
  need=bool(self.bits)if prefix is None else bool(prefix)
  if not self.targets_complete or need and not self.prefix_complete:raise Unresolved(("DGR target ledger incomplete",self.receipt))
  return self
 def bind(self,cp,raw,O):
  # Same actual source identity and old CP. No same-length substitute.
  if cp!=self.cp or raw is not self.raw or tuple(O)!=self.offsets:raise ValueError("nonidentical actual DGR ledger source/CP/framing")
  return self
 def close(self):
  # Exported memoryviews pin storage until their own lifetime ends.
  self._array=None;self._prefix=None;self.written=0;self.prefix_rows=0;self.prefix_initialized=False
  self.targets_complete=self.prefix_complete=self.complete=False

def export(lib,cp,raw,offsets,memory,seconds,*,prefix_bits=None,cache_bytes=0,
           physical=None,physical_limit=None,allow_target_only=False):
 """Actual one native interval observer traversal, docs reset. Caller
 owns installed hard process AS, optional actual additional named
 cap and checked deadline; external watchdog required for hard wall
 against indivisible OS calls. No extra prep/replay on refusal.
 
 prefix_bits: optional 2..55 existing native directed lower log
 mantissa, hence an NLL upper on true old p. May differ in rounding
 from Python atanh ticks but always valid. Prefix overflow/refusal
 explicit; target rows independent. If allow_target_only, insufficient
 optional prefix preflight can still export valid targets-only, with
 combined complete=False. No raw/pred probabilities in receipt.
 """
 t=perf_counter()
 if type(cp)is not bytes or not cp.startswith((b"DGR1",b"DPR1"))or type(memory)is not int or memory<=0 or not math.isfinite(seconds)or seconds<=0 or type(cache_bytes)is not int or cache_bytes<0:raise ValueError("actual DGR export contract")
 bits=0 if prefix_bits is None else prefix_bits
 if type(bits)is not int or bits not in (0,)and bits<2:raise ValueError("actual requested prefix precision")
 if sys.byteorder!="little":raise Unresolved("actual native R32 little-endian consumer ABI")
 end=t+seconds;O=_frames(raw,offsets);N=len(raw);docs=len(O)-1
 L=Ledger(cp,raw,O,bits);obs=None;native=None;preparation=None;failure=None;prefix_failure=None;as_snap={};timing={};actual_bits=bits
 total_named=0;observer_cap=0;ext=0;called=False
 try:
  cap=_hard_cap(physical_limit,physical);head,as_snap["initial"]=_head(cap,physical)
  # Raw immutable caller bytes are already resident. The native
  # named packet accounts them once; actual new headroom is separate.
  total_named=min(u(memory),head+N)
  if bits>55:
   if not allow_target_only:raise Unresolved("native prefix precision exceeds 55; target-only explicitly available")
   actual_bits=0;prefix_failure="unsupported_native_prefix_precision"
  def space(q):
   e=_external(N,docs,q);new=e-N
   return e<total_named and new<=head and e<=sys.maxsize and N<=sys.maxsize//32 and (not q or N+1<=sys.maxsize//8)
  if not space(actual_bits):
   if actual_bits and allow_target_only and space(0):
    actual_bits=0;prefix_failure="prefix_not_admitted_by_actual_cap"
   else:raise Unresolved("actual direct target/offset/prefix packet cap")
  ext=_external(N,docs,actual_bits)
  try:_head(cap,physical,ext-N)
  except (Unresolved,Refused):
   if not actual_bits or not allow_target_only:raise
   actual_bits=0;prefix_failure='prefix_physical_preadmission_refused';ext=_external(N,docs,0);_head(cap,physical,ext-N)
  q=perf_counter()
  L._array=(R*N)();OA=(U*(docs+1))(*O)
  if actual_bits:
   try:L._prefix=(U*(N+1))()
   except MemoryError:
    if not allow_target_only:raise
    actual_bits=0;prefix_failure='prefix_allocation_refused';ext=_external(N,docs,0)
  if C.sizeof(L._array)!=32*N or C.sizeof(OA)!=8*(docs+1)or actual_bits and C.sizeof(L._prefix)!=8*(N+1):raise ArithmeticError("actual native packet extent")
  timing["allocation_seconds"]=perf_counter()-q
  head,as_snap["after_direct_buffers"]=_head(cap,physical)
  observer_cap=min(total_named-ext,head)
  if observer_cap<=0:raise Unresolved("actual no resident observer headroom")
  # Prepare existing actual DGR observer with the output buffers
  # already reserved; native export will not double-subtract.
  q=perf_counter()
  obs=NativeDGRReplay(lib,cp,observer_cap,_remain(end),horizon=N,cache_bytes=cache_bytes,route="interval")
  timing["observer_prepare_seconds"]=perf_counter()-q;preparation=obs.preparation
  _,as_snap["after_observer_prepare"]=_head(cap,physical)
  f=obs.lib.dgr_target_ledger;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,Z,U,Z,U,C.c_uint,U,C.c_double,Z]
  s=LedgerStats();q=perf_counter();called=True
  rc=f(obs.h,C.c_char_p(raw),N,OA,docs,L._array,N,L._prefix,N+1 if actual_bits else 0,actual_bits,ext+observer_cap,_remain(end),C.byref(s))
  timing["export_call_seconds"]=perf_counter()-q
  if rc:raise Unresolved(("DGR native target ABI refusal",rc))
  native=structure(s)
  if (s.requested,s.capacity,s.docs_requested,s.prefix_bits)!=(N,N,docs,actual_bits)or not 0<=s.targets_written<=s.committed<=N or not 0<=s.docs_done<=docs or not 0<=s.prefix_rows<=s.targets_written:raise ArithmeticError("actual native ledger receipt extent")
  if not s.reason and (s.targets_written,s.committed,s.docs_done)!=(N,N,docs):raise ArithmeticError("incomplete receipt marked target complete")
  if not s.prefix_reason and actual_bits and s.prefix_rows!=N:raise ArithmeticError("incomplete prefix marked complete")
  if s.reason!=1 and (s.external_bytes!=ext or s.named_limit!=ext+observer_cap or s.resident_start+s.base_named_start+ext>s.named_limit or s.resident_end+s.base_named_end+ext>s.named_limit):raise ArithmeticError("actual native combined named receipt")
  L.written=int(s.targets_written);L.prefix_rows=int(s.prefix_rows)
  L.prefix_initialized=bool(actual_bits and s.reason!=1)
  _,as_snap["after_export"]=_head(cap,physical)
  if s.reason:failure=("native_preflight"if s.reason==1 else "native_endpoint_invalid"if s.reason==3 else "native_partial_refusal")
  if actual_bits and s.prefix_reason:prefix_failure=("uint64_prefix_overflow"if s.prefix_reason==1 else "native_prefix_arithmetic_refusal"if s.prefix_reason==2 else "prefix_partial_with_targets")
 except (Unresolved,Refused,MemoryError,OSError,AttributeError)as e:
  failure=str(e)or type(e).__name__
 finally:
  q=perf_counter()
  if obs is not None:
   try:obs.close()
   except (Unresolved,Refused,MemoryError,OSError)as e:failure=failure or ("native close refused: "+str(e))
  timing["observer_close_seconds"]=perf_counter()-q
 # No valid data on preparation/ABI refusal: release unused huge
 # buffers. On genuine runtime partial retain valid prefix only via
 # accessors (underlying capacity disclosed until caller closes).
 if native is None or L.written==0 and failure:
  L._array=None;L._prefix=None;L.written=0;L.prefix_rows=0;L.prefix_initialized=False
 try:
  if "initial"in as_snap:_,as_snap["after_close"]=_head(cap,physical)
 except (Unresolved,Refused)as e:failure=failure or str(e)
 wall=perf_counter()-t;expired=wall>seconds
 if expired:failure=failure or "actual full wall deadline exceeded"
 rows_done=L.written==N and native is not None and native["committed"]==N and native["docs_done"]==docs
 L.targets_complete=bool(rows_done and native["reason"]==0 and not failure and not expired)
 L.prefix_complete=bool(bits and actual_bits==bits and native is not None and native["prefix_reason"]==0 and L.prefix_rows==N and L.targets_complete)
 L.complete=L.targets_complete and(not bits or L.prefix_complete)
 L.receipt=dict(scope="actual DGR/DPR interval teacher target ledger; no language quality",requested=N,docs=docs,
  targets_written=L.written,target_rows_complete=bool(rows_done),targets_complete=L.targets_complete,complete=L.complete,
  requested_prefix_bits=bits,actual_prefix_bits=actual_bits,prefix_rows=L.prefix_rows,prefix_complete=L.prefix_complete,prefix_failure=prefix_failure,
  failure=failure,valid_target_bytes=L.nbytes,target_capacity_bytes=L.capacity_bytes,valid_prefix_bytes=L.prefix_nbytes,
  caller_packet_bytes=ext,combined_named_limit=ext+observer_cap if observer_cap else total_named,observer_named_cap=observer_cap,
  physical_as_limit=None if "initial"not in as_snap else cap,actual_as_snapshots=as_snap,
  process_lifetime_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  seconds_contract=seconds,full_seconds=wall,deadline_exceeded=expired,
  timing=timing,native=native,preparation=preparation,
  cap_scope="native named capacities + installed hard process AS; deadline checked, hard wall external watchdog")
 return L
